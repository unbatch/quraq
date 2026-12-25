#!/usr/bin/env bash
# Quraq GPU Server Hardware Check (1 server, NVIDIA H200)
# Strictly READ-ONLY against system settings: never modifies kernel parameters or mounts.
set -euo pipefail
export LC_ALL=C

NVME_DIR=""
FIO_SIZE="4G"
FIO_TMP_DIR=""

usage() {
  cat <<'EOF'
Usage: gpu_node_check.sh [OPTIONS]

Read-only audit of one Quraq H200 training server (GPU form-factor, NVLink
topology SXM NV18 vs NVL NV6, CPU/RAM PCM16 cache feasibility, and optional NVMe
fio benchmark).

Options:
  --nvme-dir <PATH>      Optional writable NVMe mount path for temporary fio test
  --fio-size <SIZE>      fio test file size, e.g. 4G or 16G (default: 4G)
  -h, --help             Show this help message

Notes:
  - This script NEVER modifies kernel parameters or system settings.
  - When --nvme-dir is supplied, fio writes inside an isolated temp directory
    that is removed automatically on exit.
EOF
}

cleanup() {
  if [[ -n "${FIO_TMP_DIR}" && -d "${FIO_TMP_DIR}" ]]; then
    rm -rf -- "${FIO_TMP_DIR}"
  fi
}
trap cleanup EXIT

section() {
  printf '\n========================================================================\n'
  printf '%s\n' "$1"
  printf '========================================================================\n'
}

validate_no_flag() {
  local label="$1"
  local value="$2"
  if [[ -z "${value}" ]]; then
    printf 'ERROR: %s must not be empty.\n' "${label}" >&2
    exit 2
  fi
  if [[ "${value}" == -* ]]; then
    printf 'ERROR: %s must not start with "-": %s\n' "${label}" "${value}" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nvme-dir)
      [[ $# -ge 2 ]] || { printf 'ERROR: --nvme-dir requires a value.\n' >&2; exit 2; }
      NVME_DIR="$2"
      validate_no_flag "--nvme-dir" "${NVME_DIR}"
      shift 2
      ;;
    --fio-size)
      [[ $# -ge 2 ]] || { printf 'ERROR: --fio-size requires a value.\n' >&2; exit 2; }
      FIO_SIZE="$2"
      if [[ ! "${FIO_SIZE}" =~ ^[1-9][0-9]*[MG]$ ]]; then
        printf 'ERROR: invalid --fio-size (expected e.g. 4G or 512M): %s\n' "${FIO_SIZE}" >&2
        exit 2
      fi
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'ERROR: unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

printf 'Quraq H200 Server Audit\n'
printf 'Host: %s | UTC: %s\n' "$(hostname -f 2>/dev/null || hostname)" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"

# ------------------------------------------------------------------------
# 1. GPU Model, VRAM, Power Limit & Form-Factor
# ------------------------------------------------------------------------
section "1. GPU Inventory & VRAM (nvidia-smi)"
NVIDIA_SMI_OK="false"
GPU_COUNT="0"
if command -v nvidia-smi >/dev/null 2>&1; then
  if GPU_INVENTORY="$(nvidia-smi --query-gpu=index,name,memory.total,power.limit,pcie.link.gen.max --format=csv 2>&1)"; then
    NVIDIA_SMI_OK="true"
    printf '%s\n' "${GPU_INVENTORY}"
    if GPU_LIST="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)"; then
      GPU_COUNT="$(printf '%s\n' "${GPU_LIST}" | grep -c '^[[:space:]]*[0-9]' || true)"
    fi
    printf '\nDetected GPUs: %s\n' "${GPU_COUNT}"
  else
    printf 'WARNING: nvidia-smi failed (driver or GPU unavailable); continuing with host checks.\n%s\n' "${GPU_INVENTORY}"
  fi
else
  printf 'WARNING: nvidia-smi not found. Skipping GPU and topology checks.\n'
fi

# ------------------------------------------------------------------------
# 2. Intra-Node Interconnect Topology (HGX SXM NV18 vs 4-way NVL NV6)
# ------------------------------------------------------------------------
section "2. Intra-Node Topology (HGX SXM NV18 vs 4-way NVL NV6)"
if [[ "${NVIDIA_SMI_OK}" == "true" ]]; then
  if TOPO_OUTPUT="$(nvidia-smi topo -m 2>&1)"; then
    printf '%s\n\n' "${TOPO_OUTPUT}"

    # Parse strictly the GPU-to-GPU cells of ^GPU[0-9]+ rows (columns 1..GPU_COUNT)
    HAS_NV18="false"
    HAS_NV6="false"
    HAS_NV12="false"
    HAS_PCIE_HOP="false"
    PARSED_GPU_ROWS=0

    while IFS= read -r row; do
      if [[ "${row}" =~ ^GPU[0-9]+[[:space:]] ]]; then
        PARSED_GPU_ROWS=$((PARSED_GPU_ROWS + 1))
        # Split row on whitespace into columns; col[0] is GPU<k>, cols[1..GPU_COUNT] are GPU links
        read -r -a cols <<<"${row}"
        local_limit=$(( 10#${GPU_COUNT} ))
        if (( local_limit == 0 || local_limit >= ${#cols[@]} )); then
          local_limit=$(( ${#cols[@]} - 1 ))
        fi
        for (( idx = 1; idx <= local_limit; idx++ )); do
          cell="${cols[${idx}]}"
          case "${cell}" in
            NV18) HAS_NV18="true" ;;
            NV6)  HAS_NV6="true" ;;
            NV12) HAS_NV12="true" ;;
            PIX|PXB|PHB|NODE|SYS) HAS_PCIE_HOP="true" ;;
          esac
        done
      fi
    done <<<"${TOPO_OUTPUT}"

    if (( 10#${GPU_COUNT} >= 2 && PARSED_GPU_ROWS >= 2 )) && \
       [[ "${HAS_NV18}" == "true" && "${HAS_NV6}" == "false" && "${HAS_PCIE_HOP}" == "false" ]]; then
      printf '[OK] Topology classification: Full-mesh HGX SXM (NV18 / NVSwitch, 900 GB/s bidir per GPU, 0 PCIe/NUMA GPU hops).\n'
      printf '     Intra-node multi-GPU DDP runs at full NVSwitch bisection bandwidth.\n'
    elif [[ "${HAS_NV6}" == "true" ]]; then
      printf '[WARN] Topology classification: 4-way PCIe NVL islands (NV6 within 4-GPU groups).\n'
      printf '       Cross-island traffic traverses PCIe Gen5 / NUMA (PIX/PXB/PHB/NODE/SYS: ~50-64 GB/s vs 450 GB/s, 7-9x slower).\n'
      printf '       Recommendation: Prefer 4-GPU runs per island for 8B+ models.\n'
    elif [[ "${HAS_NV12}" == "true" ]]; then
      printf '[WARN] Topology classification: 2-way NVLink bridge pairs (NV12) with PCIe/NUMA across pairs.\n'
      printf '       Verify AllReduce scaling with nccl-tests (all_reduce_perf -b 8M -e 4G -f 2 -g 8).\n'
    elif [[ "${HAS_NV18}" == "true" && "${HAS_PCIE_HOP}" == "true" ]]; then
      printf '[WARN] Mixed NV18 + PCIe/NUMA GPU hops detected (not a full-mesh NVSwitch domain).\n'
      printf '       Inspect GPU-to-GPU PIX/PXB/PHB/NODE/SYS entries above before multi-GPU DDP.\n'
    else
      printf '[INFO] Non-full-mesh topology (GPUs=%s, parsed_rows=%s). Inspect matrix above before multi-GPU DDP.\n' \
        "${GPU_COUNT}" "${PARSED_GPU_ROWS}"
    fi
  else
    printf 'WARNING: nvidia-smi topo -m failed:\n%s\n' "${TOPO_OUTPUT}"
  fi
else
  printf 'Skipped (nvidia-smi unavailable or failed).\n'
fi

# ------------------------------------------------------------------------
# 3. CPU Cores, Host RAM & PCM16 RAM Cache Feasibility
# ------------------------------------------------------------------------
section "3. CPU Cores, Host RAM & PCM16 RAM Cache Feasibility"
CPU_CORES="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || printf '0')"
printf 'Logical CPU cores: %s\n' "${CPU_CORES}"
if [[ "${CPU_CORES}" =~ ^[0-9]+$ ]] && (( 10#${CPU_CORES} < 64 )); then
  printf '[WARN] <64 CPU cores detected. Avoid naive Python Parquet+FLAC decoding; use Lhotse Shar + GPU log-mel.\n'
else
  printf '[OK]   CPU core count supports 8x8=64 Lhotse Shar workers with GPU mel extraction.\n'
fi

if [[ -r /proc/meminfo ]]; then
  if command -v awk >/dev/null 2>&1; then
    MEM_TOTAL_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
    MEM_AVAIL_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    MEM_TOTAL_GIB="$(awk -v kb="${MEM_TOTAL_KB}" 'BEGIN {printf "%.1f", kb / 1048576.0}')"
    MEM_AVAIL_GIB="$(awk -v kb="${MEM_AVAIL_KB}" 'BEGIN {printf "%.1f", kb / 1048576.0}')"
    # 16 kHz mono PCM16 = 32,000 bytes/sec = 115,200,000 bytes/hour (~0.107288 GiB/hour)
    # Reserve 25% host RAM for OS + DataLoader workers; remaining 75% usable for PCM16 cache.
    CACHE_BUDGET_GIB="$(awk -v g="${MEM_AVAIL_GIB}" 'BEGIN {printf "%.1f", g * 0.75}')"
    MAX_PCM16_HOURS="$(awk -v g="${CACHE_BUDGET_GIB}" 'BEGIN {printf "%.0f", g / 0.10728836}')"

    printf 'Host RAM Total:     %s GiB\n' "${MEM_TOTAL_GIB}"
    printf 'Host RAM Available: %s GiB\n' "${MEM_AVAIL_GIB}"
    printf 'Estimated PCM16 RAM cache capacity (75%% of available): ~%s GiB (~%s hours @ 16 kHz mono PCM16)\n' \
      "${CACHE_BUDGET_GIB}" "${MAX_PCM16_HOURS}"
    printf 'Reference sizes (16 kHz mono PCM16): 160 h = 18.4 GB (~17.2 GiB) | 3,000 h = 345.6 GB (~321.9 GiB) | 20,000 h = 2.30 TB (~2.10 TiB)\n'
  else
    printf 'WARNING: awk not installed; unable to compute PCM16 RAM cache feasibility.\n'
  fi
else
  printf 'WARNING: /proc/meminfo unavailable; unable to compute PCM16 RAM cache feasibility.\n'
fi

# ------------------------------------------------------------------------
# 4. NVMe Block Devices & Optional Sequential Read Throughput (fio)
# ------------------------------------------------------------------------
section "4. NVMe Storage & Sequential Read Throughput"
if command -v lsblk >/dev/null 2>&1; then
  lsblk -d -o NAME,MODEL,SIZE,ROTA,TRAN 2>/dev/null | grep -E 'NAME|nvme' || \
    printf 'No NVMe devices reported by lsblk.\n'
fi

if command -v fio >/dev/null 2>&1; then
  if [[ -n "${NVME_DIR}" ]]; then
    if [[ ! -d "${NVME_DIR}" || ! -w "${NVME_DIR}" ]]; then
      printf 'ERROR: --nvme-dir is not a writable directory: %s\n' "${NVME_DIR}" >&2
      exit 1
    fi
    FIO_ENGINES="$(fio --enghelp 2>/dev/null || true)"
    if grep -qE '(^|[[:space:]])io_uring([[:space:]]|$)' <<<"${FIO_ENGINES}"; then
      FIO_IOENGINE="io_uring"
    elif grep -qE '(^|[[:space:]])libaio([[:space:]]|$)' <<<"${FIO_ENGINES}"; then
      FIO_IOENGINE="libaio"
    else
      FIO_IOENGINE="psync"
      printf 'WARNING: Neither io_uring nor libaio available in fio; falling back to psync (iodepth=32 will not queue async).\n'
    fi

    FIO_TMP_DIR="$(mktemp -d "${NVME_DIR}/.quraq-fio.XXXXXX")"
    printf '\nRunning temporary fio sequential read benchmark (ioengine=%s, %s x 4 jobs, non-zero blocks) in %s...\n' \
      "${FIO_IOENGINE}" "${FIO_SIZE}" "${FIO_TMP_DIR}"
    fio --name=quraq_seqread \
      --ioengine="${FIO_IOENGINE}" \
      --rw=read \
      --bs=1M \
      --iodepth=32 \
      --size="${FIO_SIZE}" \
      --numjobs=4 \
      --direct=1 \
      --fallocate=none \
      --zero_buffers=0 \
      --group_reporting \
      --directory="${FIO_TMP_DIR}"
  else
    printf '\nfio is installed. Pass --nvme-dir /mnt/nvme to run a safe temporary sequential read test.\n'
    printf 'Example: %s --nvme-dir /mnt/nvme --fio-size 16G\n' "$0"
  fi
else
  printf '\nWARNING: fio not installed. Install fio to measure sequential Lhotse Shar NVMe throughput (target: 15-30 GB/s RAID-0).\n'
fi
