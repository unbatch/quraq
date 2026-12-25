#Requires -Version 5.1
<#
.SYNOPSIS
    Local pre-push quality, type-safety, test, and IP/secret leak gate for Quraq.
.DESCRIPTION
    Windows PowerShell 5.1 compatible verification script matching CI:
      1. uv run ruff check src tests
      2. uv run ruff format --check src tests
      3. uv run ty check src
      4. uv run pytest
      5. Security & IP Leak Scan over repository files. When the environment variable
         QURAQ_LEAK_DENYLIST names a UTF-8 file (one regex per line, '#' comments allowed),
         its patterns are applied case-insensitively in addition to the built-in rules.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][scriptblock]$Action
    )
    Write-Host "`n==> $Title" -ForegroundColor Cyan
    $global:LASTEXITCODE = 0
    & $Action
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Title (exit code $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[PASS] $Title" -ForegroundColor Green
}

Push-Location $RepoRoot
try {
    Invoke-Step -Title 'Ruff lint (src tests)' -Action {
        uv run ruff check src tests
    }

    Invoke-Step -Title 'Ruff format check (src tests)' -Action {
        uv run ruff format --check src tests
    }

    Invoke-Step -Title 'Ty static type check (src)' -Action {
        uv run ty check src
    }

    Invoke-Step -Title 'Pytest unit & regression suite' -Action {
        uv run pytest
    }

    $HasCargoToml = Test-Path (Join-Path $RepoRoot 'Cargo.toml')
    $CargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
    $PrepushTargetDir = Join-Path $RepoRoot 'target-prepush'
    $PrevRustDocFlags = $env:RUSTDOCFLAGS
    if ($HasCargoToml) {
        if ($null -eq $CargoCmd) {
            Write-Host "[FAIL] Cargo.toml present but 'cargo' is not installed on PATH" -ForegroundColor Red
            exit 1
        }
        try {
            Invoke-Step -Title 'Rust fmt check (workspace)' -Action {
                cargo fmt --all -- --check
            }

            Invoke-Step -Title 'Rust clippy -D warnings (workspace)' -Action {
                cargo clippy --workspace --all-targets --locked --target-dir $PrepushTargetDir -- -D warnings
            }

            Invoke-Step -Title 'Rust test (workspace)' -Action {
                cargo test --workspace --locked --target-dir $PrepushTargetDir
            }

            Invoke-Step -Title 'Rust doc -D warnings (workspace)' -Action {
                $env:RUSTDOCFLAGS = '-D warnings'
                cargo doc --workspace --no-deps --locked --target-dir $PrepushTargetDir
            }

            $CargoDenyCmd = Get-Command cargo-deny -ErrorAction SilentlyContinue
            if ($null -ne $CargoDenyCmd) {
                Invoke-Step -Title 'Rust supply-chain audit (cargo deny)' -Action {
                    cargo deny check licenses bans sources
                }
            }
        }
        finally {
            if ($null -eq $PrevRustDocFlags) {
                Remove-Item Env:RUSTDOCFLAGS -ErrorAction SilentlyContinue
            } else {
                $env:RUSTDOCFLAGS = $PrevRustDocFlags
            }
            if (Test-Path -LiteralPath $PrepushTargetDir) {
                Remove-Item -LiteralPath $PrepushTargetDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }

    Write-Host "`n==> Security & IP Leak Scan" -ForegroundColor Cyan

    # Gather candidate files (prefer git index + untracked non-ignored files when in a git repo)
    $FilesToScan = New-Object System.Collections.Generic.List[string]
    $IsGitRepo = Test-Path (Join-Path $RepoRoot '.git')
    if ($IsGitRepo) {
        $global:LASTEXITCODE = 0
        $Tracked = & git -c core.quotepath=false ls-files
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[FAIL] git ls-files failed" -ForegroundColor Red
            exit 1
        }
        $global:LASTEXITCODE = 0
        $Untracked = & git -c core.quotepath=false ls-files --others --exclude-standard
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[FAIL] git ls-files --others failed" -ForegroundColor Red
            exit 1
        }
        foreach ($RelPath in @($Tracked) + @($Untracked)) {
            if (-not [string]::IsNullOrWhiteSpace($RelPath)) {
                $FullPath = Join-Path $RepoRoot $RelPath
                if (Test-Path -LiteralPath $FullPath -PathType Leaf) {
                    $FilesToScan.Add($FullPath)
                }
            }
        }
    } else {
        $ExcludedDirs = @('.venv', '.git', '__pycache__', '.mypy_cache', '.ruff_cache', '.pytest_cache', 'dist', 'build', 'target', 'target-prepush')
        Get-ChildItem -Path $RepoRoot -Recurse -File -Force | ForEach-Object {
            $Rel = $_.FullName.Substring($RepoRoot.Length).TrimStart('\', '/')
            $Parts = $Rel -split '[\\/]'
            $Skip = $false
            foreach ($Part in $Parts) {
                if ($ExcludedDirs -contains $Part) {
                    $Skip = $true
                    break
                }
            }
            if (-not $Skip) {
                $FilesToScan.Add($_.FullName)
            }
        }
    }

    # Forbidden file names / extensions (never allowed in repo)
    $ForbiddenFilePatterns = @(
        '^\.env$',
        '^\.env\.(?!example$).+',
        '\.priv\.json$',
        '\.key$',
        '\.pem$',
        '\.p12$',
        '\.pfx$',
        '\.lic$',
        '^contacts\.json$'
    )

    # Construct forbidden content regexes dynamically so this script does not self-trigger
    $ContentRules = @(
        @{
            Name    = 'Private Key Material'
            Pattern = ('-----BEGIN ' + '(?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?' + 'PRIVATE KEY-----')
        },
        @{
            Name    = 'Hugging Face Access Token'
            Pattern = ('(?<![A-Za-z0-9_])' + 'hf' + '_[A-Za-z0-9]{20,}')
        },
        @{
            Name    = 'GitHub Access Token'
            Pattern = ('(?<![A-Za-z0-9_])(?:' + 'ghp' + '_[A-Za-z0-9]+|' + 'github_pat' + '_[A-Za-z0-9_]+)')
        }
    )

    # Optional maintainer-private denylist: QURAQ_LEAK_DENYLIST names a UTF-8 file with one
    # regex per line (blank lines and '#' comments ignored). Patterns are never echoed.
    $DenylistRules = New-Object System.Collections.Generic.List[object]
    $DenylistPath = $env:QURAQ_LEAK_DENYLIST
    if ($null -ne $DenylistPath) {
        if ([string]::IsNullOrWhiteSpace($DenylistPath) -or -not (Test-Path -LiteralPath $DenylistPath -PathType Leaf)) {
            Write-Host "[FAIL] QURAQ_LEAK_DENYLIST is set but its file is missing or unreadable" -ForegroundColor Red
            exit 1
        }
        try {
            $DenylistLines = [System.IO.File]::ReadAllLines($DenylistPath, (New-Object System.Text.UTF8Encoding($false, $true)))
        } catch {
            Write-Host "[FAIL] QURAQ_LEAK_DENYLIST file is not readable UTF-8" -ForegroundColor Red
            exit 1
        }
        for ($LineNo = 1; $LineNo -le $DenylistLines.Length; $LineNo++) {
            $Entry = $DenylistLines[$LineNo - 1].Trim()
            if ($Entry.Length -eq 0 -or $Entry.StartsWith('#')) {
                continue
            }
            try {
                $Compiled = New-Object System.Text.RegularExpressions.Regex($Entry, [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
            } catch {
                Write-Host "[FAIL] QURAQ_LEAK_DENYLIST line $LineNo is not a valid regex" -ForegroundColor Red
                exit 1
            }
            $DenylistRules.Add(@{ Name = "private_denylist:$LineNo"; Regex = $Compiled })
        }
    }

    $Violations = New-Object System.Collections.Generic.List[string]
    $BinaryExtensions = @('.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico', '.pdf', '.zip', '.gz', '.tar', '.wav', '.flac', '.mp3', '.parquet', '.safetensors', '.pt', '.bin', '.onnx', '.pyc')

    foreach ($FilePath in $FilesToScan) {
        $RelPath = $FilePath.Substring($RepoRoot.Length).TrimStart('\', '/').Replace('\', '/')
        $FileName = [System.IO.Path]::GetFileName($FilePath)
        $Ext = [System.IO.Path]::GetExtension($FilePath).ToLowerInvariant()

        foreach ($NamePattern in $ForbiddenFilePatterns) {
            if ($FileName -match $NamePattern) {
                $Violations.Add("[FILENAME] $RelPath matches forbidden pattern '$NamePattern'")
            }
        }

        if ($BinaryExtensions -contains $Ext) {
            continue
        }

        $Bytes = [System.IO.File]::ReadAllBytes($FilePath)
        if ($Bytes.Length -eq 0) {
            continue
        }

        # Decode UTF-16 BOM text files before NUL-byte binary skipping
        $Text = $null
        if ($Bytes.Length -ge 2 -and $Bytes[0] -eq 0xFF -and $Bytes[1] -eq 0xFE) {
            $Text = [System.Text.Encoding]::Unicode.GetString($Bytes, 2, $Bytes.Length - 2)
        } elseif ($Bytes.Length -ge 2 -and $Bytes[0] -eq 0xFE -and $Bytes[1] -eq 0xFF) {
            $Text = [System.Text.Encoding]::BigEndianUnicode.GetString($Bytes, 2, $Bytes.Length - 2)
        } else {
            $HasNul = $false
            $CheckLen = [Math]::Min($Bytes.Length, 8192)
            for ($i = 0; $i -lt $CheckLen; $i++) {
                if ($Bytes[$i] -eq 0) {
                    $HasNul = $true
                    break
                }
            }
            if ($HasNul) {
                continue
            }
            $Text = [System.Text.Encoding]::UTF8.GetString($Bytes)
        }

        foreach ($Rule in $ContentRules) {
            if ([regex]::IsMatch($Text, $Rule.Pattern)) {
                $Violations.Add("[CONTENT: $($Rule.Name)] $RelPath")
            }
        }
        foreach ($Rule in $DenylistRules) {
            if ($Rule.Regex.IsMatch($Text)) {
                $Violations.Add("[CONTENT: $($Rule.Name)] $RelPath")
            }
        }
    }

    if ($Violations.Count -gt 0) {
        Write-Host "[FAIL] Security & IP Leak Scan found $($Violations.Count) violation(s):" -ForegroundColor Red
        foreach ($V in $Violations) {
            Write-Host "  - $V" -ForegroundColor Red
        }
        exit 1
    }

    Write-Host "[PASS] Security & IP Leak Scan ($($FilesToScan.Count) files checked, 0 violations)" -ForegroundColor Green
    Write-Host "`nAll pre-push checks passed." -ForegroundColor Green
}
finally {
    Pop-Location
}
