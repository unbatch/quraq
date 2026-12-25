//! Safe audio path validation, `AudioManifestEntry`-compatible JSONL schema,
//! normalized text deduplication keys, and Windows-safe atomic manifest writing.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use unicode_normalization::UnicodeNormalization;

use crate::error::DataPrepError;

/// Default sample rate (Hz) used when `sample_rate_hz` is omitted in JSONL.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Maximum permitted byte length of a single JSONL manifest line (1 MiB anti-DoS cap).
pub const MAX_MANIFEST_LINE_BYTES: usize = 1_048_576;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

const fn default_sample_rate_hz() -> u32 {
    DEFAULT_SAMPLE_RATE_HZ
}

/// Serde-compatible representation of Quraq's `AudioManifestEntry` JSONL record.
///
/// Preserves both the structured `metadata` value and any additional schema fields
/// (such as `words`, `speakers`, `channel`, `parent_id`, `parent_start_s`, or
/// custom extensions) via [`Self::extra`] so round-tripping never drops information.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestEntry {
    /// Unique utterance identifier.
    pub id: String,
    /// Relative path to the audio file under the corpus root.
    pub audio_path: String,
    /// Utterance duration in seconds.
    #[serde(alias = "duration")]
    pub duration_s: f64,
    /// Audio sample rate in Hertz (defaults to `16_000`).
    #[serde(default = "default_sample_rate_hz")]
    pub sample_rate_hz: u32,
    /// Transcript text (may be empty for unannotated VAD segments).
    pub text: String,
    /// Optional dataset identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    /// Optional BCP-47 or corpus language tag (e.g., `kk`, `ru`, `kk-ru`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Optional corpus split (e.g., `train`, `dev`, `test`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<String>,
    /// Optional speaker identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_id: Option<String>,
    /// Optional source video or recording identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_id: Option<String>,
    /// Optional start offset in seconds within a parent audio file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_offset_s: Option<f64>,
    /// Optional arbitrary metadata JSON object/value preserved verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    /// Any additional fields present on the JSON object, preserved without loss.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Compute a canonical Unicode-NFC, case-folded (`ß`/`ẞ -> ss`), alphanumeric
/// deduplication key matching `quraq_text::hygiene::text_dedup_key`.
///
/// All non-alphanumeric characters (whitespace, punctuation, symbols) are stripped.
/// Empty or punctuation-only inputs produce `""`.
#[must_use]
pub fn text_dedup_key(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for ch in text.nfc() {
        match ch {
            'ß' | 'ẞ' => folded.push_str("ss"),
            other => {
                for lower in other.to_lowercase() {
                    folded.push(lower);
                }
            }
        }
    }
    folded.nfc().filter(|c| c.is_alphanumeric()).collect()
}

fn validate_audio_path_syntax(audio_path: &str) -> Result<(), DataPrepError> {
    if audio_path.is_empty() || audio_path.trim().is_empty() {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "audio_path must be non-empty",
        ));
    }

    if audio_path != audio_path.trim() {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "audio_path must not have leading or trailing whitespace",
        ));
    }

    if audio_path.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "audio_path contains NUL or ASCII control characters",
        ));
    }

    // Reject UNC and device prefixes (`\\server\share`, `//server/share`, `/\...`, `\/...`, `\\?\...`).
    let norm = audio_path.replace('\\', "/");
    if norm.starts_with("//") {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "UNC and device path prefixes are forbidden",
        ));
    }

    // Reject drive-less root-relative Windows paths like `\Windows\System32\cmd.exe`.
    if audio_path.starts_with('\\') {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "drive-less root-relative backslash paths are forbidden",
        ));
    }

    let bytes = audio_path.as_bytes();
    let has_win_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if has_win_drive {
        if !matches!(bytes.get(2).copied(), Some(b'\\' | b'/')) {
            return Err(DataPrepError::unsafe_path(
                audio_path,
                "Windows drive-relative paths are forbidden",
            ));
        }
        if audio_path[2..].contains(':') {
            return Err(DataPrepError::unsafe_path(
                audio_path,
                "NTFS Alternate Data Stream colon syntax is forbidden",
            ));
        }
    } else if audio_path.contains(':') {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "drive prefixes and colon/ADS syntax are forbidden",
        ));
    }

    if audio_path.split(['/', '\\']).any(|seg| seg == "..")
        || Path::new(audio_path)
            .components()
            .any(|comp| matches!(comp, Component::ParentDir))
    {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "parent directory traversal ('..') is forbidden",
        ));
    }

    Ok(())
}

/// Validate `audio_path` against an already-canonicalized directory root.
pub(crate) fn validate_safe_audio_path_with_canonical_root(
    audio_path: &str,
    canonical_root: &Path,
) -> Result<PathBuf, DataPrepError> {
    validate_audio_path_syntax(audio_path)?;

    let raw_path = Path::new(audio_path);
    let candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else if audio_path.starts_with('/') {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "absolute POSIX path cannot resolve inside non-POSIX allowed_root",
        ));
    } else {
        let mut rel_path = PathBuf::new();
        for segment in audio_path.split(['/', '\\']) {
            if segment.is_empty() || segment == "." {
                continue;
            }
            rel_path.push(segment);
        }

        if rel_path.as_os_str().is_empty() {
            return Err(DataPrepError::unsafe_path(
                audio_path,
                "audio_path resolves to an empty relative path",
            ));
        }

        for comp in rel_path.components() {
            if !matches!(comp, Component::Normal(_)) {
                return Err(DataPrepError::unsafe_path(
                    audio_path,
                    "forbidden non-normal path component",
                ));
            }
        }
        canonical_root.join(&rel_path)
    };

    let canonical_target = fs::canonicalize(&candidate).map_err(|err| {
        DataPrepError::unsafe_path(
            audio_path,
            format!("target audio file cannot be resolved: {err}"),
        )
    })?;

    if !canonical_target.starts_with(canonical_root) || canonical_target == canonical_root {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "resolved path escapes allowed_root",
        ));
    }

    let meta = fs::metadata(&canonical_target)
        .map_err(|source| DataPrepError::io(&canonical_target, source))?;
    if !meta.is_file() {
        return Err(DataPrepError::unsafe_path(
            audio_path,
            "resolved audio_path is not a regular file",
        ));
    }

    Ok(canonical_target)
}

/// Validate that `audio_path` resolves safely to a regular file strictly inside
/// `allowed_root` (matching Quraq Python's `manifest.validate_safe_audio_path`).
///
/// Accepts safe relative paths as well as canonicalizable absolute paths whose
/// resolved target resides strictly inside `allowed_root`.
///
/// Rejects:
/// - Empty strings, whitespace-only strings, or leading/trailing whitespace.
/// - NUL (`\0`) and ASCII control characters (`< 0x20` or `0x7F`).
/// - UNC / device prefixes (`\\server\share`, `//server/share`, `/\...`, `\/...`).
/// - Windows drive-relative paths (`C:clip.wav`), drive-less leading `\`, or NTFS ADS (`:`).
/// - Any parent-directory traversal component (`..`), whether separated by `/` or `\`.
/// - Absolute paths or symlink/junction escapes whose canonical target leaves `allowed_root`.
/// - Missing files, directories, or non-regular files.
///
/// # Errors
///
/// Returns [`DataPrepError::UnsafePath`] if the path violates any security check,
/// points outside `allowed_root`, does not exist, or is not a regular file; or
/// [`DataPrepError::Io`] if `allowed_root` itself cannot be canonicalized.
pub fn validate_safe_audio_path(
    audio_path: &str,
    allowed_root: &Path,
) -> Result<PathBuf, DataPrepError> {
    let canonical_root =
        fs::canonicalize(allowed_root).map_err(|source| DataPrepError::io(allowed_root, source))?;
    if !canonical_root.is_dir() {
        return Err(DataPrepError::unsafe_path(
            allowed_root.display().to_string(),
            "allowed_root must be an existing directory",
        ));
    }
    validate_safe_audio_path_with_canonical_root(audio_path, &canonical_root)
}

/// Read a single UTF-8 line from `reader` with a hard byte cap (`max_bytes`).
///
/// Returns `Ok(None)` at EOF, `Ok(Some(line))` for a valid line (without trailing
/// `\r`/`\n`), or [`DataPrepError::InvalidManifest`] if the line exceeds `max_bytes`
/// or is not valid UTF-8.
pub(crate) fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
    line_no: usize,
    path: &Path,
) -> Result<Option<String>, DataPrepError> {
    buf.clear();
    let mut eof = false;

    loop {
        let available = reader
            .fill_buf()
            .map_err(|source| DataPrepError::io(path, source))?;
        if available.is_empty() {
            eof = true;
            break;
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let to_take = nl_pos + 1;
            if buf.len().saturating_add(to_take) > max_bytes {
                return Err(DataPrepError::InvalidManifest {
                    line: line_no,
                    reason: format!("line exceeds maximum allowed {max_bytes} bytes"),
                });
            }
            buf.extend_from_slice(&available[..to_take]);
            reader.consume(to_take);
            break;
        }

        let len = available.len();
        if buf.len().saturating_add(len) > max_bytes {
            return Err(DataPrepError::InvalidManifest {
                line: line_no,
                reason: format!("line exceeds maximum allowed {max_bytes} bytes"),
            });
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }

    if eof && buf.is_empty() {
        return Ok(None);
    }

    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }

    let decoded =
        String::from_utf8(std::mem::take(buf)).map_err(|err| DataPrepError::InvalidManifest {
            line: line_no,
            reason: format!("invalid UTF-8: {err}"),
        })?;
    Ok(Some(decoded))
}

/// Stream-read and deserialize all [`ManifestEntry`] rows from a UTF-8 JSONL file.
///
/// Enforces [`MAX_MANIFEST_LINE_BYTES`] per line before UTF-8 decoding or JSON
/// parsing to prevent unbounded memory allocation on malformed inputs.
///
/// # Errors
///
/// Returns [`DataPrepError::Io`] if the file cannot be opened or read, or
/// [`DataPrepError::InvalidManifest`] if any non-blank line exceeds the size limit,
/// is invalid UTF-8, or fails JSON deserialization.
pub fn read_manifest_jsonl(path: &Path) -> Result<Vec<ManifestEntry>, DataPrepError> {
    let file = File::open(path).map_err(|source| DataPrepError::io(path, source))?;
    let mut reader = BufReader::new(file);
    let mut entries = Vec::new();
    let mut scratch = Vec::with_capacity(512);
    let mut line_no = 0_usize;

    loop {
        line_no += 1;
        let Some(line) = read_bounded_line(
            &mut reader,
            &mut scratch,
            MAX_MANIFEST_LINE_BYTES,
            line_no,
            path,
        )?
        else {
            break;
        };

        if line.trim().is_empty() {
            continue;
        }

        let entry: ManifestEntry =
            serde_json::from_str(&line).map_err(|err| DataPrepError::InvalidManifest {
                line: line_no,
                reason: format!("invalid JSON entry: {err}"),
            })?;
        entries.push(entry);
    }

    Ok(entries)
}

/// RAII cleanup guard for an uncommitted temporary file.
pub(crate) struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    /// Create a guard that removes `path` on drop unless [`Self::disarm`] is called.
    pub(crate) const fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// Borrow the guarded temporary path.
    pub(crate) fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Disarm removal after the temporary file has been atomically renamed into place.
    pub(crate) fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = fs::remove_file(p);
        }
    }
}

fn is_symlink_or_reparse_point(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

/// Check that `target` is not an existing symlink or Windows NTFS junction/reparse point.
pub(crate) fn ensure_not_symlink(target: &Path) -> Result<(), DataPrepError> {
    match fs::symlink_metadata(target) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) {
                return Err(DataPrepError::unsafe_path(
                    target.display().to_string(),
                    "refusing to use or overwrite symlink/junction target",
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(DataPrepError::io(target, source)),
    }
}

/// Create a unique temporary file in `parent_dir` using `O_CREAT | O_EXCL` semantics.
pub(crate) fn create_unique_temp_file(
    parent_dir: &Path,
    file_stem: &str,
) -> Result<(File, TempFileGuard), DataPrepError> {
    let pid = std::process::id();
    for _ in 0..1024 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent_dir.join(format!(".{file_stem}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, TempFileGuard::new(candidate))),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(source) => return Err(DataPrepError::io(candidate, source)),
        }
    }

    Err(DataPrepError::io(
        parent_dir,
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary file after 1024 attempts",
        ),
    ))
}

/// Atomically replace `target` with `tmp_path` (Windows- and POSIX-safe).
///
/// The caller MUST close any open file handle to `tmp_path` before calling this
/// function, because Windows refuses to rename open files.
pub(crate) fn atomic_replace(tmp_path: &Path, target: &Path) -> Result<(), DataPrepError> {
    ensure_not_symlink(target)?;
    fs::rename(tmp_path, target).map_err(|source| DataPrepError::io(target, source))
}

/// Atomically write `entries` as UTF-8 JSONL to `path`.
///
/// Writes to a uniquely named temporary file in the destination directory, flushes
/// and calls `sync_all`, closes the file handle, and performs a Windows-safe atomic
/// rename into `path`. Refuses to overwrite symlinks.
///
/// Returns the number of entries written.
///
/// # Errors
///
/// Returns [`DataPrepError::UnsafePath`] if `path` is a symlink,
/// [`DataPrepError::Json`] if serialization fails, or [`DataPrepError::Io`] on
/// filesystem errors.
pub fn write_manifest_atomic(
    path: &Path,
    entries: &[ManifestEntry],
) -> Result<usize, DataPrepError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent).map_err(|source| DataPrepError::io(parent, source))?;
    ensure_not_symlink(path)?;

    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("manifest");
    let (file, mut guard) = create_unique_temp_file(parent, stem)?;

    {
        let mut writer = BufWriter::new(file);
        for entry in entries {
            let line = serde_json::to_string(entry)?;
            writer
                .write_all(line.as_bytes())
                .map_err(|source| DataPrepError::io(path, source))?;
            writer
                .write_all(b"\n")
                .map_err(|source| DataPrepError::io(path, source))?;
        }
        writer
            .flush()
            .map_err(|source| DataPrepError::io(path, source))?;
        let inner = writer
            .into_inner()
            .map_err(|err| DataPrepError::io(path, err.into_error()))?;
        inner
            .sync_all()
            .map_err(|source| DataPrepError::io(path, source))?;
    }

    if let Some(tmp_path) = guard.path() {
        atomic_replace(tmp_path, path)?;
    }
    guard.disarm();
    Ok(entries.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_dedup_key_normalizes_nfc_case_and_punctuation() {
        // Decomposed 'й' (и + combining breve) vs precomposed 'й', plus ß -> ss matching quraq-text.
        let nfd = "Сәлем, и\u{0306}әлем!!";
        let nfc = "сәлем йәлем";
        assert_eq!(text_dedup_key(nfd), text_dedup_key(nfc));
        assert_eq!(text_dedup_key("  Hello---World! 123 "), "helloworld123");
        assert_eq!(text_dedup_key("Straße, ẞ!"), "strassess");
        assert_eq!(
            text_dedup_key("Сәлем, Kubernetes-те!  "),
            "сәлемkubernetesте"
        );
        assert_eq!(text_dedup_key("...!!!   "), "");
    }

    #[test]
    fn manifest_entry_preserves_metadata_and_extra_fields() -> Result<(), Box<dyn std::error::Error>>
    {
        let raw = r#"{"id":"u1","audio_path":"a/clip.wav","duration_s":2.5,"sample_rate_hz":16000,"text":"сәлем","dataset":"kz_call","language":"kk","split":"train","speaker_id":"spk_1","video_id":"vid_9","audio_offset_s":1.25,"metadata":{"snr_db":18.5,"tags":["clean"]},"channel":"left","words":[{"text":"сәлем","start":0.0,"end":0.8}]}"#;
        let parsed: ManifestEntry = serde_json::from_str(raw)?;
        assert_eq!(parsed.id, "u1");
        assert_eq!(parsed.speaker_id.as_deref(), Some("spk_1"));
        assert_eq!(parsed.audio_offset_s, Some(1.25));
        assert!(parsed.metadata.is_some());
        assert_eq!(
            parsed.extra.get("channel").and_then(Value::as_str),
            Some("left")
        );
        assert!(parsed.extra.contains_key("words"));

        let roundtrip_str = serde_json::to_string(&parsed)?;
        let reparsed: ManifestEntry = serde_json::from_str(&roundtrip_str)?;
        assert_eq!(parsed, reparsed);
        Ok(())
    }

    #[test]
    fn validate_safe_audio_path_rejects_malicious_inputs() -> Result<(), Box<dyn std::error::Error>>
    {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let valid_file = root.join("sub").join("ok.wav");
        fs::create_dir_all(root.join("sub"))?;
        fs::write(&valid_file, b"RIFF")?;

        let ok = validate_safe_audio_path("sub/ok.wav", root)?;
        assert_eq!(ok, fs::canonicalize(&valid_file)?);

        // Absolute path residing strictly inside allowed_root is accepted (Python parity).
        let abs_ok = validate_safe_audio_path(&valid_file.display().to_string(), root)?;
        assert_eq!(abs_ok, fs::canonicalize(&valid_file)?);

        for bad in [
            "",
            "   ",
            " sub/ok.wav",
            "sub/ok.wav ",
            "sub/ok\0.wav",
            "sub/ok\n.wav",
            "/etc/passwd",
            "\\Windows\\System32\\cmd.exe",
            "\\\\server\\share\\clip.wav",
            "//server/share/clip.wav",
            "C:\\Windows\\clip.wav",
            "C:clip.wav",
            "sub/ok.wav:hidden",
            &format!("{}:$DATA", valid_file.display()),
            "../escape.wav",
            "sub/../../escape.wav",
            "sub\\..\\..\\escape.wav",
            "sub/missing.wav",
            "sub",
        ] {
            assert!(
                validate_safe_audio_path(bad, root).is_err(),
                "expected rejection for path: {bad:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn write_manifest_atomic_overwrites_existing_file() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let manifest_path = tmp.path().join("out.jsonl");

        let e1 = ManifestEntry {
            id: "u1".to_string(),
            audio_path: "a.wav".to_string(),
            duration_s: 1.5,
            sample_rate_hz: 16_000,
            text: "first".to_string(),
            dataset: Some("ds".to_string()),
            language: Some("kk".to_string()),
            split: Some("train".to_string()),
            speaker_id: None,
            video_id: None,
            audio_offset_s: None,
            metadata: None,
            extra: Map::new(),
        };
        let mut e2 = e1.clone();
        e2.id = "u2".to_string();
        e2.text = "second".to_string();

        assert_eq!(
            write_manifest_atomic(&manifest_path, std::slice::from_ref(&e1))?,
            1
        );
        assert_eq!(
            write_manifest_atomic(&manifest_path, &[e1.clone(), e2.clone()])?,
            2
        );

        let loaded = read_manifest_jsonl(&manifest_path)?;
        assert_eq!(loaded, vec![e1, e2]);
        Ok(())
    }
}
