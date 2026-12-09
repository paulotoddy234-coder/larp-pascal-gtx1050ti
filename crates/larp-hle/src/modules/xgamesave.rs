//! XGameSave: the user's game saves, kept on the host under the title's
//! data directory, next to persistent local storage (`runtime::Title::
//! saves`), never in the cache. A provider is a folder per user and
//! service configuration, a container a folder in it.
//!
//! An update is all or nothing, as documented: each one writes a complete
//! new version of the container (`v<N>.new/`, unchanged blobs hard-linked
//! from the previous version), flushed to disk, and one directory rename
//! commits it (`v<N>`); the highest committed version is the container.
//! A crash leaves the old version or the new one, never a mix; leftovers
//! are removed on sight. Deleting a container renames it away first.
//!
//! Names are exact: a version's `manifest` holds the container's name, its
//! display name and the blob names (blob `i` is the file `i`), so case,
//! characters the host forbids, reserved device names and length never
//! reach a file name. A container's folder is its name made safe (and
//! shortened) plus a hash of the exact name, so names differing only in
//! case get different folders. Offline there is no cloud copy, so nothing
//! ever needs a sync.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::Cell;
use std::ffi::{CString, c_char, c_void};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Duration;

use super::xasync::{self, AsyncBlock, E_INVALIDARG};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, text,
};
use super::{storage, xuser};
use crate::runtime;

pub const PROVIDER: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);
/// As the title (2026) asks for it; every slot it calls takes
/// the public API's arguments in the same order as under the provider's
/// own id (older titles).
pub const IID_2026: Guid = Guid::new(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);

pub static OBJECT: Object = Object::new("game save", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

// The public API's error codes.
pub const INVALID_CONTAINER_NAME: HRESULT = 0x8083_0001_u32 as i32;
pub const NO_ACCESS: HRESULT = 0x8083_0002_u32 as i32;
pub const OUT_OF_LOCAL_STORAGE: HRESULT = 0x8083_0003_u32 as i32;
pub const UPDATE_TOO_BIG: HRESULT = 0x8083_0005_u32 as i32;
pub const QUOTA_EXCEEDED: HRESULT = 0x8083_0006_u32 as i32;
pub const BUFFER_TOO_SMALL: HRESULT = 0x8083_0007_u32 as i32;
pub const BLOB_NOT_FOUND: HRESULT = 0x8083_0008_u32 as i32;

/// Per user and title, as documented.
const QUOTA: u64 = 256 << 20;
/// What one update may write in all, as documented.
const MAX_UPDATE: usize = 16 << 20;
const MANIFEST: &str = "manifest";
/// Readable part of a container's folder name, at most.
const READABLE: usize = 100;

/// Every save operation, so none sees another's half-made version.
static SAVES: Mutex<()> = Mutex::new(());

/// Monotonic sequence number for unique staging (`.new`) and deletion (`.gone`)
/// directory names so a temporarily locked leftover never blocks a new save or
/// delete on Windows.
static UNIQUE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Backoff delays (ms) for transient Windows filesystem locks (antivirus
/// real-time scanner, search indexer, delete-pending directories).
const RETRY_DELAYS_MS: &[u64] = &[5, 10, 20, 40, 80, 160, 250];

thread_local! {
    /// True while executing on `SAVE_WORKER`. Prevents deadlock if an
    /// `Immediate`-mode completion callback synchronously starts another async
    /// save operation and waits on it.
    static IN_SAVE_WORKER: Cell<bool> = const { Cell::new(false) };
}

type SaveJob = Box<dyn FnOnce() + Send>;

/// Single dedicated FIFO worker thread for asynchronous save operations.
///
/// Running disk I/O off the calling thread prevents blocking the title on slow
/// `sync_all` calls under heavy paging and ensures completion callbacks do not
/// fire synchronously before the initiating `*Async` call returns, while a
/// single FIFO queue preserves strict ordering of consecutive operations on
/// the same container.
fn save_worker() -> &'static Mutex<mpsc::Sender<SaveJob>> {
    static WORKER: OnceLock<Mutex<mpsc::Sender<SaveJob>>> = OnceLock::new();
    WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<SaveJob>();
        std::thread::Builder::new()
            .name("xgamesave: worker".into())
            .spawn(move || {
                larp_tracy::thread_name("xgamesave: worker");
                super::placement::title_thread();
                IN_SAVE_WORKER.with(|flag| flag.set(true));
                while let Ok(job) = rx.recv() {
                    job();
                }
            })
            .expect("spawn xgamesave worker thread");
        Mutex::new(tx)
    })
}

fn schedule_save_async(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    let reentrant = IN_SAVE_WORKER.with(Cell::get);
    if reentrant {
        // Re-entered from an Immediate completion callback on `SAVE_WORKER`:
        // run on a separate thread so waiting on the nested block cannot
        // deadlock `SAVE_WORKER`.
        return xasync::pending_with(block, identity, work);
    }
    xasync::pending_with_scheduler(block, identity, work, |job| {
        let tx = save_worker().lock().unwrap_or_else(|e| e.into_inner());
        if let Err(mpsc::SendError(job)) = tx.send(job) {
            drop(tx);
            std::thread::spawn(move || {
                super::placement::title_thread();
                job();
            });
        }
    })
}

fn saves_lock() -> std::sync::MutexGuard<'static, ()> {
    SAVES.lock().unwrap_or_else(|e| e.into_inner())
}

fn is_transient_io_error(e: &std::io::Error, allow_dir_not_empty: bool) -> bool {
    if e.kind() == std::io::ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(windows)]
    {
        // ERROR_ACCESS_DENIED (5), ERROR_SHARING_VIOLATION (32),
        // ERROR_LOCK_VIOLATION (33), ERROR_DIR_NOT_EMPTY (145),
        // ERROR_DELETE_PENDING (303), ERROR_USER_MAPPED_FILE (1224).
        if let Some(code) = e.raw_os_error() {
            return matches!(code, 5 | 32 | 33 | 303 | 1224)
                || (allow_dir_not_empty && code == 145);
        }
    }
    let _ = allow_dir_not_empty;
    false
}

/// Retries a filesystem operation on transient Windows lock/scanner errors
/// (e.g. Defender holding a newly written file during directory rename).
fn retry_io<T>(
    op: &str,
    path: &Path,
    allow_dir_not_empty: bool,
    mut f: impl FnMut() -> std::io::Result<T>,
) -> std::io::Result<T> {
    let mut attempt = 0usize;
    loop {
        match f() {
            Ok(value) => {
                if attempt > 0 {
                    tracing::warn!(
                        op,
                        path = %path.display(),
                        attempts = attempt + 1,
                        "game save: filesystem op succeeded after transient retry"
                    );
                }
                return Ok(value);
            }
            Err(e) if attempt < RETRY_DELAYS_MS.len() && is_transient_io_error(&e, allow_dir_not_empty) => {
                let delay = RETRY_DELAYS_MS[attempt];
                if attempt == 0 {
                    tracing::warn!(
                        op,
                        path = %path.display(),
                        raw_os_error = ?e.raw_os_error(),
                        %e,
                        delay_ms = delay,
                        "game save: transient filesystem error, retrying"
                    );
                }
                std::thread::sleep(Duration::from_millis(delay));
                attempt += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

fn hr_hex(hr: HRESULT) -> u32 {
    hr as u32
}

fn is_staging_dir(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".new") else {
        return false;
    };
    let base = stem.split_once('.').map_or(stem, |(b, _)| b);
    version_number(base).is_some()
}

/// `name` as a file name: letters, digits, `-` and `_` stay, every other
/// byte becomes `%XX`. The result never contains a dot.
fn file_name(name: &str) -> String {
    name.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// The name behind a file name from [`file_name`]; `None` for other files.
fn decode(file: &str) -> Option<String> {
    if file.contains('.') {
        return None;
    }
    let mut out = Vec::new();
    let mut bytes = file.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let hex = [bytes.next()?, bytes.next()?];
            out.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).ok()
}

/// The container's folder: its name made safe, cut short, then `~` and a
/// hash of the exact name (64-bit FNV-1a, stable across builds).
fn container_dir(root: &Path, name: &str) -> PathBuf {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut readable = file_name(name);
    readable.truncate(READABLE); // ASCII only
    root.join(format!("{readable}~{hash:016x}"))
}

/// Documented: the path part (up to the last `/`) letters, digits, `_` and
/// `/`; the file part letters, digits, `_`, `.` and `-`, not empty, not
/// ending in `.`, no `..`; 256 characters at most.
fn valid_container(name: &str) -> bool {
    let (path, file) = name.rsplit_once('/').unwrap_or(("", name));
    name.len() <= 256
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
        && !file.is_empty()
        && !file.ends_with('.')
        && !file.contains("..")
        && file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// A committed version of a container.
#[derive(Debug)]
struct Version {
    dir: PathBuf,
    /// Includes occupied newer numbers whose version could not be read.
    highest: u64,
    name: String,
    display: String,
    /// Blob names and file sizes; blob `i` is the file `i`.
    blobs: Vec<(String, u64)>,
    /// Manifest modification timestamp (seconds since UNIX epoch), or 0.
    modified: i64,
}

impl Version {
    fn blob(&self, i: usize) -> PathBuf {
        self.dir.join(i.to_string())
    }

    fn total_bytes(&self) -> u64 {
        self.blobs.iter().map(|(_, size)| *size).sum()
    }
}

/// The manifest: length-prefixed strings (u32 LE): container name, display
/// name, then each blob name.
fn manifest(name: &str, display: &str, blobs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in [name, display].into_iter().chain(blobs.iter().copied()) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn parse_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

fn version_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix('v')?;
    if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// VIctory's recovery rule: establish a readable version before pruning
/// any older one. A broken newer directory keeps its number, not its priority.
fn current(dir: &Path) -> std::io::Result<Option<Version>> {
    let mut committed = Vec::new();
    let mut highest = 0;
    let entries = retry_io("read_dir", dir, false, || std::fs::read_dir(dir))?;
    for entry in entries {
        let entry = entry?;
        let file = entry.file_name();
        let file = file.to_string_lossy();
        if let Some(n) = version_number(&file) {
            highest = highest.max(n);
            if entry.file_type()?.is_dir() {
                committed.push(n);
            }
        } else if is_staging_dir(&file) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
    committed.sort_unstable_by(|a, b| b.cmp(a));
    for (i, number) in committed.iter().enumerate() {
        let path = dir.join(format!("v{number}"));
        let manifest_path = path.join(MANIFEST);
        let manifest = match retry_io("read_manifest", &manifest_path, false, || {
            std::fs::read(&manifest_path)
        }) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        let Some(mut names) = parse_manifest(&manifest) else {
            tracing::warn!(dir = %path.display(), "game save: skipping corrupt manifest");
            continue;
        };
        let blob_names = names.split_off(2);
        let Ok([name, display]) = <[String; 2]>::try_from(names) else {
            continue;
        };
        let expected = container_dir(Path::new(""), &name);
        if !dir
            .file_name()
            .zip(expected.file_name())
            .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
        {
            continue;
        }
        let mut blobs = Vec::with_capacity(blob_names.len());
        let mut complete = true;
        for (b, blob_name) in blob_names.into_iter().enumerate() {
            let blob_path = path.join(b.to_string());
            match retry_io("blob_metadata", &blob_path, false, || {
                std::fs::metadata(&blob_path)
            }) {
                Ok(m) if m.is_file() => blobs.push((blob_name, m.len())),
                Ok(_) => {
                    complete = false;
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    complete = false;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        if !complete {
            tracing::warn!(
                dir = %path.display(),
                container = %name,
                "game save: skipping incomplete committed version"
            );
            continue;
        }
        let modified = retry_io("manifest_metadata", &manifest_path, false, || {
            std::fs::metadata(&manifest_path)
        })
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64);
        for old in &committed[i + 1..] {
            let _ = std::fs::remove_dir_all(dir.join(format!("v{old}")));
        }
        return Ok(Some(Version {
            dir: path,
            highest,
            name,
            display,
            blobs,
            modified,
        }));
    }
    if highest == 0 {
        Ok(None)
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "no complete committed save version",
        ))
    }
}

/// The version of container `name` in `dir`; none for a missing container
/// or another name that hashes alike.
fn current_named(dir: &Path, name: &str) -> std::io::Result<Option<Version>> {
    match current(dir) {
        Ok(v) => Ok(v.filter(|v| v.name == name)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Like [`current_named`], and if no versioned container exists yet, checks
/// whether an unmigrated old-layout folder is still waiting (e.g. a previous
/// migration at provider open was blocked by an external file lock) and retries
/// migrating it on demand.
fn current_or_migrate(dir: &Path, name: &str) -> std::io::Result<Option<Version>> {
    if let Some(v) = current_named(dir, name)? {
        return Ok(Some(v));
    }
    if let Some(root) = dir.parent() {
        let old = root.join(file_name(name));
        if old.is_dir() && migrate(root, name, &old).is_some() {
            return current_named(dir, name);
        }
    }
    Ok(None)
}

/// A blob of a new version: new data, or the previous version's file.
enum Source<'a> {
    Data(&'a [u8]),
    Kept(PathBuf),
}

/// Writes version `number` of the container in `dir` and commits it.
fn commit(
    dir: &Path,
    number: u64,
    name: &str,
    display: &str,
    blobs: &[(&str, Source<'_>)],
) -> std::io::Result<()> {
    // Use a unique staging directory name so a leftover locked `.new` folder
    // from an earlier interrupted save cannot block this commit.
    let seq = UNIQUE_SEQ.fetch_add(1, Ordering::Relaxed);
    let staged = dir.join(format!("v{number}.{}-{seq}.new", std::process::id()));
    retry_io("create_dir_all", &staged, false, || {
        std::fs::create_dir_all(&staged)
    })?;
    let write = |path: PathBuf, data: &[u8]| -> std::io::Result<()> {
        retry_io("write_file", &path, false, || {
            let mut file = std::fs::File::create(&path)?;
            file.write_all(data)?;
            file.sync_all()
        })
    };
    let result = (|| -> std::io::Result<()> {
        for (i, (_, source)) in blobs.iter().enumerate() {
            let path = staged.join(i.to_string());
            match source {
                Source::Data(data) => write(path, data)?,
                // Files are never changed in place, so sharing one is safe.
                Source::Kept(from) => retry_io("hard_link", &path, false, || {
                    std::fs::hard_link(from, &path)
                })
                .or_else(|_| {
                    retry_io("copy_kept_blob", &path, false, || {
                        std::fs::copy(from, &path)?;
                        let file = std::fs::OpenOptions::new()
                            .read(true)
                            .write(true)
                            .open(&path)?;
                        file.sync_all()
                    })
                })?,
            }
        }
        let names: Vec<&str> = blobs.iter().map(|(n, _)| *n).collect();
        write(staged.join(MANIFEST), &manifest(name, display, &names))?;
        let target = dir.join(format!("v{number}"));
        // On Windows, antivirus real-time scanners can briefly hold a handle
        // to newly written files inside `staged`, causing directory `rename`
        // to fail with ERROR_ACCESS_DENIED / ERROR_SHARING_VIOLATION.
        retry_io("rename_commit", &target, false, || {
            std::fs::rename(&staged, &target)
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(&staged);
    }
    result
}

/// The committed container versions under a provider's root, deduplicated by
/// exact name; containers in the old one-file-per-blob layout are converted
/// first.
fn container_versions(root: &Path) -> Vec<Version> {
    let entries = match retry_io("read_dir_root", root, false, || std::fs::read_dir(root)) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => {
            tracing::warn!(root = %root.display(), %e, "game save: failed to scan provider root");
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let file = entry.file_name().to_string_lossy().into_owned();
        if !path.is_dir() {
            continue;
        }
        if file.ends_with(".gone") {
            let _ = std::fs::remove_dir_all(&path);
        } else if file.contains('~') {
            match current(&path) {
                Ok(Some(v)) => out.push(v),
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(
                        dir = %path.display(),
                        %e,
                        "game save: skipping unreadable container during scan"
                    );
                }
            }
        } else if let Some(name) = decode(&file)
            && let Some(dir) = migrate(root, &name, &path)
        {
            match current_named(&dir, &name) {
                Ok(Some(v)) => out.push(v),
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(
                        container = %name,
                        dir = %dir.display(),
                        %e,
                        "game save: failed to read container after migration"
                    );
                }
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.dir.cmp(&b.dir)));
    out.dedup_by(|a, b| a.name == b.name);
    out
}

#[cfg(test)]
fn containers(root: &Path) -> Vec<(String, PathBuf)> {
    container_versions(root)
        .into_iter()
        .filter_map(|v| Some((v.name, v.dir.parent()?.to_path_buf())))
        .collect()
}

/// Moves a container of the old layout (blob files named by encoded name,
/// a `.display` file) into a committed version, then removes it.
fn migrate(root: &Path, name: &str, old: &Path) -> Option<PathBuf> {
    let dir = container_dir(root, name);
    let refused = |what: &Path, e: std::io::Error| -> Option<PathBuf> {
        tracing::warn!(
            container = name,
            file = %what.display(),
            %e,
            "game save: not moved to the versioned layout yet"
        );
        None
    };
    let done = match current_named(&dir, name) {
        Ok(v) => v.is_some(), // a crash after the commit
        Err(e) => return refused(&dir, e),
    };
    if !done {
        // Every blob is read or nothing is moved: a blob left out here would
        // be deleted with the old folder below, now or at a later open. What
        // cannot be read now (another program holds it) stays where it is.
        let display_path = old.join(".display");
        let display = match retry_io("migrate_read_display", &display_path, false, || {
            std::fs::read_to_string(&display_path)
        }) {
            Ok(display) => display,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return refused(&display_path, e),
        };
        let mut blobs: Vec<(String, Vec<u8>)> = Vec::new();
        let entries = match retry_io("migrate_read_dir", old, false, || std::fs::read_dir(old)) {
            Ok(entries) => entries,
            Err(e) => return refused(old, e),
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => return refused(old, e),
            };
            let Some(blob) = entry.file_name().to_str().and_then(decode) else {
                continue;
            };
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let blob_path = entry.path();
            match retry_io("migrate_read_blob", &blob_path, false, || {
                std::fs::read(&blob_path)
            }) {
                Ok(data) => blobs.push((blob, data)),
                Err(e) => return refused(&blob_path, e),
            }
        }
        blobs.sort();
        let sources: Vec<_> = blobs
            .iter()
            .map(|(n, d)| (n.as_str(), Source::Data(d)))
            .collect();
        if let Err(e) = commit(&dir, 1, name, &display, &sources) {
            return refused(&dir, e);
        }
    }
    if let Err(e) = retry_io("migrate_remove_old", old, true, || {
        std::fs::remove_dir_all(old)
    }) {
        // The committed versioned copy is already complete; keep returning it
        // and let a future scan finish removing the old folder.
        tracing::warn!(
            container = name,
            old = %old.display(),
            %e,
            "game save: migrated to versioned layout, old folder removal deferred"
        );
    } else {
        tracing::debug!(container = name, "game save: moved to the versioned layout");
    }
    Some(dir)
}

fn used_bytes(root: &Path) -> u64 {
    container_versions(root)
        .iter()
        .map(Version::total_bytes)
        .sum()
}

struct Provider {
    root: PathBuf,
}
#[derive(Clone)]
struct Container {
    name: String,
    dir: PathBuf,
}
#[derive(Clone)]
struct Update {
    name: String,
    dir: PathBuf,
    display: Option<String>,
    /// Blob writes (`Some`) and deletions (`None`), in order. Payloads are
    /// reference-counted so async submission snapshots the update cheaply and
    /// safely even if the title closes the update handle immediately after.
    changes: Vec<(String, Option<Arc<[u8]>>)>,
}

impl Update {
    fn payload_bytes(&self) -> usize {
        self.changes
            .iter()
            .map(|(_, d)| d.as_ref().map_or(0, |b| b.len()))
            .sum()
    }
}

/// A handle we gave out.
fn get<'a, T>(handle: *const T) -> Option<&'a T> {
    // SAFETY: handles are boxes we created and the title has not closed.
    unsafe { handle.as_ref() }
}
fn give<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}
fn take<T>(handle: *mut T) {
    if !handle.is_null() {
        // SAFETY: as in `get`; closing ends the handle.
        drop(unsafe { Box::from_raw(handle) });
    }
}

impl Provider {
    /// The provider for the only user and `config` (the service
    /// configuration id), under `saves`. An empty id names no
    /// configuration, like none: as a folder name it would be the user's
    /// folder itself, where the other configurations' folders are.
    fn open(saves: &Path, config: Option<&str>) -> Result<Provider, HRESULT> {
        let config = config.filter(|c| !c.is_empty()).unwrap_or("default");
        let root = saves
            .join(format!("{:016X}", xuser::XUID))
            .join(file_name(config));
        let _saves = saves_lock();
        if let Err(e) = retry_io("create_provider_root", &root, false, || {
            std::fs::create_dir_all(&root)
        }) {
            return Err(io_error(&root, &e));
        }
        container_versions(&root); // converts old containers now
        Ok(Provider { root })
    }

    fn container(&self, name: &str) -> Container {
        Container {
            name: name.to_owned(),
            dir: container_dir(&self.root, name),
        }
    }
}

/// Quota left under a provider's root, or less if the host disk is fuller.
fn remaining(root: &Path) -> u64 {
    QUOTA
        .saturating_sub(used_bytes(root))
        .min(storage::disk_free(root))
}

fn remaining_locked(root: &Path) -> u64 {
    let _saves = saves_lock();
    remaining(root)
}

/// Why an update writing `written` bytes, `replaced` of them over blobs it
/// replaces, does not fit: past the per-user quota (`used` bytes kept), or
/// past the host disk's `free` bytes, which is not the user's quota (the
/// new version is written before the old one goes, so nothing it replaces
/// counts there).
fn no_room(written: u64, replaced: u64, used: u64, free: u64) -> Option<HRESULT> {
    if written > QUOTA.saturating_sub(used) + replaced {
        Some(QUOTA_EXCEEDED)
    } else if written > free {
        Some(OUT_OF_LOCAL_STORAGE)
    } else {
        None
    }
}

fn io_error(dir: &Path, e: &std::io::Error) -> HRESULT {
    tracing::warn!(
        dir = %dir.display(),
        kind = ?e.kind(),
        raw_os_error = ?e.raw_os_error(),
        %e,
        "game save: failed"
    );
    if e.kind() == std::io::ErrorKind::StorageFull {
        OUT_OF_LOCAL_STORAGE
    } else {
        NO_ACCESS
    }
}

impl Update {
    /// Applies the update as one new version of the container.
    fn submit(&self) -> HRESULT {
        let _saves = saves_lock();
        let current = match current_or_migrate(&self.dir, &self.name) {
            Ok(Some(v)) => Some(v),
            Ok(None) => match current(&self.dir) {
                Ok(Some(other)) => {
                    // Another container's name hashes alike: never mix the two.
                    tracing::warn!(
                        container = %self.name,
                        existing = %other.name,
                        dir = %self.dir.display(),
                        "game save: hash collision with existing container"
                    );
                    return NO_ACCESS;
                }
                Ok(None) => None,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return io_error(&self.dir, &e),
            },
            Err(e) => return io_error(&self.dir, &e),
        };
        // The blobs after the update: name → new data or the kept file.
        let mut blobs: Vec<(&str, Source<'_>)> = current
            .iter()
            .flat_map(|v| {
                let kept = v.blobs.iter().enumerate();
                kept.map(|(i, (n, _))| (n.as_str(), Source::Kept(v.blob(i))))
            })
            .collect();
        for (name, data) in &self.changes {
            blobs.retain(|(n, _)| n != name);
            if let Some(data) = data {
                blobs.push((name, Source::Data(data)));
            }
        }
        blobs.sort_by(|a, b| a.0.cmp(b.0));
        let written: usize = blobs
            .iter()
            .map(|(_, s)| match s {
                Source::Data(d) => d.len(),
                Source::Kept(_) => 0,
            })
            .sum();
        if written > MAX_UPDATE {
            tracing::warn!(
                container = %self.name,
                written,
                max = MAX_UPDATE,
                "game save: update exceeds MAX_UPDATE"
            );
            return UPDATE_TOO_BIG;
        }
        let replaced: u64 = current.as_ref().map_or(0, |v| {
            let changed = v
                .blobs
                .iter()
                .filter(|(n, _)| self.changes.iter().any(|(c, _)| c == n));
            changed.map(|(_, size)| *size).sum()
        });
        let root = self.dir.parent().unwrap_or(&self.dir);
        let used = used_bytes(root);
        let free = storage::disk_free(root);
        if let Some(hr) = no_room(written as u64, replaced, used, free) {
            tracing::warn!(
                container = %self.name,
                written,
                replaced,
                used,
                free,
                hr = format_args!("{:#010x}", hr_hex(hr)),
                "game save: insufficient quota or local disk space"
            );
            return hr;
        }
        let display = self.display.as_deref();
        let display = display.or(current.as_ref().map(|v| v.display.as_str()));
        let Some(number) = current.as_ref().map_or(Some(1), |v| v.highest.checked_add(1)) else {
            tracing::warn!(container = %self.name, "game save: version number overflow");
            return NO_ACCESS;
        };
        if let Err(e) = commit(&self.dir, number, &self.name, display.unwrap_or(""), &blobs) {
            return io_error(&self.dir, &e);
        }
        // A game save committed: the weather fix counts them (`crate::weather`).
        crate::weather::saved(&self.name);
        // The old version is garbage now; a crash here leaves it for later.
        if let Some(old) = &current {
            let _ = std::fs::remove_dir_all(&old.dir);
        }
        S_OK
    }
}

#[cfg(test)]
#[test]
fn a_bad_newer_version_does_not_displace_the_last_complete_save() {
    let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("larp-recover-{}-{unique}", std::process::id()));
    let dir = container_dir(&root, "test");
    commit(&dir, 1, "test", "", &[("checkpoint", Source::Data(b"last good"))]).unwrap();
    std::fs::create_dir(dir.join("v2")).unwrap();
    std::fs::write(dir.join("v2/manifest"), b"torn").unwrap();
    std::fs::create_dir(dir.join("v3")).unwrap();
    std::fs::write(dir.join("v3/manifest"), manifest("test", "", &["missing"])).unwrap();
    commit(&dir, 4, "another slot", "", &[("checkpoint", Source::Data(b"wrong slot"))]).unwrap();
    std::fs::create_dir(dir.join("v09")).unwrap();
    let c = Container { dir: dir.clone(), name: "test".into() };
    assert_eq!(read(&c, None).unwrap()[0].1, b"last good");
    let update = Update {
        dir: dir.clone(),
        name: "test".into(),
        display: None,
        changes: vec![("checkpoint".into(), Some(Arc::from(b"next".as_slice())))],
    };
    assert_eq!(update.submit(), S_OK);
    assert!(dir.join("v5/manifest").is_file());
    assert_eq!(read(&c, None).unwrap()[0].1, b"next");
    assert!(dir.join("v09").is_dir());
    std::fs::remove_dir_all(root).unwrap();
}

/// A blob of the old layout that cannot be read now (another program
/// holds it open) stops the move: the old folder stays as it is, and the
/// move is made whole at a later open. Before, the blob was left out of the
/// new version, and the next open deleted the old folder with it.
#[cfg(all(test, windows))]
#[test]
fn a_blob_that_cannot_be_read_is_not_lost_when_the_old_layout_is_moved() {
    use std::os::windows::fs::OpenOptionsExt as _;
    let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("larp-migrate-{}-{unique}", std::process::id()));
    let old = root.join(file_name("slot"));
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(old.join(file_name("a")), b"first").unwrap();
    std::fs::write(old.join(file_name("b")), b"second").unwrap();
    std::fs::write(old.join(".display"), b"Slot").unwrap();
    {
        // Open with no sharing, as a scanner or a backup tool may hold it.
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(old.join(file_name("b")));
        let _held = held.unwrap();
        let _ = migrate(&root, "slot", &old);
    }
    let found = containers(&root);
    let c = Container { dir: container_dir(&root, "slot"), name: "slot".into() };
    let blobs = read(&c, None);
    let _ = std::fs::remove_dir_all(&root);
    let blobs = blobs.expect("the container is there");
    let names: Vec<&str> = blobs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["a", "b"]);
    assert_eq!(blobs[1].1, b"second");
    assert_eq!(found.len(), 1, "{found:?}");
}

/// If a crash happens after `migrate` commits `v1` to the new folder and before
/// it removes the old one, `containers` sees both folders on the next scan and
/// must still report the container once (not double-count it in `used_bytes` or
/// emit duplicate entries during enumeration).
#[cfg(test)]
#[test]
fn crash_after_migration_commit_does_not_duplicate_container() {
    let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("larp-mig-dedup-{}-{unique}", std::process::id()));
    let old = root.join(file_name("slot"));
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(old.join(file_name("a")), b"data").unwrap();
    let dir = container_dir(&root, "slot");
    commit(&dir, 1, "slot", "", &[("a", Source::Data(b"data"))]).unwrap();

    let found = containers(&root);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0], ("slot".to_owned(), dir.clone()));
    assert!(!old.exists(), "old folder should be removed during recovery");

    // Re-create the crash-after-commit state to verify `used_bytes` does not double-count.
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(old.join(file_name("a")), b"data").unwrap();
    let used = used_bytes(&root);
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(used, 4);
}

/// Deletes a container: renamed away (one step), then removed.
fn delete(root: &Path, name: &str) -> HRESULT {
    let _saves = saves_lock();
    let dir = container_dir(root, name);
    let exists = match current_named(&dir, name) {
        Ok(Some(_)) => true,
        Ok(None) => {
            // Also check for an unmigrated old-layout container folder.
            let old = root.join(file_name(name));
            if old.is_dir() {
                if let Err(e) = retry_io("delete_old_container", &old, true, || {
                    std::fs::remove_dir_all(&old)
                }) {
                    return io_error(&old, &e);
                }
            }
            return S_OK;
        }
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            // Corrupt container with no complete version: allow the title to delete it.
            dir.exists()
        }
        Err(e) => return io_error(&dir, &e),
    };
    if !exists {
        return S_OK;
    }
    // Use a unique `.gone` name so a leftover locked `.gone` directory never
    // blocks deleting the container.
    let seq = UNIQUE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut gone_name = dir.file_name().unwrap_or_default().to_os_string();
    gone_name.push(format!(".{}-{seq}.gone", std::process::id()));
    let gone = dir.with_file_name(gone_name);
    if let Err(e) = retry_io("rename_delete", &dir, false, || std::fs::rename(&dir, &gone)) {
        return io_error(&dir, &e);
    }
    let _ = retry_io("remove_gone", &gone, true, || std::fs::remove_dir_all(&gone));
    S_OK
}

/// Reads the named blobs (all of them for `None`) of a container.
fn read(c: &Container, names: Option<Vec<String>>) -> Result<Vec<(String, Vec<u8>)>, HRESULT> {
    let _saves = saves_lock();
    let version = current_or_migrate(&c.dir, &c.name)
        .map_err(|e| io_error(&c.dir, &e))?
        .ok_or(BLOB_NOT_FOUND)?;
    let names = names.unwrap_or_else(|| version.blobs.iter().map(|(n, _)| n.clone()).collect());
    names
        .into_iter()
        .map(|name| {
            let i = version
                .blobs
                .iter()
                .position(|(b, _)| *b == name)
                .ok_or(BLOB_NOT_FOUND)?;
            let blob_path = version.blob(i);
            let data = retry_io("read_blob", &blob_path, false, || std::fs::read(&blob_path))
                .map_err(|e| io_error(&c.dir, &e))?;
            Ok((name, data))
        })
        .collect()
}

/// One blob as the public API lays it out: name, size, data.
const BLOB: usize = 24;

/// Blobs laid out as the title reads them: the blob array, then each name
/// (NUL-terminated) and its data, with pointers `base` plus offset.
fn layout(blobs: &[(String, Vec<u8>)], base: usize) -> Vec<u8> {
    let mut out = vec![0u8; blobs.len() * BLOB];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let name_at = base + out.len();
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base + out.len();
        out.extend_from_slice(data);
        let entry = &mut out[i * BLOB..(i + 1) * BLOB];
        entry[..8].copy_from_slice(&name_at.to_le_bytes());
        entry[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        entry[16..].copy_from_slice(&data_at.to_le_bytes());
    }
    out
}

/// The names a title passes (`count` strings, or all blobs if null).
fn names(names: *const *const c_char, count: u32) -> Option<Vec<String>> {
    if names.is_null() {
        return None;
    }
    // SAFETY: the title passes `count` strings.
    let names = unsafe { std::slice::from_raw_parts(names, count as usize) };
    Some(names.iter().map(|&n| text(n).unwrap_or_default()).collect())
}

type This = *const Object;
type ContainerCallback = extern "system" fn(*const ContainerInfo, *mut c_void) -> bool;
type BlobCallback = extern "system" fn(*const BlobInfo, *mut c_void) -> bool;

#[repr(C)]
pub struct ContainerInfo {
    pub name: *const c_char,
    pub display_name: *const c_char,
    pub blob_count: u32,
    pub total_size: u64,
    pub last_modified: i64,
    pub needs_sync: bool,
}

#[repr(C)]
pub struct BlobInfo {
    pub name: *const c_char,
    pub size: u32,
}

/// Calls `callback` with the information of each container that passes
/// `keep` until it returns false; never under our lock (it may call us).
/// Returns the names of containers delivered to the callback.
fn report(
    root: &Path,
    keep: impl Fn(&str) -> bool,
    context: *mut c_void,
    callback: ContainerCallback,
) -> Vec<(String, u32, u64)> {
    let infos: Vec<(String, CString, CString, u32, u64, i64)> = {
        let _saves = saves_lock();
        container_versions(root)
            .into_iter()
            .filter(|v| keep(&v.name))
            .map(|v| {
                let size = v.total_bytes();
                let count = v.blobs.len() as u32;
                let cname = cstring(&v.name);
                let cdisplay = cstring(&v.display);
                (v.name, cname, cdisplay, count, size, v.modified)
            })
            .collect()
    };
    let mut reported = Vec::with_capacity(infos.len());
    for (raw_name, name, display, blob_count, total_size, last_modified) in &infos {
        reported.push((raw_name.clone(), *blob_count, *total_size));
        let info = ContainerInfo {
            name: name.as_ptr(),
            display_name: display.as_ptr(),
            blob_count: *blob_count,
            total_size: *total_size,
            last_modified: *last_modified,
            needs_sync: false,
        };
        if !callback(&info, context) {
            break;
        }
    }
    reported
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

fn open_provider(config: Option<&str>) -> Result<Provider, HRESULT> {
    let saves = runtime::title().saves();
    if saves.parent().is_none_or(|p| p.as_os_str().is_empty()) {
        tracing::warn!(
            config = config.unwrap_or(""),
            saves = %saves.display(),
            "game save: title saves path is unset"
        );
        return Err(NO_ACCESS);
    }
    Provider::open(&saves, config)
}

fn log_submit(container: &str, blobs: usize, bytes: usize, hr: HRESULT) {
    // Keep the exact message and field names ("game save: update submitted")
    // so existing log checks continue to match.
    if hr < 0 {
        tracing::warn!(
            container,
            blobs,
            bytes,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: update submitted"
        );
    } else {
        tracing::info!(
            container,
            blobs,
            bytes,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: update submitted"
        );
    }
}

fn blob_names_summary(blobs: &[(String, Vec<u8>)]) -> String {
    blobs
        .iter()
        .map(|(n, d)| format!("{n}({}B)", d.len()))
        .collect::<Vec<_>>()
        .join(",")
}

fn enumerate_blobs_inner(
    container: *const Container,
    prefix: Option<&str>,
    context: *mut c_void,
    callback: Option<BlobCallback>,
    op: &str,
) -> HRESULT {
    let prefix_str = prefix.unwrap_or("");
    let (Some(c), Some(callback)) = (get(container), callback) else {
        tracing::warn!(
            op,
            prefix = prefix_str,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: enumerate blobs invalid arg"
        );
        return E_INVALIDARG;
    };
    tracing::info!(
        op,
        container = %c.name,
        prefix = prefix_str,
        "game save: enumerate blobs enter"
    );
    let blobs = {
        let _saves = saves_lock();
        match current_or_migrate(&c.dir, &c.name) {
            Ok(Some(v)) => v.blobs,
            Ok(None) => Vec::new(),
            Err(e) => {
                let hr = io_error(&c.dir, &e);
                tracing::warn!(
                    op,
                    container = %c.name,
                    prefix = prefix_str,
                    hr = format_args!("{:#010x}", hr_hex(hr)),
                    "game save: enumerate blobs exit"
                );
                return hr;
            }
        }
    };
    let matching: Vec<(String, u64)> = blobs
        .into_iter()
        .filter(|(n, _)| n.starts_with(prefix_str))
        .collect();
    let total_bytes: u64 = matching.iter().map(|(_, s)| *s).sum();
    let names_list: String = matching
        .iter()
        .map(|(n, s)| format!("{n}({s}B)"))
        .collect::<Vec<_>>()
        .join(",");
    for (name, size) in &matching {
        let cname = cstring(name);
        let info = BlobInfo {
            name: cname.as_ptr(),
            size: *size as u32,
        };
        if !callback(&info, context) {
            break;
        }
    }
    tracing::info!(
        op,
        container = %c.name,
        prefix = prefix_str,
        blobs = matching.len(),
        blob_names = %names_list,
        bytes = total_bytes,
        hr = format_args!("{:#010x}", hr_hex(S_OK)),
        "game save: enumerate blobs exit"
    );
    S_OK
}

static INIT: u8 = 0;
static QUOTA_CALL: u8 = 0;
static DELETE: u8 = 0;
static READ: u8 = 0;
static SUBMIT: u8 = 0;

extern "system" fn initialize_blocking(
    _: This,
    _user: *const c_void,
    config: *const c_char,
    sync_on_demand: bool,
    out: *mut *mut Provider,
) -> HRESULT {
    let config = text(config);
    tracing::info!(
        config = config.as_deref().unwrap_or(""),
        sync_on_demand,
        "game save: initialize enter"
    );
    if out.is_null() {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: initialize exit"
        );
        return E_INVALIDARG;
    }
    match open_provider(config.as_deref()) {
        Ok(p) => {
            let root = p.root.clone();
            let hr = put(out, give(p));
            tracing::info!(
                root = %root.display(),
                hr = format_args!("{:#010x}", hr_hex(hr)),
                "game save: initialize exit"
            );
            hr
        }
        Err(hr) => {
            tracing::warn!(
                config = config.as_deref().unwrap_or(""),
                hr = format_args!("{:#010x}", hr_hex(hr)),
                "game save: initialize exit"
            );
            hr
        }
    }
}

extern "system" fn initialize_async(
    _: This,
    _user: *const c_void,
    config: *const c_char,
    sync_on_demand: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    let config = text(config);
    tracing::info!(
        config = config.as_deref().unwrap_or(""),
        sync_on_demand,
        block = block as usize,
        "game save: initialize_async enter"
    );
    let begin_hr = schedule_save_async(block, (&raw const INIT).cast(), move || {
        match open_provider(config.as_deref()) {
            Ok(p) => {
                tracing::info!(
                    root = %p.root.display(),
                    hr = format_args!("{:#010x}", hr_hex(S_OK)),
                    "game save: initialize_async done"
                );
                Ok(xasync::bytes(give(p)))
            }
            Err(hr) => {
                tracing::warn!(
                    config = config.as_deref().unwrap_or(""),
                    hr = format_args!("{:#010x}", hr_hex(hr)),
                    "game save: initialize_async done"
                );
                Err(hr)
            }
        }
    });
    if begin_hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(begin_hr)),
            "game save: initialize_async begin failed"
        );
    }
    begin_hr
}
extern "system" fn initialize_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut *mut Provider,
) -> HRESULT {
    let hr = xasync::result(block, (&raw const INIT).cast(), out);
    if hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: initialize_result exit"
        );
    } else {
        tracing::info!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: initialize_result exit"
        );
    }
    hr
}
extern "system" fn close_provider(_: This, provider: *mut Provider) {
    if let Some(p) = get(provider) {
        tracing::info!(root = %p.root.display(), "game save: close_provider");
    } else {
        tracing::info!("game save: close_provider (null)");
    }
    take(provider);
}

extern "system" fn quota_blocking(
    _: This,
    provider: *const Provider,
    out: *mut i64,
) -> HRESULT {
    tracing::info!("game save: quota enter");
    let Some(p) = get(provider) else {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: quota exit"
        );
        return E_INVALIDARG;
    };
    if out.is_null() {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: quota exit"
        );
        return E_INVALIDARG;
    }
    let rem = remaining_locked(&p.root) as i64;
    let hr = put(out, rem);
    tracing::info!(
        remaining = rem,
        hr = format_args!("{:#010x}", hr_hex(hr)),
        "game save: quota exit"
    );
    hr
}

extern "system" fn quota_async(
    _: This,
    provider: *const Provider,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::info!(block = block as usize, "game save: quota_async enter");
    let root = get(provider).map(|p| p.root.clone());
    let begin_hr = schedule_save_async(block, (&raw const QUOTA_CALL).cast(), move || match root {
        Some(root) => {
            let rem = remaining_locked(&root) as i64;
            tracing::info!(
                remaining = rem,
                hr = format_args!("{:#010x}", hr_hex(S_OK)),
                "game save: quota_async done"
            );
            Ok(xasync::bytes(rem))
        }
        None => {
            tracing::warn!(
                hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
                "game save: quota_async done (null provider)"
            );
            Err(E_INVALIDARG)
        }
    });
    if begin_hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(begin_hr)),
            "game save: quota_async begin failed"
        );
    }
    begin_hr
}
extern "system" fn quota_result(_: This, block: *mut AsyncBlock, out: *mut i64) -> HRESULT {
    let hr = xasync::result(block, (&raw const QUOTA_CALL).cast(), out);
    if hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: quota_result exit"
        );
    } else {
        // SAFETY: `xasync::result` succeeded, so `out` was non-null and written.
        let rem = unsafe { out.read() };
        tracing::info!(
            block = block as usize,
            remaining = rem,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: quota_result exit"
        );
    }
    hr
}

extern "system" fn delete_blocking(
    _: This,
    provider: *const Provider,
    name: *const c_char,
) -> HRESULT {
    let name = text(name);
    tracing::info!(
        container = name.as_deref().unwrap_or("<null>"),
        "game save: delete enter"
    );
    let hr = match (get(provider), name.as_deref()) {
        (Some(p), Some(name)) if valid_container(name) => delete(&p.root, name),
        (Some(_), Some(_)) => INVALID_CONTAINER_NAME,
        _ => E_INVALIDARG,
    };
    if hr < 0 {
        tracing::warn!(
            container = name.as_deref().unwrap_or("<null>"),
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: delete exit"
        );
    } else {
        tracing::info!(
            container = name.as_deref().unwrap_or("<null>"),
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: delete exit"
        );
    }
    hr
}

extern "system" fn delete_async(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    let root = get(provider).map(|p| p.root.clone());
    let name = text(name);
    tracing::info!(
        container = name.as_deref().unwrap_or("<null>"),
        block = block as usize,
        "game save: delete_async enter"
    );
    let begin_hr = schedule_save_async(block, (&raw const DELETE).cast(), move || {
        let hr = match (root, name.as_deref()) {
            (Some(root), Some(name)) if valid_container(name) => delete(&root, name),
            (Some(_), Some(_)) => INVALID_CONTAINER_NAME,
            _ => E_INVALIDARG,
        };
        if hr < 0 {
            tracing::warn!(
                container = name.as_deref().unwrap_or("<null>"),
                hr = format_args!("{:#010x}", hr_hex(hr)),
                "game save: delete_async done"
            );
            Err(hr)
        } else {
            tracing::info!(
                container = name.as_deref().unwrap_or("<null>"),
                hr = format_args!("{:#010x}", hr_hex(hr)),
                "game save: delete_async done"
            );
            Ok(Vec::new())
        }
    });
    if begin_hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(begin_hr)),
            "game save: delete_async begin failed"
        );
    }
    begin_hr
}
extern "system" fn delete_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    let hr = xasync::XAsyncGetResult(block, (&raw const DELETE).cast(), 0, none, none.cast());
    if hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: delete_result exit"
        );
    } else {
        tracing::info!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: delete_result exit"
        );
    }
    hr
}

/// Reports the container if it exists; a missing one is no error, the
/// callback just does not run.
extern "system" fn container_info(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    let name_opt = text(name);
    tracing::info!(
        container = name_opt.as_deref().unwrap_or("<null>"),
        "game save: container_info enter"
    );
    let (Some(p), Some(name), Some(callback)) = (get(provider), name_opt, callback) else {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: container_info exit"
        );
        return E_INVALIDARG;
    };
    if !valid_container(&name) {
        tracing::warn!(
            container = %name,
            hr = format_args!("{:#010x}", hr_hex(INVALID_CONTAINER_NAME)),
            "game save: container_info exit"
        );
        return INVALID_CONTAINER_NAME;
    }
    let dir = container_dir(&p.root, &name);
    let found = {
        let _saves = saves_lock();
        match current_or_migrate(&dir, &name) {
            Ok(v) => v,
            Err(e) => {
                let hr = io_error(&dir, &e);
                tracing::warn!(
                    container = %name,
                    hr = format_args!("{:#010x}", hr_hex(hr)),
                    "game save: container_info exit"
                );
                return hr;
            }
        }
    };
    if let Some(v) = found {
        let total_size = v.total_bytes();
        let blob_count = v.blobs.len() as u32;
        let cname = cstring(&v.name);
        let cdisplay = cstring(&v.display);
        let info = ContainerInfo {
            name: cname.as_ptr(),
            display_name: cdisplay.as_ptr(),
            blob_count,
            total_size,
            last_modified: v.modified,
            needs_sync: false,
        };
        let _ = callback(&info, context);
        tracing::info!(
            container = %name,
            found = true,
            blobs = blob_count,
            bytes = total_size,
            hr = format_args!("{:#010x}", hr_hex(S_OK)),
            "game save: container_info exit"
        );
    } else {
        tracing::info!(
            container = %name,
            found = false,
            blobs = 0u32,
            bytes = 0u64,
            hr = format_args!("{:#010x}", hr_hex(S_OK)),
            "game save: container_info exit"
        );
    }
    S_OK
}

extern "system" fn enumerate_containers(
    _: This,
    provider: *const Provider,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    tracing::info!("game save: enumerate_containers enter");
    let (Some(p), Some(callback)) = (get(provider), callback) else {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: enumerate_containers exit"
        );
        return E_INVALIDARG;
    };
    let reported = report(&p.root, |_| true, context, callback);
    let summary: String = reported
        .iter()
        .map(|(n, b, s)| format!("{n}({b} blobs,{s}B)"))
        .collect::<Vec<_>>()
        .join(",");
    tracing::info!(
        count = reported.len(),
        containers = %summary,
        hr = format_args!("{:#010x}", hr_hex(S_OK)),
        "game save: enumerate_containers exit"
    );
    S_OK
}

extern "system" fn enumerate_containers_by_name(
    _: This,
    provider: *const Provider,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    let prefix = text(prefix).unwrap_or_default();
    tracing::info!(%prefix, "game save: enumerate_containers_by_name enter");
    let (Some(p), Some(callback)) = (get(provider), callback) else {
        tracing::warn!(
            %prefix,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: enumerate_containers_by_name exit"
        );
        return E_INVALIDARG;
    };
    let reported = report(&p.root, |n| n.starts_with(&prefix), context, callback);
    let summary: String = reported
        .iter()
        .map(|(n, b, s)| format!("{n}({b} blobs,{s}B)"))
        .collect::<Vec<_>>()
        .join(",");
    tracing::info!(
        %prefix,
        count = reported.len(),
        containers = %summary,
        hr = format_args!("{:#010x}", hr_hex(S_OK)),
        "game save: enumerate_containers_by_name exit"
    );
    S_OK
}

/// The container exists once an update to it is submitted.
extern "system" fn create_container(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    out: *mut *mut Container,
) -> HRESULT {
    let name_opt = text(name);
    tracing::info!(
        container = name_opt.as_deref().unwrap_or("<null>"),
        "game save: create_container enter"
    );
    let (Some(p), Some(name)) = (get(provider), name_opt) else {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: create_container exit"
        );
        return E_INVALIDARG;
    };
    if out.is_null() {
        tracing::warn!(
            container = %name,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: create_container exit"
        );
        return E_INVALIDARG;
    }
    if !valid_container(&name) {
        tracing::warn!(
            container = %name,
            hr = format_args!("{:#010x}", hr_hex(INVALID_CONTAINER_NAME)),
            "game save: create_container exit"
        );
        return INVALID_CONTAINER_NAME;
    }
    let hr = put(out, give(p.container(&name)));
    tracing::info!(
        container = %name,
        hr = format_args!("{:#010x}", hr_hex(hr)),
        "game save: create_container exit"
    );
    hr
}
extern "system" fn close_container(_: This, container: *mut Container) {
    if let Some(c) = get(container) {
        tracing::info!(container = %c.name, "game save: close_container");
    } else {
        tracing::info!("game save: close_container (null)");
    }
    take(container);
}

extern "system" fn enumerate_all_blobs(
    _: This,
    container: *const Container,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    enumerate_blobs_inner(container, None, context, callback, "enumerate_all_blobs")
}

extern "system" fn enumerate_blobs(
    _: This,
    container: *const Container,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    let prefix = text(prefix);
    enumerate_blobs_inner(
        container,
        prefix.as_deref(),
        context,
        callback,
        "enumerate_blobs",
    )
}

extern "system" fn read_blobs(
    _: This,
    container: *const Container,
    blob_names: *const *const c_char,
    count: *mut u32,
    size: usize,
    out: *mut u8,
) -> HRESULT {
    let Some(c) = get(container) else {
        tracing::warn!(
            size,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: read_blobs exit (null container)"
        );
        return E_INVALIDARG;
    };
    if count.is_null() {
        tracing::warn!(
            container = %c.name,
            size,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: read_blobs exit (null count)"
        );
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its input count.
    let wanted = unsafe { *count };
    let requested = names(blob_names, wanted);
    tracing::info!(
        container = %c.name,
        requested = ?requested,
        size,
        "game save: read_blobs enter"
    );
    let blobs = match read(c, requested) {
        Ok(blobs) => blobs,
        Err(hr) => {
            tracing::warn!(
                container = %c.name,
                size,
                hr = format_args!("{:#010x}", hr_hex(hr)),
                "game save: read_blobs exit"
            );
            return hr;
        }
    };
    let bytes = layout(&blobs, out as usize);
    if out.is_null() || size < bytes.len() {
        tracing::warn!(
            container = %c.name,
            blobs = blobs.len(),
            blob_names = %blob_names_summary(&blobs),
            size,
            needed = bytes.len(),
            hr = format_args!("{:#010x}", hr_hex(BUFFER_TOO_SMALL)),
            "game save: read_blobs exit"
        );
        return BUFFER_TOO_SMALL;
    }
    // SAFETY: the buffer holds `size` bytes, checked above.
    unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    let hr = put(count, blobs.len() as u32);
    tracing::info!(
        container = %c.name,
        blobs = blobs.len(),
        blob_names = %blob_names_summary(&blobs),
        bytes = bytes.len(),
        hr = format_args!("{:#010x}", hr_hex(hr)),
        "game save: read_blobs exit"
    );
    hr
}

/// Reads asynchronously on `SAVE_WORKER`; the result holds the layout with
/// pointers relative to the title's buffer, fixed up when the title takes it.
extern "system" fn read_async(
    _: This,
    container: *const Container,
    blob_names: *const *const c_char,
    count: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    let container = get(container).cloned();
    // Snapshot the title's blob-name strings before returning so the title may
    // free its pointer array immediately after `read_async` returns.
    let requested = names(blob_names, count);
    let cname = container
        .as_ref()
        .map_or("<null>", |c| c.name.as_str())
        .to_owned();
    tracing::info!(
        container = %cname,
        requested = ?requested,
        block = block as usize,
        "game save: read_async enter"
    );
    let begin_hr = schedule_save_async(block, (&raw const READ).cast(), move || match container {
        Some(c) => match read(&c, requested) {
            Ok(blobs) => {
                let bytes = layout(&blobs, 0);
                tracing::info!(
                    container = %c.name,
                    blobs = blobs.len(),
                    blob_names = %blob_names_summary(&blobs),
                    bytes = bytes.len(),
                    hr = format_args!("{:#010x}", hr_hex(S_OK)),
                    "game save: read_async done"
                );
                Ok(bytes)
            }
            Err(hr) => {
                tracing::warn!(
                    container = %c.name,
                    hr = format_args!("{:#010x}", hr_hex(hr)),
                    "game save: read_async done"
                );
                Err(hr)
            }
        },
        None => {
            tracing::warn!(
                hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
                "game save: read_async done (null container)"
            );
            Err(E_INVALIDARG)
        }
    });
    if begin_hr < 0 {
        tracing::warn!(
            container = %cname,
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(begin_hr)),
            "game save: read_async begin failed"
        );
    }
    begin_hr
}
extern "system" fn read_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    out: *mut u8,
    count: *mut u32,
) -> HRESULT {
    if count.is_null() {
        tracing::warn!(
            block = block as usize,
            size,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: read_result exit (null count)"
        );
        return E_INVALIDARG;
    }
    let mut used = 0;
    let hr = xasync::XAsyncGetResult(block, (&raw const READ).cast(), size, out.cast(), &mut used);
    // The documented error for a small buffer; the result stays for a
    // retry with a larger one.
    if hr == xasync::E_NOT_SUFFICIENT_BUFFER {
        let mut needed = 0usize;
        let _ = xasync::XAsyncGetResultSize(block, &mut needed);
        tracing::warn!(
            block = block as usize,
            size,
            needed,
            hr = format_args!("{:#010x}", hr_hex(BUFFER_TOO_SMALL)),
            "game save: read_result exit"
        );
        return BUFFER_TOO_SMALL;
    }
    if hr < 0 {
        tracing::warn!(
            block = block as usize,
            size,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: read_result exit"
        );
        return hr;
    }
    // The first name follows the blob array, so its offset gives the count.
    let blobs = if used == 0 {
        0
    } else {
        // SAFETY: the result holds at least one blob entry.
        unsafe { out.cast::<usize>().read_unaligned() / BLOB }
    };
    for i in 0..blobs {
        for field in [0, 16] {
            // SAFETY: within the blob array just written.
            unsafe {
                let p = out.add(i * BLOB + field).cast::<usize>();
                p.write_unaligned(p.read_unaligned() + out as usize);
            }
        }
    }
    let hr = put(count, blobs as u32);
    tracing::info!(
        block = block as usize,
        size,
        used,
        blobs,
        hr = format_args!("{:#010x}", hr_hex(hr)),
        "game save: read_result exit"
    );
    hr
}

extern "system" fn create_update(
    _: This,
    container: *const Container,
    display: *const c_char,
    out: *mut *mut Update,
) -> HRESULT {
    let display_name = text(display);
    let Some(c) = get(container) else {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: create_update exit (null container)"
        );
        return E_INVALIDARG;
    };
    tracing::info!(
        container = %c.name,
        display = display_name.as_deref().unwrap_or(""),
        "game save: create_update enter"
    );
    if out.is_null() {
        tracing::warn!(
            container = %c.name,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: create_update exit (null out)"
        );
        return E_INVALIDARG;
    }
    let hr = put(
        out,
        give(Update {
            name: c.name.clone(),
            dir: c.dir.clone(),
            display: display_name,
            changes: Vec::new(),
        }),
    );
    tracing::info!(
        container = %c.name,
        hr = format_args!("{:#010x}", hr_hex(hr)),
        "game save: create_update exit"
    );
    hr
}
extern "system" fn close_update(_: This, update: *mut Update) {
    if let Some(u) = get(update) {
        tracing::info!(
            container = %u.name,
            blobs = u.changes.len(),
            "game save: close_update"
        );
    } else {
        tracing::info!("game save: close_update (null)");
    }
    take(update);
}

extern "system" fn write_blob(
    _: This,
    update: *mut Update,
    name: *const c_char,
    data: *const u8,
    size: usize,
) -> HRESULT {
    // SAFETY: a handle we gave out; the title does not use it concurrently.
    let (Some(update), Some(name)) = (unsafe { update.as_mut() }, text(name)) else {
        tracing::warn!(
            size,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: write_blob exit (invalid arg)"
        );
        return E_INVALIDARG;
    };
    if name.is_empty() || (data.is_null() && size > 0) {
        tracing::warn!(
            container = %update.name,
            blob = %name,
            bytes = size,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: write_blob exit"
        );
        return E_INVALIDARG;
    }
    if size > MAX_UPDATE {
        tracing::warn!(
            container = %update.name,
            blob = %name,
            bytes = size,
            hr = format_args!("{:#010x}", hr_hex(UPDATE_TOO_BIG)),
            "game save: write_blob exit"
        );
        return UPDATE_TOO_BIG;
    }
    let data: Arc<[u8]> = if size == 0 {
        Arc::from([])
    } else {
        // SAFETY: the title passes `size` bytes.
        Arc::from(unsafe { std::slice::from_raw_parts(data, size) })
    };
    tracing::info!(
        container = %update.name,
        blob = %name,
        bytes = size,
        hr = format_args!("{:#010x}", hr_hex(S_OK)),
        "game save: write_blob"
    );
    update.changes.push((name, Some(data)));
    S_OK
}

extern "system" fn delete_blob(_: This, update: *mut Update, name: *const c_char) -> HRESULT {
    // SAFETY: as in `write_blob`.
    match (unsafe { update.as_mut() }, text(name)) {
        (Some(update), Some(name)) if !name.is_empty() => {
            tracing::info!(
                container = %update.name,
                blob = %name,
                hr = format_args!("{:#010x}", hr_hex(S_OK)),
                "game save: delete_blob"
            );
            update.changes.push((name, None));
            S_OK
        }
        _ => {
            tracing::warn!(
                hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
                "game save: delete_blob exit (invalid arg)"
            );
            E_INVALIDARG
        }
    }
}

extern "system" fn submit_blocking(_: This, update: *const Update) -> HRESULT {
    let Some(u) = get(update) else {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: update submitted with no update"
        );
        return E_INVALIDARG;
    };
    let blobs = u.changes.len();
    let bytes = u.payload_bytes();
    tracing::info!(
        container = %u.name,
        blobs,
        bytes,
        "game save: submit enter"
    );
    let hr = u.submit();
    log_submit(&u.name, blobs, bytes, hr);
    hr
}

extern "system" fn submit_async(_: This, update: *const Update, block: *mut AsyncBlock) -> HRESULT {
    let snapshot = get(update).cloned();
    match &snapshot {
        Some(u) => tracing::info!(
            container = %u.name,
            blobs = u.changes.len(),
            bytes = u.payload_bytes(),
            block = block as usize,
            "game save: submit_async enter"
        ),
        None => tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(E_INVALIDARG)),
            "game save: update submitted with no update"
        ),
    }
    let begin_hr = schedule_save_async(block, (&raw const SUBMIT).cast(), move || match snapshot {
        Some(u) => {
            let blobs = u.changes.len();
            let bytes = u.payload_bytes();
            let hr = u.submit();
            log_submit(&u.name, blobs, bytes, hr);
            if hr < 0 { Err(hr) } else { Ok(Vec::new()) }
        }
        None => Err(E_INVALIDARG),
    });
    if begin_hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(begin_hr)),
            "game save: submit_async begin failed"
        );
    }
    begin_hr
}
extern "system" fn submit_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    let hr = xasync::XAsyncGetResult(block, (&raw const SUBMIT).cast(), 0, none, none.cast());
    if hr < 0 {
        tracing::warn!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: submit_result exit"
        );
    } else {
        tracing::info!(
            block = block as usize,
            hr = format_args!("{:#010x}", hr_hex(hr)),
            "game save: submit_result exit"
        );
    }
    hr
}

static VTABLE: Methods<30> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    initialize_blocking as *const (),          // 0x18 initialize (blocking)
    initialize_async as *const (),             // 0x20
    initialize_result as *const (),            // 0x28
    close_provider as *const (),               // 0x30
    quota_blocking as *const (),               // 0x38 remaining quota (blocking)
    quota_async as *const (),                  // 0x40
    quota_result as *const (),                 // 0x48
    delete_blocking as *const (),              // 0x50 delete (blocking)
    delete_async as *const (),                 // 0x58
    delete_result as *const (),                // 0x60
    container_info as *const (),               // 0x68
    enumerate_containers as *const (),         // 0x70
    enumerate_containers_by_name as *const (), // 0x78 by name prefix
    create_container as *const (),             // 0x80
    close_container as *const (),              // 0x88
    enumerate_all_blobs as *const (),          // 0x90 all blob info
    enumerate_blobs as *const (),              // 0x98 by name prefix
    read_blobs as *const (),                   // 0xa0
    read_async as *const (),                   // 0xa8
    read_result as *const (),                  // 0xb0
    create_update as *const (),                // 0xb8
    close_update as *const (),                 // 0xc0
    write_blob as *const (),                   // 0xc8
    delete_blob as *const (),                  // 0xd0
    submit_blocking as *const (),              // 0xd8 submit (blocking)
    submit_async as *const (),                 // 0xe0
    submit_result as *const (),                // 0xe8
]);

#[cfg(test)]
mod extra_tests {
    use super::*;
    use std::ffi::CStr;

    fn unique_dir(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = UNIQUE_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("larp-{tag}-{}-{unique}-{seq}", std::process::id()))
    }

    #[test]
    fn blocking_vtable_slots_and_prefix_enumeration_work() {
        let root = unique_dir("blocking");
        let provider = give(Provider { root: root.clone() });
        std::fs::create_dir_all(&root).unwrap();

        let obj: This = &OBJECT;
        let sarc = CString::new("SARC0015").unwrap();
        let other = CString::new("Player").unwrap();
        let display = CString::new("Slot 15").unwrap();
        let blob_a = CString::new("header").unwrap();
        let blob_b = CString::new("body").unwrap();

        // Create two containers and submit updates via blocking slot (0xd8).
        let mut c_sarc: *mut Container = std::ptr::null_mut();
        assert_eq!(create_container(obj, provider, sarc.as_ptr(), &mut c_sarc), S_OK);
        let mut u: *mut Update = std::ptr::null_mut();
        assert_eq!(create_update(obj, c_sarc, display.as_ptr(), &mut u), S_OK);
        assert_eq!(write_blob(obj, u, blob_a.as_ptr(), b"HDR".as_ptr(), 3), S_OK);
        assert_eq!(write_blob(obj, u, blob_b.as_ptr(), b"PAYLOAD".as_ptr(), 7), S_OK);
        assert_eq!(submit_blocking(obj, u), S_OK);
        close_update(obj, u);

        let mut c_other: *mut Container = std::ptr::null_mut();
        assert_eq!(create_container(obj, provider, other.as_ptr(), &mut c_other), S_OK);
        let mut u2: *mut Update = std::ptr::null_mut();
        assert_eq!(create_update(obj, c_other, std::ptr::null(), &mut u2), S_OK);
        assert_eq!(write_blob(obj, u2, blob_a.as_ptr(), b"P".as_ptr(), 1), S_OK);
        assert_eq!(submit_blocking(obj, u2), S_OK);
        close_update(obj, u2);
        close_container(obj, c_other);

        // Blocking quota slot (0x38).
        let mut rem: i64 = 0;
        assert_eq!(quota_blocking(obj, provider, &mut rem), S_OK);
        assert!(rem > 0 && (rem as u64) <= QUOTA - 11);

        // Prefix container enumeration slot (0x78).
        extern "system" fn collect_containers(info: *const ContainerInfo, ctx: *mut c_void) -> bool {
            // SAFETY: `ctx` points to `Vec<(String, u32, u64)>` alive during the call.
            let out = unsafe { &mut *ctx.cast::<Vec<(String, u32, u64)>>() };
            // SAFETY: `info` and `info.name` are valid for the callback duration.
            let (name, count, size) = unsafe {
                let info = &*info;
                (
                    CStr::from_ptr(info.name).to_string_lossy().into_owned(),
                    info.blob_count,
                    info.total_size,
                )
            };
            out.push((name, count, size));
            true
        }
        let mut found_containers: Vec<(String, u32, u64)> = Vec::new();
        let prefix = CString::new("SARC").unwrap();
        assert_eq!(
            enumerate_containers_by_name(
                obj,
                provider,
                prefix.as_ptr(),
                (&raw mut found_containers).cast(),
                Some(collect_containers),
            ),
            S_OK
        );
        assert_eq!(found_containers, vec![("SARC0015".to_owned(), 2, 10)]);

        // All blob info slot (0x90).
        extern "system" fn collect_blobs(info: *const BlobInfo, ctx: *mut c_void) -> bool {
            // SAFETY: `ctx` points to `Vec<(String, u32)>` alive during the call.
            let out = unsafe { &mut *ctx.cast::<Vec<(String, u32)>>() };
            // SAFETY: `info` and `info.name` are valid for the callback duration.
            let (name, size) = unsafe {
                let info = &*info;
                (
                    CStr::from_ptr(info.name).to_string_lossy().into_owned(),
                    info.size,
                )
            };
            out.push((name, size));
            true
        }
        let mut found_blobs: Vec<(String, u32)> = Vec::new();
        assert_eq!(
            enumerate_all_blobs(
                obj,
                c_sarc,
                (&raw mut found_blobs).cast(),
                Some(collect_blobs),
            ),
            S_OK
        );
        assert_eq!(
            found_blobs,
            vec![("body".to_owned(), 7), ("header".to_owned(), 3)]
        );
        close_container(obj, c_sarc);

        // Blocking delete slot (0x50).
        assert_eq!(delete_blocking(obj, provider, sarc.as_ptr()), S_OK);
        found_containers.clear();
        assert_eq!(
            enumerate_containers_by_name(
                obj,
                provider,
                std::ptr::null(),
                (&raw mut found_containers).cast(),
                Some(collect_containers),
            ),
            S_OK
        );
        assert_eq!(found_containers, vec![("Player".to_owned(), 1, 1)]);

        close_provider(obj, provider);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn async_submit_and_read_preserve_fifo_order_when_handles_closed_immediately() {
        let root = unique_dir("async-fifo");
        std::fs::create_dir_all(&root).unwrap();
        let provider = give(Provider { root: root.clone() });
        let obj: This = &OBJECT;
        let slot = CString::new("SARC0015").unwrap();
        let blob_name = CString::new("save").unwrap();

        let mut q = std::ptr::null();
        assert_eq!(xasync::XTaskQueueCreate(0, 0, &mut q), S_OK);

        let mut c: *mut Container = std::ptr::null_mut();
        assert_eq!(create_container(obj, provider, slot.as_ptr(), &mut c), S_OK);

        // Submit two async updates back-to-back and close their Update handles
        // immediately after `submit_async` returns (before completion).
        let mut b1 = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        let mut b2 = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        let mut u1: *mut Update = std::ptr::null_mut();
        assert_eq!(create_update(obj, c, std::ptr::null(), &mut u1), S_OK);
        assert_eq!(write_blob(obj, u1, blob_name.as_ptr(), b"first".as_ptr(), 5), S_OK);
        assert_eq!(submit_async(obj, u1, &mut *b1), S_OK);
        close_update(obj, u1);

        let mut u2: *mut Update = std::ptr::null_mut();
        assert_eq!(create_update(obj, c, std::ptr::null(), &mut u2), S_OK);
        assert_eq!(write_blob(obj, u2, blob_name.as_ptr(), b"second-ver".as_ptr(), 10), S_OK);
        assert_eq!(submit_async(obj, u2, &mut *b2), S_OK);
        close_update(obj, u2);

        // Immediately queue an async read and close the Container handle right
        // after `read_async` returns; FIFO order guarantees it sees "second-ver".
        let mut b3 = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        assert_eq!(read_async(obj, c, std::ptr::null(), 0, &mut *b3), S_OK);
        close_container(obj, c);

        assert_eq!(xasync::XAsyncGetStatus(&mut *b1, true), S_OK);
        assert_eq!(submit_result(obj, &mut *b1), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut *b2, true), S_OK);
        assert_eq!(submit_result(obj, &mut *b2), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut *b3, true), S_OK);

        // First call with too-small buffer returns BUFFER_TOO_SMALL and keeps
        // the result available for retry.
        let mut tiny = [0u8; 4];
        let mut count = 0u32;
        assert_eq!(
            read_result(obj, &mut *b3, tiny.len(), tiny.as_mut_ptr(), &mut count),
            BUFFER_TOO_SMALL
        );

        let mut buf = vec![0u8; 256];
        assert_eq!(
            read_result(obj, &mut *b3, buf.len(), buf.as_mut_ptr(), &mut count),
            S_OK
        );
        assert_eq!(count, 1);
        // SAFETY: `read_result` populated one 24-byte XGameSaveBlob entry in `buf`.
        let (got_name, got_data) = unsafe {
            let name_ptr = buf.as_ptr().cast::<usize>().read_unaligned() as *const c_char;
            let data_len = buf.as_ptr().add(8).cast::<u32>().read_unaligned() as usize;
            let data_ptr = buf.as_ptr().add(16).cast::<usize>().read_unaligned() as *const u8;
            (
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned(),
                std::slice::from_raw_parts(data_ptr, data_len).to_vec(),
            )
        };
        assert_eq!(got_name, "save");
        assert_eq!(got_data, b"second-ver");

        xasync::XTaskQueueCloseHandle(q);
        close_provider(obj, provider);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn transient_windows_file_lock_recovers_on_read_and_delete() {
        use std::os::windows::fs::OpenOptionsExt as _;

        let root = unique_dir("win-retry");
        let dir = container_dir(&root, "SARC0015");
        commit(&dir, 1, "SARC0015", "", &[("blob", Source::Data(b"ok-data"))]).unwrap();
        let blob_path = dir.join("v1").join("0");

        // Briefly hold the blob file exclusively (share_mode = 0) on another
        // thread, simulating an antivirus scanner releasing it after ~30 ms.
        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&blob_path)
            .unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            drop(held);
        });

        let c = Container {
            name: "SARC0015".into(),
            dir: dir.clone(),
        };
        let blobs = read(&c, None).expect("read should retry past transient lock");
        releaser.join().unwrap();
        assert_eq!(blobs, vec![("blob".to_owned(), b"ok-data".to_vec())]);

        // Also hold a normal shared read handle inside `dir` (which blocks
        // Windows directory rename with ERROR_ACCESS_DENIED!) for ~30 ms, then
        // verify `delete` retries past it and succeeds.
        let held_for_rename = std::fs::File::open(&blob_path).unwrap();
        let releaser2 = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            drop(held_for_rename);
        });
        assert_eq!(delete(&root, "SARC0015"), S_OK);
        releaser2.join().unwrap();

        let _ = std::fs::remove_dir_all(&root);
    }
}
