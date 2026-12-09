//! A read-through cache, on the cache's drive, of the raw bytes the title's
//! DirectStorage requests read from its files (`LARP_READ_CACHE_GB`, off
//! unless set).
//!
//! Why: on a machine whose game lives on a slow or failing hard drive, the
//! title's streaming waits on those reads (seconds a frame where it stalls)
//! while the cache's drive (an SSD) has room for the parts actually read.
//! The decoded-result store ([`super::store`]) only keeps BCPack results;
//! this keeps the raw file bytes of every file-sourced request.
//!
//! Files are cut in [`BLOCK`]-sized aligned blocks. A block is one file in
//! `readcache/` named by the source file's identity (its lower-cased path,
//! size and modification time, hashed) and the block's number, so a changed
//! game file never serves old bytes. A miss reads the whole block from the
//! game file, serves the asked part, and hands the block to one writer
//! thread (a bounded queue: a full queue drops the block, never waits),
//! which writes it beside its name and renames it in, so a reader never sees
//! half a block. A block whose length is not what it should be is removed
//! and read again. When the blocks pass the size asked for, the oldest go
//! first. Game files are only ever read.

use std::collections::{HashMap, VecDeque};
use std::os::windows::fs::FileExt as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Mutex, OnceLock};

/// Block size: small enough that a miss reads little past what was asked
/// (a failing drive pays per byte), large enough to keep the file count low.
const BLOCK: u64 = 64 << 10;
/// Blocks waiting to be written at most (16 MiB of RAM at most).
const QUEUE: usize = 256;

struct Cache {
    dir: PathBuf,
    cap: u64,
    state: Mutex<State>,
    tx: SyncSender<(String, Vec<u8>)>,
}

#[derive(Default)]
struct State {
    /// Block file name -> its length, for the blocks on disk.
    have: HashMap<String, u64>,
    /// Oldest first, for eviction.
    order: VecDeque<String>,
    bytes: u64,
}

static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISS_BYTES: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// The size asked for by `LARP_READ_CACHE_GB` (`None`: off).
fn asked() -> Option<u64> {
    let v = std::env::var("LARP_READ_CACHE_GB").ok()?;
    let gb: f64 = v.trim().parse().ok()?;
    (gb > 0.0).then(|| (gb * f64::from(1u32 << 30)) as u64)
}

/// Opens the cache in `dir` when asked for; called once with the cache's
/// folder, before the title's first request.
pub(crate) fn open(dir: PathBuf) {
    CACHE.get_or_init(|| {
        let cap = asked()?;
        if let Err(e) = std::fs::create_dir_all(&dir) {
            tracing::warn!(dir = %dir.display(), %e, "read cache: the folder could not be made; off");
            return None;
        }
        let mut found: Vec<(std::time::SystemTime, String, u64)> = Vec::new();
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Ok(meta) = e.metadata() else { continue };
            if name.ends_with(".blk") {
                found.push((meta.modified().unwrap_or(std::time::UNIX_EPOCH), name, meta.len()));
            } else if name.ends_with(".part") {
                // A write a killed run left half done.
                let _ = std::fs::remove_file(e.path());
            }
        }
        found.sort();
        let mut state = State::default();
        for (_, name, len) in found {
            state.bytes += len;
            state.order.push_back(name.clone());
            state.have.insert(name, len);
        }
        tracing::info!(
            dir = %dir.display(),
            blocks = state.have.len(),
            mb = state.bytes >> 20,
            cap_gb = cap as f64 / f64::from(1u32 << 30),
            "read cache: on (LARP_READ_CACHE_GB): raw bytes of the title's file reads are kept on this drive"
        );
        let (tx, rx) = sync_channel::<(String, Vec<u8>)>(QUEUE);
        let writer_dir = dir.clone();
        std::thread::Builder::new()
            .name("larp-read-cache".into())
            .spawn(move || {
                for (name, bytes) in rx {
                    write_block(&writer_dir, &name, &bytes);
                }
            })
            .ok()?;
        Some(Cache { dir, cap, state: Mutex::new(state), tx })
    });
}

fn cache() -> Option<&'static Cache> {
    CACHE.get().and_then(Option::as_ref)
}

/// Whether reads go through the cache.
pub(crate) fn on() -> bool {
    cache().is_some()
}

fn write_block(dir: &std::path::Path, name: &str, bytes: &[u8]) {
    let Some(c) = cache() else { return };
    let part = dir.join(format!("{name}.part"));
    let to = dir.join(name);
    if std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, &to)).is_err() {
        let _ = std::fs::remove_file(&part);
        return;
    }
    let mut s = c.state.lock().unwrap_or_else(|e| e.into_inner());
    if s.have.insert(name.to_owned(), bytes.len() as u64).is_none() {
        s.order.push_back(name.to_owned());
        s.bytes += bytes.len() as u64;
    }
    while s.bytes > c.cap {
        let Some(old) = s.order.pop_front() else { break };
        if let Some(len) = s.have.remove(&old) {
            s.bytes -= len;
            let _ = std::fs::remove_file(dir.join(&old));
        }
    }
}

/// A block's bytes from the cache, if there and whole.
fn get(c: &Cache, name: &str, len: u64) -> Option<Vec<u8>> {
    let known = c.state.lock().unwrap_or_else(|e| e.into_inner()).have.get(name).copied()?;
    if known == len
        && let Ok(bytes) = std::fs::read(c.dir.join(name))
        && bytes.len() as u64 == len
    {
        return Some(bytes);
    }
    // Wrong length or unreadable: forget it, read the game file again.
    let mut s = c.state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = s.have.remove(name) {
        s.bytes -= l;
        s.order.retain(|n| n != name);
    }
    let _ = std::fs::remove_file(c.dir.join(name));
    None
}

fn read_exact_at(file: &std::fs::File, mut at: u64, mut out: &mut [u8]) -> std::io::Result<()> {
    while !out.is_empty() {
        match file.seek_read(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                at += n as u64;
                out = &mut out[n..];
            }
        }
    }
    Ok(())
}

/// Fills `out` with the bytes of `file` (identity `key`, `size` bytes) at
/// `offset`, through the cache. `None` when the cache is off; an error is
/// the game file's.
pub(crate) fn read(key: u64, size: u64, file: &std::fs::File, offset: u64, out: &mut [u8]) -> Option<std::io::Result<()>> {
    let c = cache()?;
    let end = offset.checked_add(out.len() as u64)?;
    if end > size {
        return None;
    }
    let mut pos = offset;
    while pos < end {
        let block = pos / BLOCK;
        let start = block * BLOCK;
        let len = BLOCK.min(size - start);
        let from = (pos - start) as usize;
        let take = (end.min(start + len) - pos) as usize;
        let at = (pos - offset) as usize;
        let name = format!("{key:016x}-{block:08x}.blk");
        if let Some(bytes) = get(c, &name, len) {
            out[at..at + take].copy_from_slice(&bytes[from..from + take]);
            HITS.fetch_add(1, Relaxed);
            HIT_BYTES.fetch_add(take as u64, Relaxed);
        } else {
            let mut bytes = vec![0; len as usize];
            if let Err(e) = read_exact_at(file, start, &mut bytes) {
                return Some(Err(e));
            }
            out[at..at + take].copy_from_slice(&bytes[from..from + take]);
            MISSES.fetch_add(1, Relaxed);
            MISS_BYTES.fetch_add(len, Relaxed);
            if let Err(TrySendError::Full(_)) = c.tx.try_send((name, bytes)) {
                DROPPED.fetch_add(1, Relaxed);
            }
        }
        pos += take as u64;
    }
    report();
    Some(Ok(()))
}

/// A line a minute: blocks served from the cache and read from the game's drive.
fn report() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 60) {
        return;
    }
    *last = Some(now);
    let Some(c) = cache() else { return };
    let s = c.state.lock().unwrap_or_else(|e| e.into_inner());
    tracing::info!(
        hits = HITS.load(Relaxed),
        hit_mb = HIT_BYTES.load(Relaxed) >> 20,
        misses = MISSES.load(Relaxed),
        miss_mb = MISS_BYTES.load(Relaxed) >> 20,
        dropped = DROPPED.load(Relaxed),
        kept_mb = s.bytes >> 20,
        blocks = s.have.len(),
        "read cache: since the start"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_math_covers_a_read_across_blocks() {
        // A read from the middle of block 0 into block 1 takes the tail of
        // 0 and the head of 1.
        let (offset, len, size) = (BLOCK - 10, 30u64, 3 * BLOCK);
        let mut pos = offset;
        let end = offset + len;
        let mut parts = Vec::new();
        while pos < end {
            let block = pos / BLOCK;
            let start = block * BLOCK;
            let blen = BLOCK.min(size - start);
            let take = end.min(start + blen) - pos;
            parts.push((block, pos - start, take));
            pos += take;
        }
        assert_eq!(parts, vec![(0, BLOCK - 10, 10), (1, 0, 20)]);
    }

    #[test]
    fn off_without_the_variable() {
        // SAFETY: tests of this module do not read the variable elsewhere.
        unsafe { std::env::remove_var("LARP_READ_CACHE_GB") };
        assert!(asked().is_none());
    }
}
