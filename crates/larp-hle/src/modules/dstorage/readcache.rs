//! A read-through cache, on the cache's drive (or `LARP_READ_CACHE_DIR`), of
//! the raw bytes the title's DirectStorage requests read from its files
//! (`LARP_READ_CACHE_GB`, off unless set).
//!
//! Why: on a machine whose game lives on a slow or failing hard drive, the
//! title's streaming waits on those reads (seconds a frame where it stalls)
//! while an SSD has room for the parts actually read. This keeps the raw file
//! bytes of every file-sourced request.
//!
//! Files are cut in [`BLOCK`]-sized aligned blocks. In legacy mode, a block is
//! one file in `readcache/` named by the source file's identity (its
//! lower-cased path, size and modification time, hashed) and the block's
//! number, so a changed game file never serves old bytes. With
//! `LARP_READ_CACHE_PACK=1`, blocks live in a single packed container
//! (`pack.bin` + `index.bin`) with S3-FIFO scan-resistant eviction and CRC-32
//! verification. Game files are only ever read.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsStr;
use std::os::windows::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};

mod pack;

/// Block size: small enough that a miss reads little past what was asked
/// (a failing drive pays per byte), large enough to keep the file count low.
pub(super) const BLOCK: u64 = 64 << 10;
/// Blocks waiting to be written at most (16 MiB of RAM at most).
const QUEUE: usize = 256;
/// Per-writer channel capacity for v2 (2 * 256 = 512 blocks, <= 32 MiB transient RAM).
const QUEUE_V2: usize = 256;
/// Maximum contiguous missing blocks fetched in one coalesced read syscall (1 MiB).
pub(super) const MAX_COALESCE_BLOCKS: usize = 16;
/// Maximum extra consecutive missing blocks read ahead on sequential misses (256 KiB).
const READAHEAD_BLOCKS: usize = 4;
/// Maximum consecutive already-cached blocks bridged during a batch-hinted miss read.
const MAX_HINT_CACHED_GAP: usize = 2;
/// Sentinel block index for unused slots in the sequential miss tracker.
pub(super) const EMPTY_NEXT_BLOCK: u64 = u64::MAX;
/// Upper bound for opt-in in-RAM hot block cache (`LARP_READ_CACHE_RAM_MB`).
const MAX_RAM_CACHE_MB: u64 = 1024;

/// Bounded Clock-LRU in-RAM hot block cache (`LARP_READ_CACHE_RAM_MB`, off by default).
#[derive(Default)]
pub(super) struct RamHotCache {
    cap: u64,
    bytes: u64,
    map: HashMap<(u64, u64), (Arc<Vec<u8>>, bool)>,
    order: VecDeque<(u64, u64)>,
}

impl RamHotCache {
    pub(super) fn new(cap: u64) -> Self {
        Self {
            cap,
            bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn contains(&self, key: (u64, u64)) -> bool {
        self.cap > 0 && self.map.contains_key(&key)
    }

    pub(super) fn get(&mut self, key: (u64, u64), expected_len: u64) -> Option<Arc<Vec<u8>>> {
        if self.cap == 0 {
            return None;
        }
        let matches = self
            .map
            .get(&key)
            .map(|(b, _)| b.len() as u64 == expected_len)?;
        if matches {
            let (bytes, referenced) = self.map.get_mut(&key)?;
            *referenced = true;
            Some(Arc::clone(bytes))
        } else {
            self.remove(key);
            None
        }
    }

    pub(super) fn remove(&mut self, key: (u64, u64)) {
        if let Some((old, _)) = self.map.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old.len() as u64);
        }
    }

    pub(super) fn insert(&mut self, key: (u64, u64), data: Arc<Vec<u8>>) {
        if self.cap == 0 {
            return;
        }
        let len = data.len() as u64;
        if len == 0 || len > self.cap {
            return;
        }
        if let Some(old_len) = self.map.get(&key).map(|(b, _)| b.len() as u64) {
            let target = self.cap.saturating_sub(len);
            let after_update = self.bytes.saturating_sub(old_len);
            if after_update > target {
                self.evict_until(target, Some(key));
            }
            if let Some((entry_bytes, referenced)) = self.map.get_mut(&key) {
                let cur_old = entry_bytes.len() as u64;
                *entry_bytes = data;
                *referenced = true;
                self.bytes = self.bytes.saturating_sub(cur_old) + len;
                return;
            }
        }
        let target = self.cap.saturating_sub(len);
        if self.bytes > target {
            self.evict_until(target, None);
        }
        self.map.insert(key, (data, false));
        self.order.push_back(key);
        self.bytes += len;
    }

    fn evict_until(&mut self, target_bytes: u64, keep: Option<(u64, u64)>) {
        let max_steps = self.order.len().saturating_mul(2).saturating_add(2);
        let mut steps = 0usize;
        while self.bytes > target_bytes && steps < max_steps {
            steps += 1;
            let Some(k) = self.order.pop_front() else {
                break;
            };
            if keep == Some(k) {
                if self.map.contains_key(&k) {
                    self.order.push_back(k);
                }
                continue;
            }
            let Some((entry_bytes, referenced)) = self.map.get_mut(&k) else {
                continue;
            };
            if *referenced {
                *referenced = false;
                self.order.push_back(k);
            } else {
                let old_len = entry_bytes.len() as u64;
                self.map.remove(&k);
                self.bytes = self.bytes.saturating_sub(old_len);
            }
        }
    }
}

enum Backend {
    Legacy(Cache),
    Pack(pack::PackCache),
}

struct Cache {
    shared: Arc<Shared>,
    txs: Vec<SyncSender<(String, Arc<Vec<u8>>)>>,
}

struct Shared {
    dir: PathBuf,
    cap: u64,
    v2: bool,
    hdd_serial: bool,
    readahead_blocks: usize,
    ram_cap: u64,
    state: Mutex<State>,
    /// 8-slot MRU tracker of `(key, next_expected_block)` for sequential read-ahead.
    /// Kept strictly disjoint from `state` (never lock both at the same time).
    recent: Mutex<[(u64, u64); 8]>,
    stats: Stats,
}

#[derive(Default)]
struct State {
    /// Block file name -> `(length, referenced)` for on-disk blocks.
    have: HashMap<String, (u64, bool)>,
    /// Oldest first (v1) or Clock hand queue (v2), for eviction.
    order: VecDeque<String>,
    bytes: u64,
    /// In-flight blocks queued for disk write (v2 only); served from RAM on hit.
    pending: HashMap<String, Arc<Vec<u8>>>,
    /// Optional bounded in-RAM hot block cache (`LARP_READ_CACHE_RAM_MB`).
    ram: RamHotCache,
}

#[derive(Default)]
struct Stats {
    hits: AtomicU64,
    ram_hits: AtomicU64,
    hit_bytes: AtomicU64,
    misses: AtomicU64,
    miss_bytes: AtomicU64,
    coalesced_reads: AtomicU64,
    readahead_blocks: AtomicU64,
    dropped: AtomicU64,
}

enum HitBytes {
    Ram(Arc<Vec<u8>>),
    Disk(Vec<u8>),
    DiskShared(Arc<Vec<u8>>),
}

impl HitBytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Ram(b) | Self::DiskShared(b) => b.as_slice(),
            Self::Disk(b) => b.as_slice(),
        }
    }

    fn is_ram(&self) -> bool {
        matches!(self, Self::Ram(_))
    }
}

static CACHE: OnceLock<Option<Backend>> = OnceLock::new();
static HDD_READ_LOCK: Mutex<()> = Mutex::new(());

/// The size asked for by `LARP_READ_CACHE_GB` (`None`: off).
fn asked() -> Option<u64> {
    let v = std::env::var("LARP_READ_CACHE_GB").ok()?;
    let gb: f64 = v.trim().parse().ok()?;
    (gb > 0.0).then(|| (gb * f64::from(1u32 << 30)) as u64)
}

/// Optional directory override (`LARP_READ_CACHE_DIR`): when set and non-empty,
/// overrides `default_dir` so readcache can reside on a fast SSD even when
/// `LARP_CACHE_DIR` points to an HDD.
fn resolve_cache_dir(default_dir: PathBuf, override_dir: Option<&OsStr>) -> PathBuf {
    let Some(raw) = override_dir else {
        return default_dir;
    };
    if let Some(text) = raw.to_str() {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            default_dir
        } else {
            PathBuf::from(trimmed)
        }
    } else if raw.is_empty() {
        default_dir
    } else {
        PathBuf::from(raw)
    }
}

fn parse_v2_val(v: &str) -> bool {
    let t = v.trim();
    t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
}

/// Whether opt-in `LARP_READ_CACHE_V2` is enabled (`1`, `true`, or `on`, case-insensitive).
fn v2_enabled() -> bool {
    std::env::var("LARP_READ_CACHE_V2").ok().is_some_and(|v| parse_v2_val(&v))
}

fn parse_pack_flag(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let t = v.trim();
        t == "1"
            || t.eq_ignore_ascii_case("true")
            || t.eq_ignore_ascii_case("on")
            || t.eq_ignore_ascii_case("yes")
    })
}

/// Whether opt-in `LARP_READ_CACHE_PACK` is enabled (`1`/`true`/`on`/`yes`, OFF by default).
fn pack_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_pack_flag(std::env::var("LARP_READ_CACHE_PACK").ok().as_deref()))
}

fn parse_ram_cache_bytes(value: Option<&str>) -> u64 {
    let Some(v) = value else {
        return 0;
    };
    let Ok(mb) = v.trim().parse::<u64>() else {
        return 0;
    };
    if mb == 0 {
        return 0;
    }
    mb.min(MAX_RAM_CACHE_MB) << 20
}

/// Bounded in-RAM hot block cache capacity in bytes (`LARP_READ_CACHE_RAM_MB`, `0` by default).
fn ram_cache_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let bytes = parse_ram_cache_bytes(std::env::var("LARP_READ_CACHE_RAM_MB").ok().as_deref());
        if bytes > 0 {
            tracing::info!(
                ram_mb = bytes >> 20,
                "read cache: bounded in-RAM hot block cache enabled (LARP_READ_CACHE_RAM_MB)"
            );
        }
        bytes
    })
}

fn parse_hdd_serial(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether opt-in `LARP_READ_CACHE_HDD_SERIAL` is enabled (`1`).
fn hdd_serial_enabled() -> bool {
    parse_hdd_serial(std::env::var("LARP_READ_CACHE_HDD_SERIAL").ok().as_deref())
}

fn parse_readahead_blocks(value: Option<&str>) -> usize {
    let Some(v) = value else {
        return READAHEAD_BLOCKS;
    };
    v.trim()
        .parse::<usize>()
        .ok()
        .map_or(READAHEAD_BLOCKS, |n| n.min(MAX_COALESCE_BLOCKS))
}

fn readahead_blocks_override() -> usize {
    parse_readahead_blocks(std::env::var("LARP_READ_CACHE_READAHEAD").ok().as_deref())
}

pub(super) fn lower_writer_thread_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle for the calling thread.
        let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
}

fn scan_dir(dir: &Path) -> Option<State> {
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(dir = %dir.display(), %e, "read cache: the folder could not be made; off");
        return None;
    }
    let mut found: Vec<(std::time::SystemTime, String, u64)> = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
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
        state.have.insert(name, (len, false));
    }
    Some(state)
}

#[allow(dead_code)]
fn open_with(dir: PathBuf, cap: u64, v2: bool) -> Option<Cache> {
    open_with_config(dir, cap, v2, false, READAHEAD_BLOCKS, 0)
}

fn open_with_config(
    dir: PathBuf,
    cap: u64,
    v2: bool,
    hdd_serial: bool,
    readahead_blocks: usize,
    ram_cap: u64,
) -> Option<Cache> {
    let readahead_blocks = readahead_blocks.min(MAX_COALESCE_BLOCKS);
    let mut state = scan_dir(&dir)?;
    state.ram = RamHotCache::new(ram_cap);
    let shared = Arc::new(Shared {
        dir,
        cap,
        v2,
        hdd_serial,
        readahead_blocks,
        ram_cap,
        state: Mutex::new(state),
        recent: Mutex::new([(0, EMPTY_NEXT_BLOCK); 8]),
        stats: Stats::default(),
    });
    {
        let s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if v2 {
            tracing::info!(
                dir = %shared.dir.display(),
                blocks = s.have.len(),
                mb = s.bytes >> 20,
                cap_gb = cap as f64 / f64::from(1u32 << 30),
                writers = 2usize,
                queue = QUEUE_V2 * 2,
                max_coalesce = MAX_COALESCE_BLOCKS,
                hdd_serial = shared.hdd_serial,
                readahead = shared.readahead_blocks,
                "read cache: on (LARP_READ_CACHE_GB, LARP_READ_CACHE_V2=1): raw bytes of the title's file reads are kept on this drive"
            );
        } else {
            tracing::info!(
                dir = %shared.dir.display(),
                blocks = s.have.len(),
                mb = s.bytes >> 20,
                cap_gb = cap as f64 / f64::from(1u32 << 30),
                hdd_serial = shared.hdd_serial,
                readahead = shared.readahead_blocks,
                "read cache: on (LARP_READ_CACHE_GB): raw bytes of the title's file reads are kept on this drive"
            );
        }
    }
    let mut txs = Vec::with_capacity(if v2 { 2 } else { 1 });
    if v2 {
        for idx in 0..2 {
            let (tx, rx) = sync_channel::<(String, Arc<Vec<u8>>)>(QUEUE_V2);
            let writer_shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name(format!("larp-read-cache-{idx}"))
                .spawn(move || {
                    lower_writer_thread_priority();
                    for (name, bytes) in rx {
                        write_block_v2(&writer_shared, &name, &bytes);
                    }
                })
                .ok()?;
            txs.push(tx);
        }
    } else {
        let (tx, rx) = sync_channel::<(String, Arc<Vec<u8>>)>(QUEUE);
        let writer_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("larp-read-cache".into())
            .spawn(move || {
                lower_writer_thread_priority();
                for (name, bytes) in rx {
                    write_block_v1(&writer_shared, &name, &bytes);
                }
            })
            .ok()?;
        txs.push(tx);
    }
    Some(Cache { shared, txs })
}

/// Opens the cache in `default_dir` (or `LARP_READ_CACHE_DIR` if set and
/// non-empty) when `LARP_READ_CACHE_GB > 0`; called once before the title's
/// first request.
pub(crate) fn open(default_dir: PathBuf) {
    CACHE.get_or_init(|| {
        let cap = asked()?;
        let override_dir = std::env::var_os("LARP_READ_CACHE_DIR");
        let dir = resolve_cache_dir(default_dir, override_dir.as_deref());
        let hdd_serial = hdd_serial_enabled();
        let readahead = readahead_blocks_override();
        let ram_cap = ram_cache_bytes();
        if pack_enabled() {
            pack::PackCache::open(dir, cap, hdd_serial, readahead, ram_cap).map(Backend::Pack)
        } else {
            open_with_config(dir, cap, v2_enabled(), hdd_serial, readahead, ram_cap)
                .map(Backend::Legacy)
        }
    });
}

fn cache() -> Option<&'static Backend> {
    CACHE.get().and_then(Option::as_ref)
}

/// Whether reads go through the cache.
pub(crate) fn on() -> bool {
    cache().is_some()
}

/// Non-I/O check: whether all blocks covering `[offset, offset + len)` are
/// currently present in pending writes, RAM hot cache, or the on-disk index.
pub(crate) fn is_cached(key: u64, size: u64, offset: u64, len: usize) -> bool {
    let Some(backend) = cache() else {
        return false;
    };
    match backend {
        Backend::Legacy(c) => c.is_cached(key, size, offset, len),
        Backend::Pack(p) => p.is_cached(key, size, offset, len),
    }
}

fn block_name(key: u64, block: u64) -> String {
    format!("{key:016x}-{block:08x}.blk")
}

fn shard_index(key: u64, block: u64) -> usize {
    ((key ^ block) & 1) as usize
}

fn write_block_v1(shared: &Shared, name: &str, bytes: &[u8]) {
    let part = shared.dir.join(format!("{name}.part"));
    let to = shared.dir.join(name);
    if std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, &to)).is_err() {
        let _ = std::fs::remove_file(&part);
        return;
    }
    let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    let len = bytes.len() as u64;
    if s.have.insert(name.to_owned(), (len, false)).is_none() {
        s.order.push_back(name.to_owned());
        s.bytes += len;
    }
    while s.bytes > shared.cap {
        let Some(old) = s.order.pop_front() else { break };
        if let Some((old_len, _)) = s.have.remove(&old) {
            s.bytes -= old_len;
            let _ = std::fs::remove_file(shared.dir.join(&old));
        }
    }
}

/// Evicts cold blocks using O(1) Second-Chance (Clock) LRU until `s.bytes <= cap`.
/// Returns evicted filenames so the caller can delete them outside the `state` lock.
fn evict_clock(s: &mut State, cap: u64) -> Vec<String> {
    let mut to_remove = Vec::new();
    let max_steps = s.order.len().saturating_mul(2).saturating_add(1);
    let mut steps = 0usize;
    while s.bytes > cap && steps < max_steps {
        steps += 1;
        let Some(old) = s.order.pop_front() else { break };
        let Some(&(len, referenced)) = s.have.get(&old) else {
            continue;
        };
        if referenced {
            if let Some(entry) = s.have.get_mut(&old) {
                entry.1 = false;
            }
            s.order.push_back(old);
        } else {
            s.have.remove(&old);
            s.bytes = s.bytes.saturating_sub(len);
            to_remove.push(old);
        }
    }
    to_remove
}

fn write_block_v2(shared: &Shared, name: &str, bytes: &Arc<Vec<u8>>) {
    let part = shared.dir.join(format!("{name}.part"));
    let to = shared.dir.join(name);
    if std::fs::write(&part, bytes.as_slice())
        .and_then(|()| std::fs::rename(&part, &to))
        .is_err()
    {
        let _ = std::fs::remove_file(&part);
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.pending.get(name).is_some_and(|p| Arc::ptr_eq(p, bytes)) {
            s.pending.remove(name);
        }
        return;
    }
    let to_remove = {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.pending.get(name).is_some_and(|p| Arc::ptr_eq(p, bytes)) {
            s.pending.remove(name);
        }
        let len = bytes.len() as u64;
        let prev_len = if let Some((old_len, referenced)) = s.have.get_mut(name) {
            let prev = *old_len;
            *old_len = len;
            *referenced = false;
            Some(prev)
        } else {
            None
        };
        if let Some(prev) = prev_len {
            s.bytes = s.bytes.saturating_sub(prev) + len;
        } else {
            s.have.insert(name.to_owned(), (len, false));
            s.order.push_back(name.to_owned());
            s.bytes += len;
        }
        evict_clock(&mut s, shared.cap)
    };
    for old in to_remove {
        let _ = std::fs::remove_file(shared.dir.join(&old));
    }
}

/// A block's bytes from the cache, if there and whole (v1).
fn get_v1(shared: &Shared, key: u64, block: u64, name: &str, len: u64) -> Option<HitBytes> {
    let known = {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if shared.ram_cap > 0
            && let Some(bytes) = s.ram.get((key, block), len)
        {
            return Some(HitBytes::Ram(bytes));
        }
        s.have.get(name).copied()?.0
    };
    if known == len
        && let Ok(bytes) = std::fs::read(shared.dir.join(name))
        && bytes.len() as u64 == len
    {
        if shared.ram_cap > 0 {
            let arc = Arc::new(bytes);
            shared
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .ram
                .insert((key, block), Arc::clone(&arc));
            return Some(HitBytes::DiskShared(arc));
        }
        return Some(HitBytes::Disk(bytes));
    }
    // Wrong length or unreadable: forget it, read the game file again.
    let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((l, _)) = s.have.remove(name) {
        s.bytes -= l;
        s.order.retain(|n| n != name);
    }
    if shared.ram_cap > 0 {
        s.ram.remove((key, block));
    }
    let _ = std::fs::remove_file(shared.dir.join(name));
    None
}

/// A block's bytes from in-memory pending writes, RAM hot cache, or the on-disk cache (v2).
fn get_v2(shared: &Shared, key: u64, block: u64, name: &str, len: u64) -> Option<HitBytes> {
    let known = {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = s.pending.get(name) {
            if bytes.len() as u64 == len {
                return Some(HitBytes::Ram(Arc::clone(bytes)));
            }
            return None;
        }
        if shared.ram_cap > 0
            && let Some(bytes) = s.ram.get((key, block), len)
        {
            return Some(HitBytes::Ram(bytes));
        }
        let entry = s.have.get_mut(name)?;
        let known_len = entry.0;
        if known_len == len {
            entry.1 = true;
        }
        known_len
    };
    if known == len
        && let Ok(bytes) = std::fs::read(shared.dir.join(name))
        && bytes.len() as u64 == len
    {
        if shared.ram_cap > 0 {
            let arc = Arc::new(bytes);
            shared
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .ram
                .insert((key, block), Arc::clone(&arc));
            return Some(HitBytes::DiskShared(arc));
        }
        return Some(HitBytes::Disk(bytes));
    }
    // Wrong length or unreadable: remove under lock, then unlink outside the lock.
    let removed = {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if shared.ram_cap > 0 {
            s.ram.remove((key, block));
        }
        if let Some((l, _)) = s.have.remove(name) {
            s.bytes = s.bytes.saturating_sub(l);
            true
        } else {
            false
        }
    };
    if removed {
        let _ = std::fs::remove_file(shared.dir.join(name));
    }
    None
}

pub(super) fn read_exact_at(
    file: &std::fs::File,
    mut at: u64,
    mut out: &mut [u8],
) -> std::io::Result<()> {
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

pub(super) fn read_source_raw(
    hdd_serial: bool,
    file: &std::fs::File,
    at: u64,
    out: &mut [u8],
) -> std::io::Result<()> {
    if hdd_serial {
        let _guard = HDD_READ_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        read_exact_at(file, at, out)
    } else {
        read_exact_at(file, at, out)
    }
}

fn read_source_at(
    shared: &Shared,
    file: &std::fs::File,
    at: u64,
    out: &mut [u8],
) -> std::io::Result<()> {
    read_source_raw(shared.hdd_serial, file, at, out)
}

fn is_sequential_miss(shared: &Shared, key: u64, start_block: u64) -> bool {
    let slots = shared.recent.lock().unwrap_or_else(|e| e.into_inner());
    slots
        .iter()
        .any(|&(k, next_block)| next_block != EMPTY_NEXT_BLOCK && k == key && next_block == start_block)
}

fn update_recent(shared: &Shared, key: u64, next_expected_block: u64) {
    let mut slots = shared.recent.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = slots
        .iter()
        .position(|&(k, next_block)| next_block != EMPTY_NEXT_BLOCK && k == key)
    {
        slots.copy_within(0..pos, 1);
    } else {
        slots.copy_within(0..7, 1);
    }
    slots[0] = (key, next_expected_block);
}

fn has_legacy_block(s: &State, key: u64, block: u64) -> bool {
    if s.ram.contains((key, block)) {
        return true;
    }
    let name = block_name(key, block);
    s.pending.contains_key(&name) || s.have.contains_key(&name)
}

fn plan_miss_run(
    shared: &Shared,
    key: u64,
    start_block: u64,
    end_block: u64,
    total_file_blocks: u64,
    sequential: bool,
    hint_end_block: Option<u64>,
) -> (usize, usize, usize) {
    let s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    let mut req_blocks = 0usize;
    let mut b = start_block;
    while b <= end_block && req_blocks < MAX_COALESCE_BLOCKS {
        if has_legacy_block(&s, key, b) {
            break;
        }
        req_blocks += 1;
        b += 1;
    }
    if req_blocks == 0 {
        return (0, 0, 0);
    }

    let mut hint_blocks = 0usize;
    if let Some(h) = hint_end_block
        && start_block + req_blocks as u64 == end_block + 1
        && h > end_block
        && total_file_blocks > 0
    {
        let max_b = h
            .min(start_block + MAX_COALESCE_BLOCKS as u64 - 1)
            .min(total_file_blocks - 1);
        let mut cached_gap = 0usize;
        let mut last_missing: Option<u64> = None;
        let mut cur = end_block + 1;
        while cur <= max_b {
            if has_legacy_block(&s, key, cur) {
                cached_gap += 1;
                if cached_gap > MAX_HINT_CACHED_GAP {
                    break;
                }
            } else {
                cached_gap = 0;
                last_missing = Some(cur);
            }
            cur += 1;
        }
        if let Some(last) = last_missing {
            hint_blocks = (last - end_block) as usize;
        }
    }

    let max_readahead = shared.readahead_blocks.min(MAX_COALESCE_BLOCKS);
    let mut readahead_blocks = 0usize;
    if hint_blocks == 0 && sequential && max_readahead > 0 {
        while readahead_blocks < max_readahead
            && req_blocks + readahead_blocks < MAX_COALESCE_BLOCKS
            && b < total_file_blocks
        {
            if has_legacy_block(&s, key, b) {
                break;
            }
            readahead_blocks += 1;
            b += 1;
        }
    }
    (req_blocks, hint_blocks, readahead_blocks)
}

fn enqueue_blocks_v2(c: &Cache, key: u64, blocks: Vec<(u64, String, Arc<Vec<u8>>, bool)>) {
    let mut to_send = Vec::with_capacity(blocks.len());
    {
        let mut s = c.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        for (b, bname, block_bytes, is_requested) in blocks {
            if is_requested && c.shared.ram_cap > 0 {
                s.ram.insert((key, b), Arc::clone(&block_bytes));
            }
            if !s.have.contains_key(&bname) && !s.pending.contains_key(&bname) {
                s.pending.insert(bname.clone(), Arc::clone(&block_bytes));
                to_send.push((b, bname, block_bytes));
            }
        }
    }
    let mut failed = Vec::new();
    for (b, bname, block_bytes) in to_send {
        let shard = shard_index(key, b);
        match c.txs[shard].try_send((bname, block_bytes)) {
            Ok(()) => {}
            Err(TrySendError::Full((name, bytes)) | TrySendError::Disconnected((name, bytes))) => {
                failed.push((name, bytes));
                c.shared.stats.dropped.fetch_add(1, Relaxed);
            }
        }
    }
    if !failed.is_empty() {
        let mut s = c.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        for (name, bytes) in failed {
            if s.pending.get(&name).is_some_and(|p| Arc::ptr_eq(p, &bytes)) {
                s.pending.remove(&name);
            }
        }
    }
}

fn read_v1(
    c: &Cache,
    key: u64,
    size: u64,
    file: &std::fs::File,
    offset: u64,
    out: &mut [u8],
) -> Option<std::io::Result<()>> {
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
        let name = block_name(key, block);
        if let Some(bytes) = get_v1(&c.shared, key, block, &name, len) {
            out[at..at + take].copy_from_slice(&bytes.as_slice()[from..from + take]);
            c.shared.stats.hits.fetch_add(1, Relaxed);
            if bytes.is_ram() {
                c.shared.stats.ram_hits.fetch_add(1, Relaxed);
            }
            c.shared.stats.hit_bytes.fetch_add(take as u64, Relaxed);
        } else {
            let mut bytes = vec![0; len as usize];
            if let Err(e) = read_source_at(&c.shared, file, start, &mut bytes) {
                return Some(Err(e));
            }
            out[at..at + take].copy_from_slice(&bytes[from..from + take]);
            c.shared.stats.misses.fetch_add(1, Relaxed);
            c.shared.stats.miss_bytes.fetch_add(len, Relaxed);
            let arc = Arc::new(bytes);
            if c.shared.ram_cap > 0 {
                c.shared
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .ram
                    .insert((key, block), Arc::clone(&arc));
            }
            if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) =
                c.txs[0].try_send((name, arc))
            {
                c.shared.stats.dropped.fetch_add(1, Relaxed);
            }
        }
        pos += take as u64;
    }
    Some(Ok(()))
}

fn read_v2(
    c: &Cache,
    key: u64,
    size: u64,
    file: &std::fs::File,
    offset: u64,
    out: &mut [u8],
    hint_end_block: Option<u64>,
) -> Option<std::io::Result<()>> {
    let end = offset.checked_add(out.len() as u64)?;
    if end > size {
        return None;
    }
    if out.is_empty() {
        return Some(Ok(()));
    }
    let total_file_blocks = size.div_ceil(BLOCK);
    let end_block = (end - 1) / BLOCK;
    let mut pos = offset;
    while pos < end {
        let start_block = pos / BLOCK;
        let start = start_block * BLOCK;
        let len = BLOCK.min(size - start);
        let name = block_name(key, start_block);
        if let Some(bytes) = get_v2(&c.shared, key, start_block, &name, len) {
            let from = (pos - start) as usize;
            let take = (end.min(start + len) - pos) as usize;
            let at = (pos - offset) as usize;
            out[at..at + take].copy_from_slice(&bytes.as_slice()[from..from + take]);
            c.shared.stats.hits.fetch_add(1, Relaxed);
            if bytes.is_ram() {
                c.shared.stats.ram_hits.fetch_add(1, Relaxed);
            }
            c.shared.stats.hit_bytes.fetch_add(take as u64, Relaxed);
            pos += take as u64;
            continue;
        }

        let sequential = is_sequential_miss(&c.shared, key, start_block);
        let (req_blocks, hint_blocks, mut readahead_blocks) = plan_miss_run(
            &c.shared,
            key,
            start_block,
            end_block,
            total_file_blocks,
            sequential,
            hint_end_block,
        );
        if req_blocks == 0 {
            // Another thread cached `start_block` concurrently; retry as a hit.
            continue;
        }

        let run_start = start;
        let mut total_blocks = req_blocks + hint_blocks + readahead_blocks;
        let mut run_end = ((start_block + total_blocks as u64) * BLOCK).min(size);
        let mut buf = vec![0u8; (run_end - run_start) as usize];
        if let Err(e) = read_source_at(&c.shared, file, run_start, &mut buf) {
            if hint_blocks > 0 || readahead_blocks > 0 {
                // Fall back once to reading only the requested missing blocks without read-ahead/hint.
                total_blocks = req_blocks;
                readahead_blocks = 0;
                run_end = ((start_block + total_blocks as u64) * BLOCK).min(size);
                buf.resize((run_end - run_start) as usize, 0);
                if let Err(e2) = read_source_at(&c.shared, file, run_start, &mut buf) {
                    return Some(Err(e2));
                }
            } else {
                return Some(Err(e));
            }
        }

        let req_end_byte = ((start_block + req_blocks as u64) * BLOCK).min(size);
        let copy_end = end.min(req_end_byte);
        let take = (copy_end - pos) as usize;
        let buf_from = (pos - run_start) as usize;
        let at = (pos - offset) as usize;
        out[at..at + take].copy_from_slice(&buf[buf_from..buf_from + take]);
        pos = copy_end;

        let mut blocks = Vec::with_capacity(total_blocks);
        for i in 0..total_blocks {
            let b = start_block + i as u64;
            let b_off = i * BLOCK as usize;
            let b_end = ((i + 1) * BLOCK as usize).min(buf.len());
            let block_bytes = Arc::new(buf[b_off..b_end].to_vec());
            let b_len = block_bytes.len() as u64;
            c.shared.stats.misses.fetch_add(1, Relaxed);
            c.shared.stats.miss_bytes.fetch_add(b_len, Relaxed);
            blocks.push((b, block_name(key, b), block_bytes, i < req_blocks));
        }
        if total_blocks >= 2 {
            c.shared.stats.coalesced_reads.fetch_add(1, Relaxed);
        }
        if readahead_blocks > 0 {
            c.shared.stats.readahead_blocks.fetch_add(readahead_blocks as u64, Relaxed);
        }
        update_recent(&c.shared, key, start_block + total_blocks as u64);
        enqueue_blocks_v2(c, key, blocks);
    }
    Some(Ok(()))
}

impl Cache {
    fn is_cached(&self, key: u64, size: u64, offset: u64, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = offset.checked_add(len as u64) else {
            return false;
        };
        if end > size {
            return false;
        }
        let start_block = offset / BLOCK;
        let end_block = (end - 1) / BLOCK;
        let s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        (start_block..=end_block).all(|b| has_legacy_block(&s, key, b))
    }

    #[cfg(test)]
    fn read(
        &self,
        key: u64,
        size: u64,
        file: &std::fs::File,
        offset: u64,
        out: &mut [u8],
    ) -> Option<std::io::Result<()>> {
        self.read_with_hint(key, size, file, offset, out, None)
    }

    fn read_with_hint(
        &self,
        key: u64,
        size: u64,
        file: &std::fs::File,
        offset: u64,
        out: &mut [u8],
        hint_end_block: Option<u64>,
    ) -> Option<std::io::Result<()>> {
        if self.shared.v2 {
            read_v2(self, key, size, file, offset, out, hint_end_block)
        } else {
            read_v1(self, key, size, file, offset, out)
        }
    }
}

/// Fills `out` with the bytes of `file` (identity `key`, `size` bytes) at
/// `offset`, through the cache, optionally coalescing up to `hint_end_block`
/// on a miss. `None` when the cache is off; an error is the game file's.
pub(crate) fn read_with_hint(
    key: u64,
    size: u64,
    file: &std::fs::File,
    offset: u64,
    out: &mut [u8],
    hint_end_block: Option<u64>,
) -> Option<std::io::Result<()>> {
    let backend = cache()?;
    let res = match backend {
        Backend::Legacy(c) => c.read_with_hint(key, size, file, offset, out, hint_end_block)?,
        Backend::Pack(p) => p.read_with_hint(key, size, file, offset, out, hint_end_block)?,
    };
    report(backend);
    Some(res)
}

/// Fills `out` with the bytes of `file` (identity `key`, `size` bytes) at
/// `offset`, through the cache. `None` when the cache is off; an error is
/// the game file's.
#[allow(dead_code)]
pub(crate) fn read(
    key: u64,
    size: u64,
    file: &std::fs::File,
    offset: u64,
    out: &mut [u8],
) -> Option<std::io::Result<()>> {
    read_with_hint(key, size, file, offset, out, None)
}

/// A line a minute: blocks served from the cache and read from the game's drive.
fn report(backend: &Backend) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 60) {
        return;
    }
    *last = Some(now);
    match backend {
        Backend::Pack(p) => p.log_report(),
        Backend::Legacy(c) => {
            let s = c.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let st = &c.shared.stats;
            if c.shared.v2 {
                tracing::info!(
                    hits = st.hits.load(Relaxed),
                    ram_hits = st.ram_hits.load(Relaxed),
                    hit_mb = st.hit_bytes.load(Relaxed) >> 20,
                    misses = st.misses.load(Relaxed),
                    miss_mb = st.miss_bytes.load(Relaxed) >> 20,
                    coalesced = st.coalesced_reads.load(Relaxed),
                    readahead = st.readahead_blocks.load(Relaxed),
                    dropped = st.dropped.load(Relaxed),
                    kept_mb = s.bytes >> 20,
                    blocks = s.have.len(),
                    "read cache: since the start"
                );
            } else {
                tracing::info!(
                    hits = st.hits.load(Relaxed),
                    ram_hits = st.ram_hits.load(Relaxed),
                    hit_mb = st.hit_bytes.load(Relaxed) >> 20,
                    misses = st.misses.load(Relaxed),
                    miss_mb = st.miss_bytes.load(Relaxed) >> 20,
                    dropped = st.dropped.load(Relaxed),
                    kept_mb = s.bytes >> 20,
                    blocks = s.have.len(),
                    "read cache: since the start"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;
    use std::sync::mpsc::Receiver;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Relaxed);
            let dir = std::env::temp_dir().join(format!("larp-readcache-test-{}-{tag}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    impl Cache {
        fn new_for_test_paused(
            dir: PathBuf,
            cap: u64,
        ) -> (Self, Vec<Receiver<(String, Arc<Vec<u8>>)>>) {
            Self::new_for_test_paused_with_ram(dir, cap, 0)
        }

        fn new_for_test_paused_with_ram(
            dir: PathBuf,
            cap: u64,
            ram_cap: u64,
        ) -> (Self, Vec<Receiver<(String, Arc<Vec<u8>>)>>) {
            let state = State {
                ram: RamHotCache::new(ram_cap),
                ..Default::default()
            };
            let shared = Arc::new(Shared {
                dir,
                cap,
                v2: true,
                hdd_serial: false,
                readahead_blocks: READAHEAD_BLOCKS,
                ram_cap,
                state: Mutex::new(state),
                recent: Mutex::new([(0, EMPTY_NEXT_BLOCK); 8]),
                stats: Stats::default(),
            });
            let mut txs = Vec::with_capacity(2);
            let mut rxs = Vec::with_capacity(2);
            for _ in 0..2 {
                let (tx, rx) = sync_channel(QUEUE_V2);
                txs.push(tx);
                rxs.push(rx);
            }
            (Self { shared, txs }, rxs)
        }
    }

    fn make_source_file(dir: &Path, size: u64) -> (std::fs::File, Vec<u8>) {
        let path = dir.join("game.rpf");
        let mut data = vec![0u8; size as usize];
        for (idx, b) in data.iter_mut().enumerate() {
            *b = ((idx / BLOCK as usize).wrapping_mul(37) ^ (idx & 0xff)) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
            f.flush().unwrap();
        }
        (std::fs::File::open(&path).unwrap(), data)
    }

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

    #[test]
    fn read_cache_dir_override_replaces_default_only_when_non_empty() {
        let default = PathBuf::from(r"X:\cache\readcache");
        assert_eq!(resolve_cache_dir(default.clone(), None), default);
        assert_eq!(resolve_cache_dir(default.clone(), Some(OsStr::new(""))), default);
        assert_eq!(resolve_cache_dir(default.clone(), Some(OsStr::new("   "))), default);
        assert_eq!(
            resolve_cache_dir(default.clone(), Some(OsStr::new(r"  S:\fast\readcache  "))),
            PathBuf::from(r"S:\fast\readcache")
        );
    }

    #[test]
    fn v2_defaults_to_off_and_parses_truthy() {
        if std::env::var_os("LARP_READ_CACHE_V2").is_none() {
            assert!(!v2_enabled());
        }
        assert!(parse_v2_val("1"));
        assert!(parse_v2_val("true"));
        assert!(parse_v2_val("TRUE"));
        assert!(parse_v2_val("True"));
        assert!(parse_v2_val("on"));
        assert!(parse_v2_val(" ON "));
        assert!(!parse_v2_val(""));
        assert!(!parse_v2_val("0"));
        assert!(!parse_v2_val("false"));
        assert!(!parse_v2_val("off"));
    }

    #[test]
    fn v2_pending_ram_hit_and_deduplication() {
        let tmp = TempDir::new("pending");
        let cache_dir = tmp.0.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let (file, expected) = make_source_file(&tmp.0, 2 * BLOCK);
        let (c, rxs) = Cache::new_for_test_paused(cache_dir.clone(), 16 * BLOCK);
        let key = 0x1234_5678_9abc_def0;

        let mut out1 = vec![0u8; BLOCK as usize];
        c.read(key, expected.len() as u64, &file, 0, &mut out1).unwrap().unwrap();
        assert_eq!(&out1[..], &expected[..BLOCK as usize]);
        assert_eq!(c.shared.stats.misses.load(Relaxed), 1);
        assert_eq!(c.shared.stats.hits.load(Relaxed), 0);
        assert_eq!(c.shared.stats.ram_hits.load(Relaxed), 0);

        let name0 = block_name(key, 0);
        // No disk file has been written (writers are paused), yet pending holds block 0.
        assert!(!cache_dir.join(&name0).exists());
        assert!(c.shared.state.lock().unwrap().pending.contains_key(&name0));

        // Second read of block 0 hits RAM directly and does not enqueue a duplicate.
        let mut out2 = vec![0u8; 1024];
        c.read(key, expected.len() as u64, &file, 128, &mut out2).unwrap().unwrap();
        assert_eq!(&out2[..], &expected[128..128 + 1024]);
        assert_eq!(c.shared.stats.hits.load(Relaxed), 1);
        assert_eq!(c.shared.stats.ram_hits.load(Relaxed), 1);
        assert_eq!(c.shared.stats.misses.load(Relaxed), 1);

        // Even calling enqueue_blocks_v2 again for the same block is deduplicated.
        enqueue_blocks_v2(&c, key, vec![(0, name0.clone(), Arc::new(vec![0u8; BLOCK as usize]), true)]);
        let shard = shard_index(key, 0);
        assert!(rxs[shard].try_recv().is_ok());
        assert!(rxs[shard].try_recv().is_err());

        // When a shard queue is full, dropped blocks are removed from pending and counted.
        let full_shard = shard_index(key, 1);
        for i in 0..QUEUE_V2 {
            c.txs[full_shard].try_send((format!("fill-{i}"), Arc::new(vec![1u8; 4]))).unwrap();
        }
        let name1 = block_name(key, 1);
        enqueue_blocks_v2(&c, key, vec![(1, name1.clone(), Arc::new(vec![2u8; BLOCK as usize]), true)]);
        assert_eq!(c.shared.stats.dropped.load(Relaxed), 1);
        assert!(!c.shared.state.lock().unwrap().pending.contains_key(&name1));
    }

    #[test]
    fn v2_clock_lru_keeps_referenced_blocks_and_evicts_cold() {
        let tmp = TempDir::new("clock");
        let cache_dir = tmp.0.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let (c, _rxs) = Cache::new_for_test_paused(cache_dir.clone(), 2 * BLOCK);

        let a = "0000000000000001-00000000.blk".to_owned();
        let b = "0000000000000001-00000001.blk".to_owned();
        let d = "0000000000000001-00000002.blk".to_owned();
        std::fs::write(cache_dir.join(&a), vec![1u8; BLOCK as usize]).unwrap();
        std::fs::write(cache_dir.join(&b), vec![2u8; BLOCK as usize]).unwrap();

        {
            let mut s = c.shared.state.lock().unwrap();
            s.have.insert(a.clone(), (BLOCK, false));
            s.order.push_back(a.clone());
            s.have.insert(b.clone(), (BLOCK, false));
            s.order.push_back(b.clone());
            s.bytes = 2 * BLOCK;
        }

        // Disk hit on `a` sets its Clock reference bit to true.
        let hit = get_v2(&c.shared, 1, 0, &a, BLOCK).unwrap();
        assert!(!hit.is_ram());
        assert_eq!(hit.as_slice().len(), BLOCK as usize);
        assert!(c.shared.state.lock().unwrap().have.get(&a).unwrap().1);

        // Writing `d` pushes total bytes to 3 * BLOCK > cap (2 * BLOCK).
        // `a` gets a second chance (referenced -> false), so cold `b` is evicted instead.
        write_block_v2(&c.shared, &d, &Arc::new(vec![3u8; BLOCK as usize]));

        let s = c.shared.state.lock().unwrap();
        assert!(s.have.contains_key(&a));
        assert!(!s.have.get(&a).unwrap().1);
        assert!(!s.have.contains_key(&b));
        assert!(s.have.contains_key(&d));
        assert_eq!(s.bytes, 2 * BLOCK);
        drop(s);
        assert!(!cache_dir.join(&b).exists());
        assert!(cache_dir.join(&a).exists());
        assert!(cache_dir.join(&d).exists());
    }

    #[test]
    fn v2_coalesces_contiguous_misses_and_stops_at_cached_block() {
        let tmp = TempDir::new("coalesce");
        let cache_dir = tmp.0.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let (file, expected) = make_source_file(&tmp.0, 6 * BLOCK);
        let (c, _rxs) = Cache::new_for_test_paused(cache_dir, 32 * BLOCK);
        let key = 0xabcd_0000_0000_0001;

        // Pre-cache block 2 in `pending` so coalescing must stop before block 2.
        let name2 = block_name(key, 2);
        let blk2 = Arc::new(expected[2 * BLOCK as usize..3 * BLOCK as usize].to_vec());
        c.shared.state.lock().unwrap().pending.insert(name2, blk2);

        let mut out = vec![0u8; (5 * BLOCK) as usize];
        c.read(key, expected.len() as u64, &file, 0, &mut out).unwrap().unwrap();
        assert_eq!(&out[..], &expected[..5 * BLOCK as usize]);

        // Blocks 0+1 coalesced (1 syscall), block 2 hit from pending RAM, blocks 3+4 coalesced (1 syscall).
        assert_eq!(c.shared.stats.hits.load(Relaxed), 1);
        assert_eq!(c.shared.stats.ram_hits.load(Relaxed), 1);
        assert_eq!(c.shared.stats.misses.load(Relaxed), 4);
        assert_eq!(c.shared.stats.coalesced_reads.load(Relaxed), 2);
        assert_eq!(c.shared.stats.readahead_blocks.load(Relaxed), 0);
    }

    #[test]
    fn v2_sequential_readahead_triggers_only_on_consecutive_misses_and_respects_eof() {
        let tmp = TempDir::new("readahead");
        let cache_dir = tmp.0.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let file_size = 7 * BLOCK + 123;
        let (file, expected) = make_source_file(&tmp.0, file_size);
        let (c, _rxs) = Cache::new_for_test_paused(cache_dir, 32 * BLOCK);
        // Use key = 0 to also verify empty tracker slots never false-match `(0, 0)`.
        let key = 0;

        // 1. First miss at block 0: no read-ahead.
        let mut b0 = vec![0u8; BLOCK as usize];
        c.read(key, file_size, &file, 0, &mut b0).unwrap().unwrap();
        assert_eq!(&b0[..], &expected[..BLOCK as usize]);
        assert_eq!(c.shared.stats.misses.load(Relaxed), 1);
        assert_eq!(c.shared.stats.readahead_blocks.load(Relaxed), 0);

        // 2. Consecutive miss at block 1: triggers READAHEAD_BLOCKS (4) -> reads blocks 1..=5.
        let mut b1 = vec![0u8; BLOCK as usize];
        c.read(key, file_size, &file, BLOCK, &mut b1).unwrap().unwrap();
        assert_eq!(&b1[..], &expected[BLOCK as usize..2 * BLOCK as usize]);
        assert_eq!(c.shared.stats.misses.load(Relaxed), 1 + 1 + READAHEAD_BLOCKS as u64);
        assert_eq!(c.shared.stats.readahead_blocks.load(Relaxed), READAHEAD_BLOCKS as u64);
        assert_eq!(c.shared.stats.coalesced_reads.load(Relaxed), 1);

        // Blocks 2..=5 are now RAM hits in `pending`.
        for blk in 2..=5u64 {
            let mut bx = vec![0u8; BLOCK as usize];
            c.read(key, file_size, &file, blk * BLOCK, &mut bx).unwrap().unwrap();
            assert_eq!(&bx[..], &expected[(blk * BLOCK) as usize..((blk + 1) * BLOCK) as usize]);
        }
        assert_eq!(c.shared.stats.ram_hits.load(Relaxed), 4);

        // 3. Consecutive miss at block 6: only block 7 (123 bytes) remains before EOF `size`.
        let mut b6 = vec![0u8; BLOCK as usize];
        c.read(key, file_size, &file, 6 * BLOCK, &mut b6).unwrap().unwrap();
        assert_eq!(&b6[..], &expected[(6 * BLOCK) as usize..(7 * BLOCK) as usize]);
        assert_eq!(c.shared.stats.readahead_blocks.load(Relaxed), READAHEAD_BLOCKS as u64 + 1);

        // Final short EOF block (block 7) is served from `pending` RAM with exact 123-byte length.
        let mut b7 = vec![0u8; 123];
        c.read(key, file_size, &file, 7 * BLOCK, &mut b7).unwrap().unwrap();
        assert_eq!(&b7[..], &expected[(7 * BLOCK) as usize..file_size as usize]);
        assert_eq!(c.shared.stats.ram_hits.load(Relaxed), 5);
    }

    #[test]
    fn parse_readahead_blocks_parses_clamps_and_defaults() {
        assert_eq!(parse_readahead_blocks(None), 4);
        assert_eq!(parse_readahead_blocks(Some("0")), 0);
        assert_eq!(parse_readahead_blocks(Some("2")), 2);
        assert_eq!(parse_readahead_blocks(Some("99")), MAX_COALESCE_BLOCKS);
        assert_eq!(parse_readahead_blocks(Some("bad")), 4);
    }

    #[test]
    fn parse_hdd_serial_is_strictly_opt_in() {
        if std::env::var_os("LARP_READ_CACHE_HDD_SERIAL").is_none() {
            assert!(!hdd_serial_enabled());
        }
        assert!(!parse_hdd_serial(None));
        assert!(!parse_hdd_serial(Some("0")));
        assert!(!parse_hdd_serial(Some("")));
        assert!(!parse_hdd_serial(Some("true")));
        assert!(parse_hdd_serial(Some("1")));
    }

    #[test]
    fn open_with_config_respects_readahead_blocks_override() {
        for (ra, expected_ra, expected_misses_after_two) in [(0usize, 0u64, 2u64), (2usize, 2u64, 4u64)] {
            let tmp = TempDir::new(if ra == 0 { "ra-zero" } else { "ra-two" });
            let cache_dir = tmp.0.join("cache");
            let file_size = 6 * BLOCK;
            let (file, expected) = make_source_file(&tmp.0, file_size);
            let c = open_with_config(cache_dir, 32 * BLOCK, true, false, ra, 0).unwrap();
            let key = 0x5555_0000_0000_0001 + ra as u64;

            let mut b0 = vec![0u8; BLOCK as usize];
            c.read(key, file_size, &file, 0, &mut b0).unwrap().unwrap();
            assert_eq!(&b0[..], &expected[..BLOCK as usize]);
            assert_eq!(c.shared.stats.misses.load(Relaxed), 1);
            assert_eq!(c.shared.stats.readahead_blocks.load(Relaxed), 0);

            let mut b1 = vec![0u8; BLOCK as usize];
            c.read(key, file_size, &file, BLOCK, &mut b1).unwrap().unwrap();
            assert_eq!(&b1[..], &expected[BLOCK as usize..2 * BLOCK as usize]);
            assert_eq!(c.shared.stats.readahead_blocks.load(Relaxed), expected_ra);
            assert_eq!(c.shared.stats.misses.load(Relaxed), expected_misses_after_two);
        }
    }

    #[test]
    fn pack_and_ram_mb_flags_are_strictly_opt_in() {
        if std::env::var_os("LARP_READ_CACHE_PACK").is_none() {
            assert!(!pack_enabled());
        }
        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no"), Some("2")] {
            assert!(!parse_pack_flag(off), "{off:?}");
        }
        for on in [Some("1"), Some(" 1 "), Some("true"), Some("ON"), Some("yes")] {
            assert!(parse_pack_flag(on), "{on:?}");
        }

        if std::env::var_os("LARP_READ_CACHE_RAM_MB").is_none() {
            assert_eq!(ram_cache_bytes(), 0);
        }
        for off in [None, Some(""), Some("0"), Some("-4"), Some("abc")] {
            assert_eq!(parse_ram_cache_bytes(off), 0, "{off:?}");
        }
        assert_eq!(parse_ram_cache_bytes(Some("1")), 1 << 20);
        assert_eq!(parse_ram_cache_bytes(Some(" 128 ")), 128 << 20);
        assert_eq!(parse_ram_cache_bytes(Some("1024")), 1024 << 20);
        assert_eq!(parse_ram_cache_bytes(Some("4096")), 1024 << 20);
    }

    #[test]
    fn ram_hot_cache_clock_lru_respects_exact_byte_cap() {
        let mut ram = RamHotCache::new(2 * BLOCK);
        let b1 = Arc::new(vec![1u8; BLOCK as usize]);
        let b2 = Arc::new(vec![2u8; BLOCK as usize]);
        let b3 = Arc::new(vec![3u8; BLOCK as usize]);

        ram.insert((1, 0), b1);
        ram.insert((1, 1), b2);
        assert_eq!(ram.bytes(), 2 * BLOCK);

        // Touch (1, 0) so Clock gives it a second chance and evicts cold (1, 1).
        assert_eq!(ram.get((1, 0), BLOCK).unwrap()[0], 1);
        ram.insert((1, 2), b3);
        assert_eq!(ram.bytes(), 2 * BLOCK);
        assert!(ram.contains((1, 0)));
        assert!(!ram.contains((1, 1)));
        assert!(ram.contains((1, 2)));

        // Disabled cache (cap = 0) stays empty.
        let mut off = RamHotCache::new(0);
        off.insert((1, 0), Arc::new(vec![9u8; BLOCK as usize]));
        assert_eq!(off.bytes(), 0);
        assert!(off.get((1, 0), BLOCK).is_none());
    }

    #[test]
    fn v2_ram_hot_cache_promotes_disk_hits_and_skips_speculative_readahead() {
        let tmp = TempDir::new("v2-ram");
        let cache_dir = tmp.0.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let size = 7 * BLOCK;
        let (file, expected) = make_source_file(&tmp.0, size);
        let (c, rxs) = Cache::new_for_test_paused_with_ram(cache_dir.clone(), 32 * BLOCK, 2 * BLOCK);
        let key = 0x7777_8888;

        // Miss block 0 (requested -> enters RAM) and block 1 (sequential -> readahead 2..=5 skips RAM).
        let mut b0 = vec![0u8; BLOCK as usize];
        c.read(key, size, &file, 0, &mut b0).unwrap().unwrap();
        let mut b1 = vec![0u8; BLOCK as usize];
        c.read(key, size, &file, BLOCK, &mut b1).unwrap().unwrap();

        // Drain queued blocks to disk so `pending` is empty.
        for rx in &rxs {
            while let Ok((name, bytes)) = rx.try_recv() {
                write_block_v2(&c.shared, &name, &bytes);
            }
        }
        {
            let s = c.shared.state.lock().unwrap();
            assert!(s.pending.is_empty());
            assert_eq!(s.ram.bytes(), 2 * BLOCK);
            assert!(s.ram.contains((key, 0)));
            assert!(s.ram.contains((key, 1)));
            assert!(!s.ram.contains((key, 2)));
        }

        // Remove block 0's `.blk` file to prove block 0 is served from RAM with zero disk syscalls.
        std::fs::remove_file(cache_dir.join(block_name(key, 0))).unwrap();
        let mut out0 = vec![0u8; BLOCK as usize];
        c.read(key, size, &file, 0, &mut out0).unwrap().unwrap();
        assert_eq!(&out0[..], &expected[..BLOCK as usize]);
        assert_eq!(c.shared.stats.ram_hits.load(Relaxed), 1);

        // Disk hit on block 2 promotes block 2 into RAM while keeping bytes <= 2 * BLOCK.
        let mut out2 = vec![0u8; BLOCK as usize];
        c.read(key, size, &file, 2 * BLOCK, &mut out2).unwrap().unwrap();
        assert_eq!(&out2[..], &expected[2 * BLOCK as usize..3 * BLOCK as usize]);
        {
            let s = c.shared.state.lock().unwrap();
            assert!(s.ram.bytes() <= 2 * BLOCK);
            assert!(s.ram.contains((key, 2)));
        }
        assert!(c.is_cached(key, size, 0, (3 * BLOCK) as usize));
        assert!(!c.is_cached(key, size, 6 * BLOCK, BLOCK as usize));
    }
}
