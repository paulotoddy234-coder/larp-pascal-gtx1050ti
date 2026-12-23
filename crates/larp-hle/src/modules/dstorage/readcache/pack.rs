//! Single-file packed block container (`pack.bin` + `index.bin`) with S3-FIFO
//! scan-resistant eviction (`LARP_READ_CACHE_PACK=1`, opt-in, OFF by default).
//!
//! Eliminates NTFS per-block file creation/lookup/rename/delete overhead and
//! `String` key allocations while guaranteeing torn-read safety (per-slot
//! reader reference counts) and crash safety (CRC-32 on both `index.bin` and
//! every stored block payload).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::Write as _;
use std::os::windows::fs::{FileExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::mpsc::{RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::{
    BLOCK, EMPTY_NEXT_BLOCK, MAX_COALESCE_BLOCKS, RamHotCache, lower_writer_thread_priority,
    read_exact_at, read_source_raw,
};

const PACK_FILE: &str = "pack.bin";
const INDEX_FILE: &str = "index.bin";
const INDEX_TMP_FILE: &str = "index.bin.tmp";

const PACK_MAGIC: &[u8; 16] = b"LARPRCP3\0\0\0\0\0\0\0\0";
const INDEX_MAGIC: &[u8; 16] = b"LARPRCI3\0\0\0\0\0\0\0\0";
const FORMAT_VERSION: u32 = 1;
const PACK_HEADER_SIZE: u64 = 64;
const INDEX_HEADER_SIZE: usize = 64;
const INDEX_RECORD_SIZE: usize = 32;
const INDEX_TRAILER_SIZE: usize = 4;

const MIN_SLOTS: u64 = 64;
/// Bounded transient RAM queue (512 * 64 KiB <= 32 MiB); drops on full.
const PACK_QUEUE_CAP: usize = 512;
/// Up to 4 pooled SSD reader handles for concurrent dstorage workers.
const MAX_READER_HANDLES: usize = 4;
/// Flush `index.bin` atomically every 512 written blocks or 15 seconds while dirty.
const FLUSH_WRITE_INTERVAL: u64 = 512;
const FLUSH_TIME_INTERVAL: Duration = Duration::from_secs(15);
/// Maximum consecutive already-cached blocks bridged during a batch-hinted miss read.
const MAX_HINT_CACHED_GAP: usize = 2;

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;

type BlockKey = (u64, u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Probation = 0,
    Main = 1,
}

#[derive(Clone, Copy, Debug)]
struct SlotEntry {
    slot: u32,
    len: u32,
    crc32: u32,
    tier: Tier,
    freq: u8,
    epoch: u32,
}

#[derive(Clone, Copy, Debug)]
struct QueueNode {
    key: BlockKey,
    slot: u32,
    epoch: u32,
}

enum WriteMsg {
    Block {
        key: u64,
        block: u64,
        bytes: Arc<Vec<u8>>,
        from_readahead: bool,
    },
    #[cfg(test)]
    Flush(SyncSender<()>),
}

#[derive(Default)]
struct PackStats {
    hits: AtomicU64,
    ram_hits: AtomicU64,
    pack_hits: AtomicU64,
    hit_bytes: AtomicU64,
    misses: AtomicU64,
    miss_bytes: AtomicU64,
    coalesced_reads: AtomicU64,
    readahead_blocks: AtomicU64,
    promotions: AtomicU64,
    ghost_hits: AtomicU64,
    crc_errors: AtomicU64,
    dropped: AtomicU64,
}

struct ReaderPool {
    path: PathBuf,
    handles: Mutex<Vec<std::fs::File>>,
}

impl ReaderPool {
    fn new(path: PathBuf) -> Self {
        let mut handles = Vec::with_capacity(MAX_READER_HANDLES);
        for _ in 0..MAX_READER_HANDLES {
            match open_reader(&path) {
                Ok(f) => handles.push(f),
                Err(_) => break,
            }
        }
        Self {
            path,
            handles: Mutex::new(handles),
        }
    }

    fn pooled_count(&self) -> usize {
        self.handles.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn acquire(&self) -> std::io::Result<PooledReader<'_>> {
        let cached = self.handles.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let file = match cached {
            Some(f) => f,
            None => open_reader(&self.path)?,
        };
        Ok(PooledReader {
            pool: self,
            file: Some(file),
        })
    }
}

struct PooledReader<'a> {
    pool: &'a ReaderPool,
    file: Option<std::fs::File>,
}

impl PooledReader<'_> {
    fn file(&self) -> &std::fs::File {
        self.file.as_ref().expect("reader handle present until drop")
    }
}

impl Drop for PooledReader<'_> {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            let mut handles = self.pool.handles.lock().unwrap_or_else(|e| e.into_inner());
            if handles.len() < MAX_READER_HANDLES {
                handles.push(file);
            }
        }
    }
}

struct SlotReadGuard<'a> {
    readers: &'a [AtomicU32],
    slot: u32,
}

impl Drop for SlotReadGuard<'_> {
    fn drop(&mut self) {
        self.readers[self.slot as usize].fetch_sub(1, Release);
    }
}

struct PackState {
    slot_count: u32,
    probation_cap: usize,
    main_cap: usize,
    index: HashMap<BlockKey, SlotEntry>,
    probation: VecDeque<QueueNode>,
    main: VecDeque<QueueNode>,
    probation_live: usize,
    main_live: usize,
    ghost_order: VecDeque<BlockKey>,
    ghost_set: HashSet<BlockKey>,
    free_slots: VecDeque<u32>,
    next_free_slot: u32,
    next_epoch: u32,
    /// In-flight blocks queued for disk write: `(bytes, hit_count_while_pending)`.
    pending: HashMap<BlockKey, (Arc<Vec<u8>>, u8)>,
    ram: RamHotCache,
    bytes: u64,
    dirty: bool,
    writes_since_flush: u64,
}

struct WrittenBlock {
    key: BlockKey,
    slot: u32,
    len: u32,
    crc32: u32,
    from_readahead: bool,
    was_ghost: bool,
    pending_hits: u8,
}

impl PackState {
    fn new(slot_count: u32, ram_cap: u64) -> Self {
        let probation_cap = ((slot_count as usize) * 15 / 100).max(8);
        let main_cap = (slot_count as usize).saturating_sub(probation_cap).max(8);
        Self {
            slot_count,
            probation_cap,
            main_cap,
            index: HashMap::new(),
            probation: VecDeque::new(),
            main: VecDeque::new(),
            probation_live: 0,
            main_live: 0,
            ghost_order: VecDeque::new(),
            ghost_set: HashSet::new(),
            free_slots: VecDeque::new(),
            next_free_slot: 0,
            next_epoch: 1,
            pending: HashMap::new(),
            ram: RamHotCache::new(ram_cap),
            bytes: 0,
            dirty: false,
            writes_since_flush: 0,
        }
    }

    fn has_block(&self, bk: BlockKey) -> bool {
        self.pending.contains_key(&bk) || self.ram.contains(bk) || self.index.contains_key(&bk)
    }

    fn has_disk_or_pending(&self, bk: BlockKey) -> bool {
        self.pending.contains_key(&bk) || self.index.contains_key(&bk)
    }

    fn ghost_insert(&mut self, key: BlockKey) {
        if self.ghost_set.insert(key) {
            self.ghost_order.push_back(key);
            while self.ghost_set.len() > self.probation_cap {
                let Some(old) = self.ghost_order.pop_front() else {
                    break;
                };
                self.ghost_set.remove(&old);
            }
            if self.ghost_order.len() > self.probation_cap.saturating_mul(2) {
                self.ghost_order.retain(|k| self.ghost_set.contains(k));
            }
        }
    }

    fn ghost_take(&mut self, key: BlockKey) -> bool {
        self.ghost_set.remove(&key)
    }

    fn alloc_free_slot(&mut self, slot_readers: &[AtomicU32]) -> Option<u32> {
        let tries = self.free_slots.len();
        for _ in 0..tries {
            let Some(slot) = self.free_slots.pop_front() else {
                break;
            };
            if slot_readers[slot as usize].load(Acquire) == 0 {
                return Some(slot);
            }
            self.free_slots.push_back(slot);
        }
        if self.next_free_slot < self.slot_count {
            let slot = self.next_free_slot;
            self.next_free_slot += 1;
            return Some(slot);
        }
        None
    }

    /// Selects and removes a victim from `index` via S3-FIFO, skipping any slot
    /// with an active reader (`slot_readers[slot] != 0`) so a live reader is
    /// never overwritten.
    fn evict_one(&mut self, slot_readers: &[AtomicU32], stats: &PackStats) -> Option<u32> {
        let max_steps = (self.probation.len() + self.main.len())
            .saturating_mul(4)
            .saturating_add(16);
        let mut steps = 0usize;
        let mut probation_pinned = 0usize;
        let mut main_pinned = 0usize;

        while steps < max_steps {
            steps += 1;
            let probation_ready = !self.probation.is_empty() && probation_pinned < self.probation.len();
            let main_ready = !self.main.is_empty() && main_pinned < self.main.len();
            if !probation_ready && !main_ready {
                break;
            }
            let prefer_probation = self.probation_live > self.probation_cap || self.main_live == 0;
            let pick_probation = if prefer_probation {
                probation_ready
            } else {
                !main_ready && probation_ready
            };

            if pick_probation {
                let Some(node) = self.probation.pop_front() else {
                    continue;
                };
                let Some(entry) = self.index.get(&node.key).copied() else {
                    continue;
                };
                if entry.slot != node.slot || entry.epoch != node.epoch || entry.tier != Tier::Probation {
                    continue;
                }
                if entry.freq > 0 {
                    // Promote in-place to Main Protected (zero disk copy).
                    if let Some(e) = self.index.get_mut(&node.key) {
                        e.freq = 0;
                        e.tier = Tier::Main;
                    }
                    self.probation_live = self.probation_live.saturating_sub(1);
                    self.main_live += 1;
                    self.main.push_back(node);
                    self.dirty = true;
                    stats.promotions.fetch_add(1, Relaxed);
                    continue;
                }
                if slot_readers[node.slot as usize].load(Acquire) != 0 {
                    self.probation.push_back(node);
                    probation_pinned += 1;
                    continue;
                }
                self.index.remove(&node.key);
                self.probation_live = self.probation_live.saturating_sub(1);
                self.bytes = self.bytes.saturating_sub(u64::from(entry.len));
                self.ghost_insert(node.key);
                self.dirty = true;
                return Some(node.slot);
            } else {
                let Some(node) = self.main.pop_front() else {
                    continue;
                };
                let Some(entry) = self.index.get(&node.key).copied() else {
                    continue;
                };
                if entry.slot != node.slot || entry.epoch != node.epoch || entry.tier != Tier::Main {
                    continue;
                }
                if entry.freq > 0 {
                    if let Some(e) = self.index.get_mut(&node.key) {
                        e.freq -= 1;
                    }
                    self.main.push_back(node);
                    continue;
                }
                if slot_readers[node.slot as usize].load(Acquire) != 0 {
                    self.main.push_back(node);
                    main_pinned += 1;
                    continue;
                }
                self.index.remove(&node.key);
                self.main_live = self.main_live.saturating_sub(1);
                self.bytes = self.bytes.saturating_sub(u64::from(entry.len));
                self.dirty = true;
                return Some(node.slot);
            }
        }
        None
    }

    fn remove_entry_on_error(&mut self, bk: BlockKey, slot: u32, epoch: u32) {
        if let Some(&entry) = self.index.get(&bk)
            && entry.slot == slot
            && entry.epoch == epoch
        {
            self.index.remove(&bk);
            match entry.tier {
                Tier::Probation => self.probation_live = self.probation_live.saturating_sub(1),
                Tier::Main => self.main_live = self.main_live.saturating_sub(1),
            }
            self.bytes = self.bytes.saturating_sub(u64::from(entry.len));
            self.free_slots.push_back(slot);
            self.dirty = true;
        }
        self.ram.remove(bk);
    }

    fn insert_written(&mut self, block: WrittenBlock, stats: &PackStats) {
        let ghost_hit = block.was_ghost
            || ((!block.from_readahead || block.pending_hits > 0) && self.ghost_take(block.key));
        let (tier, init_freq) = if ghost_hit {
            stats.ghost_hits.fetch_add(1, Relaxed);
            (Tier::Main, 0u8)
        } else {
            // Unhit blocks (including speculative readahead) enter Probation with freq = 0.
            (Tier::Probation, block.pending_hits.min(3))
        };
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        let entry = SlotEntry {
            slot: block.slot,
            len: block.len,
            crc32: block.crc32,
            tier,
            freq: init_freq,
            epoch,
        };
        let node = QueueNode {
            key: block.key,
            slot: block.slot,
            epoch,
        };
        self.index.insert(block.key, entry);
        match tier {
            Tier::Probation => {
                self.probation.push_back(node);
                self.probation_live += 1;
            }
            Tier::Main => {
                self.main.push_back(node);
                self.main_live += 1;
            }
        }
        self.bytes += u64::from(block.len);
        self.dirty = true;
        self.writes_since_flush += 1;
    }

    fn snapshot_records(&mut self) -> Vec<IndexRecord> {
        let mut records = Vec::with_capacity(self.index.len());
        let mut push_queue = |queue: &VecDeque<QueueNode>, expected_tier: Tier| {
            for &node in queue {
                let Some(&entry) = self.index.get(&node.key) else {
                    continue;
                };
                if entry.slot != node.slot || entry.epoch != node.epoch || entry.tier != expected_tier {
                    continue;
                }
                records.push(IndexRecord {
                    file_key: node.key.0,
                    block_idx: node.key.1,
                    slot: entry.slot,
                    len: entry.len,
                    crc32: entry.crc32,
                    flags: encode_flags(entry.tier, entry.freq),
                });
            }
        };
        push_queue(&self.probation, Tier::Probation);
        push_queue(&self.main, Tier::Main);
        debug_assert_eq!(records.len(), self.index.len());
        self.dirty = false;
        self.writes_since_flush = 0;
        records
    }
}

#[derive(Clone, Copy)]
struct IndexRecord {
    file_key: u64,
    block_idx: u64,
    slot: u32,
    len: u32,
    crc32: u32,
    flags: u32,
}

struct PackShared {
    dir: PathBuf,
    slot_count: u32,
    hdd_serial: bool,
    readahead_blocks: usize,
    ram_cap: u64,
    readers: ReaderPool,
    slot_readers: Box<[AtomicU32]>,
    state: Mutex<PackState>,
    /// 8-slot MRU tracker of `(key, next_expected_block)` for sequential read-ahead.
    /// Strictly disjoint from `state` (never lock both at the same time).
    recent: Mutex<[(u64, u64); 8]>,
    stats: PackStats,
}

pub(super) struct PackCache {
    shared: Arc<PackShared>,
    tx: Option<SyncSender<WriteMsg>>,
    writer: Option<JoinHandle<()>>,
}

impl Drop for PackCache {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.writer.take() {
            let _ = handle.join();
        }
    }
}

enum PackHit {
    Ram(Arc<Vec<u8>>),
    Pack(Vec<u8>),
    PackShared(Arc<Vec<u8>>),
}

impl PackHit {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Ram(b) | Self::PackShared(b) => b.as_slice(),
            Self::Pack(b) => b.as_slice(),
        }
    }

    fn is_ram(&self) -> bool {
        matches!(self, Self::Ram(_))
    }
}

fn slot_count_for_cap(cap: u64) -> u32 {
    (cap / BLOCK).max(MIN_SLOTS).min(u64::from(u32::MAX)) as u32
}

fn slot_offset(slot: u32) -> u64 {
    PACK_HEADER_SIZE + u64::from(slot) * BLOCK
}

fn encode_flags(tier: Tier, freq: u8) -> u32 {
    (tier as u32) | (u32::from(freq.min(3)) << 1)
}

fn decode_flags(flags: u32) -> (Tier, u8) {
    let tier = if flags & 1 != 0 { Tier::Main } else { Tier::Probation };
    let freq = ((flags >> 1) & 3) as u8;
    (tier, freq)
}

fn encode_pack_header(slot_count: u32) -> [u8; PACK_HEADER_SIZE as usize] {
    let mut hdr = [0u8; PACK_HEADER_SIZE as usize];
    hdr[0..16].copy_from_slice(PACK_MAGIC);
    hdr[16..20].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    hdr[20..24].copy_from_slice(&(BLOCK as u32).to_le_bytes());
    hdr[24..28].copy_from_slice(&slot_count.to_le_bytes());
    hdr
}

fn valid_pack_header(hdr: &[u8; PACK_HEADER_SIZE as usize], expected_slots: u32) -> bool {
    let version = u32::from_le_bytes(hdr[16..20].try_into().unwrap_or_default());
    let block_size = u32::from_le_bytes(hdr[20..24].try_into().unwrap_or_default());
    let slot_count = u32::from_le_bytes(hdr[24..28].try_into().unwrap_or_default());
    &hdr[0..16] == PACK_MAGIC
        && version == FORMAT_VERSION
        && block_size == BLOCK as u32
        && slot_count == expected_slots
}

fn encode_index(slot_count: u32, records: &[IndexRecord], out: &mut Vec<u8>) {
    let entry_count = records.len() as u32;
    let total = INDEX_HEADER_SIZE + records.len() * INDEX_RECORD_SIZE + INDEX_TRAILER_SIZE;
    out.clear();
    out.reserve(total);

    let mut hdr = [0u8; INDEX_HEADER_SIZE];
    hdr[0..16].copy_from_slice(INDEX_MAGIC);
    hdr[16..20].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    hdr[20..24].copy_from_slice(&(BLOCK as u32).to_le_bytes());
    hdr[24..28].copy_from_slice(&slot_count.to_le_bytes());
    hdr[28..32].copy_from_slice(&entry_count.to_le_bytes());
    let hdr_crc = zlib_rs::crc32::crc32(0, &hdr[..60]);
    hdr[60..64].copy_from_slice(&hdr_crc.to_le_bytes());
    out.extend_from_slice(&hdr);

    let payload_start = out.len();
    for rec in records {
        out.extend_from_slice(&rec.file_key.to_le_bytes());
        out.extend_from_slice(&rec.block_idx.to_le_bytes());
        out.extend_from_slice(&rec.slot.to_le_bytes());
        out.extend_from_slice(&rec.len.to_le_bytes());
        out.extend_from_slice(&rec.crc32.to_le_bytes());
        out.extend_from_slice(&rec.flags.to_le_bytes());
    }
    let payload_crc = zlib_rs::crc32::crc32(0, &out[payload_start..]);
    out.extend_from_slice(&payload_crc.to_le_bytes());
}

fn load_index(
    index_path: &Path,
    expected_slots: u32,
    pack_len: u64,
    ram_cap: u64,
) -> Option<PackState> {
    let raw = std::fs::read(index_path).ok()?;
    if raw.len() < INDEX_HEADER_SIZE + INDEX_TRAILER_SIZE {
        return None;
    }
    if &raw[0..16] != INDEX_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(raw[16..20].try_into().ok()?);
    let block_size = u32::from_le_bytes(raw[20..24].try_into().ok()?);
    let slot_count = u32::from_le_bytes(raw[24..28].try_into().ok()?);
    let entry_count = u32::from_le_bytes(raw[28..32].try_into().ok()?);
    let stored_hdr_crc = u32::from_le_bytes(raw[60..64].try_into().ok()?);
    if version != FORMAT_VERSION
        || block_size != BLOCK as u32
        || slot_count != expected_slots
        || entry_count > expected_slots
    {
        return None;
    }
    if zlib_rs::crc32::crc32(0, &raw[..60]) != stored_hdr_crc {
        return None;
    }
    let payload_len = (entry_count as usize).checked_mul(INDEX_RECORD_SIZE)?;
    if raw.len() != INDEX_HEADER_SIZE + payload_len + INDEX_TRAILER_SIZE {
        return None;
    }
    let payload = &raw[INDEX_HEADER_SIZE..INDEX_HEADER_SIZE + payload_len];
    let stored_payload_crc = u32::from_le_bytes(
        raw[INDEX_HEADER_SIZE + payload_len..INDEX_HEADER_SIZE + payload_len + INDEX_TRAILER_SIZE]
            .try_into()
            .ok()?,
    );
    if zlib_rs::crc32::crc32(0, payload) != stored_payload_crc {
        return None;
    }

    let mut state = PackState::new(expected_slots, ram_cap);
    state.index.reserve(entry_count as usize);
    let mut used = vec![false; expected_slots as usize];
    let mut max_used_plus_one = 0u32;

    for chunk in payload.chunks_exact(INDEX_RECORD_SIZE) {
        let file_key = u64::from_le_bytes(chunk[0..8].try_into().unwrap_or_default());
        let block_idx = u64::from_le_bytes(chunk[8..16].try_into().unwrap_or_default());
        let slot = u32::from_le_bytes(chunk[16..20].try_into().unwrap_or_default());
        let len = u32::from_le_bytes(chunk[20..24].try_into().unwrap_or_default());
        let crc32 = u32::from_le_bytes(chunk[24..28].try_into().unwrap_or_default());
        let flags = u32::from_le_bytes(chunk[28..32].try_into().unwrap_or_default());

        let bk = (file_key, block_idx);
        if slot >= expected_slots
            || len == 0
            || u64::from(len) > BLOCK
            || used[slot as usize]
            || state.index.contains_key(&bk)
            || slot_offset(slot).saturating_add(u64::from(len)) > pack_len
        {
            state.dirty = true;
            continue;
        }
        let (tier, freq) = decode_flags(flags);
        let epoch = state.next_epoch;
        state.next_epoch = state.next_epoch.wrapping_add(1).max(1);
        let entry = SlotEntry {
            slot,
            len,
            crc32,
            tier,
            freq,
            epoch,
        };
        let node = QueueNode { key: bk, slot, epoch };
        state.index.insert(bk, entry);
        match tier {
            Tier::Probation => {
                state.probation.push_back(node);
                state.probation_live += 1;
            }
            Tier::Main => {
                state.main.push_back(node);
                state.main_live += 1;
            }
        }
        used[slot as usize] = true;
        max_used_plus_one = max_used_plus_one.max(slot + 1);
        state.bytes += u64::from(len);
    }

    state.next_free_slot = max_used_plus_one;
    for s in 0..max_used_plus_one {
        if !used[s as usize] {
            state.free_slots.push_back(s);
        }
    }
    Some(state)
}

fn open_writer(path: &Path) -> std::io::Result<std::fs::File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .open(path)
}

fn open_reader(path: &Path) -> std::io::Result<std::fs::File> {
    OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .open(path)
}

fn write_all_at(file: &std::fs::File, mut at: u64, mut bytes: &[u8]) -> std::io::Result<()> {
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                at += n as u64;
                bytes = &bytes[n..];
            }
        }
    }
    Ok(())
}

fn init_empty_pack(pack_file: &std::fs::File, slot_count: u32, index_path: &Path) -> std::io::Result<()> {
    let hdr = encode_pack_header(slot_count);
    pack_file.set_len(0)?;
    write_all_at(pack_file, 0, &hdr)?;
    let _ = std::fs::remove_file(index_path);
    Ok(())
}

fn flush_index_atomic(shared: &PackShared, buf: &mut Vec<u8>) {
    let records = {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if !s.dirty {
            return;
        }
        s.snapshot_records()
    };
    encode_index(shared.slot_count, &records, buf);
    let tmp = shared.dir.join(INDEX_TMP_FILE);
    let dst = shared.dir.join(INDEX_FILE);
    let res = std::fs::File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(buf)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, &dst));
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        tracing::debug!(dir = %shared.dir.display(), %e, "read cache pack: index flush failed; will retry");
        shared.state.lock().unwrap_or_else(|e| e.into_inner()).dirty = true;
    }
}

fn write_one_block(
    shared: &PackShared,
    pack_file: &std::fs::File,
    key: u64,
    block: u64,
    bytes: &Arc<Vec<u8>>,
    from_readahead: bool,
) {
    let bk = (key, block);
    if bytes.is_empty() || bytes.len() > BLOCK as usize {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.pending.get(&bk).is_some_and(|(p, _)| Arc::ptr_eq(p, bytes)) {
            s.pending.remove(&bk);
        }
        return;
    }
    // Compute CRC-32 outside the state lock.
    let crc = zlib_rs::crc32::crc32(0, bytes.as_slice());

    // Phase 1: check ghost membership BEFORE eviction (so eviction's own ghost
    // insertion cannot push `bk` out of the ghost set), then allocate a free
    // slot or evict a cold unpinned slot under lock.
    let (slot, was_ghost) = {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.index.contains_key(&bk) {
            if s.pending.get(&bk).is_some_and(|(p, _)| Arc::ptr_eq(p, bytes)) {
                s.pending.remove(&bk);
            }
            return;
        }
        let early_hits = s
            .pending
            .get(&bk)
            .filter(|(p, _)| Arc::ptr_eq(p, bytes))
            .map_or(0, |(_, h)| *h);
        let was_ghost = (!from_readahead || early_hits > 0) && s.ghost_take(bk);
        let chosen = s
            .alloc_free_slot(&shared.slot_readers)
            .or_else(|| s.evict_one(&shared.slot_readers, &shared.stats));
        let Some(slot) = chosen else {
            // Every slot is currently pinned by active readers: drop cleanly.
            if s.pending.get(&bk).is_some_and(|(p, _)| Arc::ptr_eq(p, bytes)) {
                s.pending.remove(&bk);
            }
            shared.stats.dropped.fetch_add(1, Relaxed);
            return;
        };
        (slot, was_ghost)
    };

    // Phase 2: write payload to `pack.bin` outside the state lock while `bk`
    // remains servable from `pending`.
    if let Err(e) = write_all_at(pack_file, slot_offset(slot), bytes.as_slice()) {
        tracing::debug!(slot, %e, "read cache pack: block write failed");
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.pending.get(&bk).is_some_and(|(p, _)| Arc::ptr_eq(p, bytes)) {
            s.pending.remove(&bk);
        }
        s.free_slots.push_back(slot);
        shared.stats.dropped.fetch_add(1, Relaxed);
        return;
    }

    // Phase 3: remove from `pending` and publish into `index` + S3-FIFO queues.
    let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    let pending_hits = if s.pending.get(&bk).is_some_and(|(p, _)| Arc::ptr_eq(p, bytes)) {
        s.pending.remove(&bk).map_or(0, |(_, hits)| hits)
    } else {
        0
    };
    if s.index.contains_key(&bk) {
        s.free_slots.push_back(slot);
        return;
    }
    s.insert_written(
        WrittenBlock {
            key: bk,
            slot,
            len: bytes.len() as u32,
            crc32: crc,
            from_readahead,
            was_ghost,
            pending_hits,
        },
        &shared.stats,
    );
}

fn writer_loop(
    shared: Arc<PackShared>,
    pack_file: std::fs::File,
    rx: std::sync::mpsc::Receiver<WriteMsg>,
) {
    lower_writer_thread_priority();
    let mut flush_buf = Vec::new();
    let mut last_flush = Instant::now();
    loop {
        match rx.recv_timeout(FLUSH_TIME_INTERVAL) {
            Ok(WriteMsg::Block {
                key,
                block,
                bytes,
                from_readahead,
            }) => {
                write_one_block(&shared, &pack_file, key, block, &bytes, from_readahead);
                let should_flush = {
                    let s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    s.dirty
                        && (s.writes_since_flush >= FLUSH_WRITE_INTERVAL
                            || last_flush.elapsed() >= FLUSH_TIME_INTERVAL)
                };
                if should_flush {
                    flush_index_atomic(&shared, &mut flush_buf);
                    last_flush = Instant::now();
                }
            }
            #[cfg(test)]
            Ok(WriteMsg::Flush(ack)) => {
                flush_index_atomic(&shared, &mut flush_buf);
                last_flush = Instant::now();
                let _ = ack.send(());
            }
            Err(RecvTimeoutError::Timeout) => {
                let dirty = shared.state.lock().unwrap_or_else(|e| e.into_inner()).dirty;
                if dirty {
                    flush_index_atomic(&shared, &mut flush_buf);
                    last_flush = Instant::now();
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                flush_index_atomic(&shared, &mut flush_buf);
                break;
            }
        }
    }
}

impl PackCache {
    pub(super) fn open(
        dir: PathBuf,
        cap: u64,
        hdd_serial: bool,
        readahead_blocks: usize,
        ram_cap: u64,
    ) -> Option<Self> {
        let slot_count = slot_count_for_cap(cap);
        Self::open_with_slots(dir, slot_count, hdd_serial, readahead_blocks, ram_cap)
    }

    fn open_with_slots(
        dir: PathBuf,
        slot_count: u32,
        hdd_serial: bool,
        readahead_blocks: usize,
        ram_cap: u64,
    ) -> Option<Self> {
        let slot_count = slot_count.max(1);
        let readahead_blocks = readahead_blocks.min(MAX_COALESCE_BLOCKS);
        if let Err(e) = std::fs::create_dir_all(&dir) {
            tracing::warn!(dir = %dir.display(), %e, "read cache pack: folder could not be made; off");
            return None;
        }
        let pack_path = dir.join(PACK_FILE);
        let index_path = dir.join(INDEX_FILE);
        let tmp_path = dir.join(INDEX_TMP_FILE);
        let _ = std::fs::remove_file(&tmp_path);

        let pack_file = match open_writer(&pack_path) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(path = %pack_path.display(), %e, "read cache pack: cannot open pack.bin; off");
                return None;
            }
        };

        let pack_len = pack_file.metadata().map_or(0, |m| m.len());
        let mut hdr = [0u8; PACK_HEADER_SIZE as usize];
        let pack_valid = pack_len >= PACK_HEADER_SIZE
            && read_exact_at(&pack_file, 0, &mut hdr).is_ok()
            && valid_pack_header(&hdr, slot_count);

        let state = if pack_valid {
            if let Some(loaded) = load_index(&index_path, slot_count, pack_len, ram_cap) {
                loaded
            } else {
                if let Err(e) = init_empty_pack(&pack_file, slot_count, &index_path) {
                    tracing::warn!(path = %pack_path.display(), %e, "read cache pack: cannot re-init pack.bin; off");
                    return None;
                }
                PackState::new(slot_count, ram_cap)
            }
        } else {
            if let Err(e) = init_empty_pack(&pack_file, slot_count, &index_path) {
                tracing::warn!(path = %pack_path.display(), %e, "read cache pack: cannot init pack.bin; off");
                return None;
            }
            PackState::new(slot_count, ram_cap)
        };

        let readers = ReaderPool::new(pack_path);
        let reader_handles = readers.pooled_count();
        let slot_readers: Box<[AtomicU32]> = (0..slot_count).map(|_| AtomicU32::new(0)).collect();
        let loaded_blocks = state.index.len();
        let loaded_mb = state.bytes >> 20;
        let probation_cap = state.probation_cap;
        let main_cap = state.main_cap;

        let shared = Arc::new(PackShared {
            dir,
            slot_count,
            hdd_serial,
            readahead_blocks,
            ram_cap,
            readers,
            slot_readers,
            state: Mutex::new(state),
            recent: Mutex::new([(0, EMPTY_NEXT_BLOCK); 8]),
            stats: PackStats::default(),
        });

        tracing::info!(
            dir = %shared.dir.display(),
            slots = slot_count,
            blocks = loaded_blocks,
            mb = loaded_mb,
            cap_gb = (u64::from(slot_count) * BLOCK) as f64 / f64::from(1u32 << 30),
            probation_cap,
            main_cap,
            readers = reader_handles,
            ram_mb = ram_cap >> 20,
            hdd_serial = shared.hdd_serial,
            readahead = shared.readahead_blocks,
            "read cache: on (LARP_READ_CACHE_GB, LARP_READ_CACHE_PACK=1): single-file packed container with S3-FIFO eviction"
        );

        let (tx, rx) = sync_channel::<WriteMsg>(PACK_QUEUE_CAP);
        let writer_shared = Arc::clone(&shared);
        let writer = std::thread::Builder::new()
            .name("larp-read-cache-pack".into())
            .spawn(move || writer_loop(writer_shared, pack_file, rx))
            .ok()?;

        Some(Self {
            shared,
            tx: Some(tx),
            writer: Some(writer),
        })
    }

    pub(super) fn is_cached(&self, key: u64, size: u64, offset: u64, len: usize) -> bool {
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
        (start_block..=end_block).all(|b| s.has_block((key, b)))
    }

    fn get_block(&self, key: u64, block: u64, len: u64) -> Option<PackHit> {
        let bk = (key, block);
        let (slot, expected_crc, epoch) = {
            let mut s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((bytes, hits)) = s.pending.get_mut(&bk) {
                if bytes.len() as u64 == len {
                    *hits = hits.saturating_add(1).min(3);
                    return Some(PackHit::Ram(Arc::clone(bytes)));
                }
                return None;
            }
            if let Some(bytes) = s.ram.get(bk, len) {
                return Some(PackHit::Ram(bytes));
            }
            let entry = s.index.get_mut(&bk)?;
            if u64::from(entry.len) != len {
                let bad_slot = entry.slot;
                let bad_epoch = entry.epoch;
                s.remove_entry_on_error(bk, bad_slot, bad_epoch);
                return None;
            }
            entry.freq = entry.freq.saturating_add(1).min(3);
            let slot = entry.slot;
            let expected_crc = entry.crc32;
            let epoch = entry.epoch;
            // Pin slot while still holding `state` lock so eviction cannot overwrite it.
            self.shared.slot_readers[slot as usize].fetch_add(1, Acquire);
            (slot, expected_crc, epoch)
        };

        let _slot_guard = SlotReadGuard {
            readers: &self.shared.slot_readers,
            slot,
        };

        let mut buf = vec![0u8; len as usize];
        let read_ok = self
            .shared
            .readers
            .acquire()
            .and_then(|reader| read_exact_at(reader.file(), slot_offset(slot), &mut buf))
            .is_ok();
        drop(_slot_guard);

        if read_ok && zlib_rs::crc32::crc32(0, &buf) == expected_crc {
            if self.shared.ram_cap > 0 {
                let arc = Arc::new(buf);
                let mut s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                s.ram.insert(bk, Arc::clone(&arc));
                return Some(PackHit::PackShared(arc));
            }
            return Some(PackHit::Pack(buf));
        }

        self.shared.stats.crc_errors.fetch_add(1, Relaxed);
        let mut s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        s.remove_entry_on_error(bk, slot, epoch);
        None
    }

    fn is_sequential_miss(&self, key: u64, start_block: u64) -> bool {
        let slots = self.shared.recent.lock().unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .any(|&(k, next_block)| next_block != EMPTY_NEXT_BLOCK && k == key && next_block == start_block)
    }

    fn update_recent(&self, key: u64, next_expected_block: u64) {
        let mut slots = self.shared.recent.lock().unwrap_or_else(|e| e.into_inner());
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

    fn plan_miss_run(
        &self,
        key: u64,
        start_block: u64,
        end_block: u64,
        total_file_blocks: u64,
        sequential: bool,
        hint_end_block: Option<u64>,
    ) -> (usize, usize, usize) {
        let s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut req_blocks = 0usize;
        let mut b = start_block;
        while b <= end_block && req_blocks < MAX_COALESCE_BLOCKS {
            if s.has_block((key, b)) {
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
                if s.has_block((key, cur)) {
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

        let mut readahead_blocks = 0usize;
        let max_ra = self.shared.readahead_blocks.min(MAX_COALESCE_BLOCKS);
        if hint_blocks == 0 && sequential && max_ra > 0 {
            while readahead_blocks < max_ra
                && req_blocks + readahead_blocks < MAX_COALESCE_BLOCKS
                && b < total_file_blocks
            {
                if s.has_block((key, b)) {
                    break;
                }
                readahead_blocks += 1;
                b += 1;
            }
        }
        (req_blocks, hint_blocks, readahead_blocks)
    }

    fn enqueue_blocks(&self, key: u64, blocks: Vec<(u64, Arc<Vec<u8>>, bool)>) {
        let mut to_send = Vec::with_capacity(blocks.len());
        {
            let mut s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            for (b, block_bytes, is_requested) in blocks {
                let bk = (key, b);
                if is_requested && self.shared.ram_cap > 0 {
                    s.ram.insert(bk, Arc::clone(&block_bytes));
                }
                if !s.has_disk_or_pending(bk) {
                    s.pending.insert(bk, (Arc::clone(&block_bytes), 0));
                    to_send.push((b, block_bytes, !is_requested));
                }
            }
        }

        let Some(tx) = self.tx.as_ref() else {
            let mut s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            for (b, bytes, _) in to_send {
                let bk = (key, b);
                if s.pending.get(&bk).is_some_and(|(p, _)| Arc::ptr_eq(p, &bytes)) {
                    s.pending.remove(&bk);
                }
            }
            return;
        };

        let mut failed = Vec::new();
        for (b, block_bytes, from_readahead) in to_send {
            match tx.try_send(WriteMsg::Block {
                key,
                block: b,
                bytes: block_bytes,
                from_readahead,
            }) {
                Ok(()) => {}
                Err(TrySendError::Full(msg) | TrySendError::Disconnected(msg)) => {
                    match msg {
                        WriteMsg::Block {
                            block: fb,
                            bytes: fbytes,
                            ..
                        } => failed.push((fb, fbytes)),
                        #[cfg(test)]
                        WriteMsg::Flush(_) => {}
                    }
                    self.shared.stats.dropped.fetch_add(1, Relaxed);
                }
            }
        }

        if !failed.is_empty() {
            let mut s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            for (b, bytes) in failed {
                let bk = (key, b);
                if s.pending.get(&bk).is_some_and(|(p, _)| Arc::ptr_eq(p, &bytes)) {
                    s.pending.remove(&bk);
                }
            }
        }
    }

    pub(super) fn read_with_hint(
        &self,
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
            if let Some(hit) = self.get_block(key, start_block, len) {
                let from = (pos - start) as usize;
                let take = (end.min(start + len) - pos) as usize;
                let at = (pos - offset) as usize;
                out[at..at + take].copy_from_slice(&hit.as_slice()[from..from + take]);
                self.shared.stats.hits.fetch_add(1, Relaxed);
                if hit.is_ram() {
                    self.shared.stats.ram_hits.fetch_add(1, Relaxed);
                } else {
                    self.shared.stats.pack_hits.fetch_add(1, Relaxed);
                }
                self.shared.stats.hit_bytes.fetch_add(take as u64, Relaxed);
                pos += take as u64;
                continue;
            }

            let sequential = self.is_sequential_miss(key, start_block);
            let (req_blocks, hint_blocks, mut readahead_blocks) = self.plan_miss_run(
                key,
                start_block,
                end_block,
                total_file_blocks,
                sequential,
                hint_end_block,
            );
            if req_blocks == 0 {
                continue;
            }

            let run_start = start;
            let mut total_blocks = req_blocks + hint_blocks + readahead_blocks;
            let mut run_end = ((start_block + total_blocks as u64) * BLOCK).min(size);
            let mut buf = vec![0u8; (run_end - run_start) as usize];
            if let Err(e) = read_source_raw(self.shared.hdd_serial, file, run_start, &mut buf) {
                if hint_blocks > 0 || readahead_blocks > 0 {
                    // Fall back once to reading only the requested missing blocks.
                    total_blocks = req_blocks;
                    readahead_blocks = 0;
                    run_end = ((start_block + total_blocks as u64) * BLOCK).min(size);
                    buf.resize((run_end - run_start) as usize, 0);
                    if let Err(e2) =
                        read_source_raw(self.shared.hdd_serial, file, run_start, &mut buf)
                    {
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
                self.shared.stats.misses.fetch_add(1, Relaxed);
                self.shared.stats.miss_bytes.fetch_add(b_len, Relaxed);
                blocks.push((b, block_bytes, i < req_blocks));
            }
            if total_blocks >= 2 {
                self.shared.stats.coalesced_reads.fetch_add(1, Relaxed);
            }
            if readahead_blocks > 0 {
                self.shared
                    .stats
                    .readahead_blocks
                    .fetch_add(readahead_blocks as u64, Relaxed);
            }
            self.update_recent(key, start_block + total_blocks as u64);
            self.enqueue_blocks(key, blocks);
        }
        Some(Ok(()))
    }

    pub(super) fn log_report(&self) {
        let s = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let st = &self.shared.stats;
        tracing::info!(
            hits = st.hits.load(Relaxed),
            ram_hits = st.ram_hits.load(Relaxed),
            pack_hits = st.pack_hits.load(Relaxed),
            hit_mb = st.hit_bytes.load(Relaxed) >> 20,
            misses = st.misses.load(Relaxed),
            miss_mb = st.miss_bytes.load(Relaxed) >> 20,
            coalesced = st.coalesced_reads.load(Relaxed),
            readahead = st.readahead_blocks.load(Relaxed),
            promotions = st.promotions.load(Relaxed),
            ghost_hits = st.ghost_hits.load(Relaxed),
            crc_errors = st.crc_errors.load(Relaxed),
            dropped = st.dropped.load(Relaxed),
            kept_mb = s.bytes >> 20,
            blocks = s.index.len(),
            ram_mb = s.ram.bytes() >> 20,
            "read cache (pack): since the start"
        );
    }

    #[cfg(test)]
    fn flush_sync(&self) {
        if let Some(tx) = &self.tx {
            let (ack_tx, ack_rx) = sync_channel(1);
            let _ = tx.send(WriteMsg::Flush(ack_tx));
            let _ = ack_rx.recv();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "larp-readcache-pack-test-{}-{tag}-{n}",
                std::process::id()
            ));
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

    fn make_source_file(dir: &Path, name: &str, size: u64) -> (std::fs::File, Vec<u8>) {
        let path = dir.join(name);
        let mut data = vec![0u8; size as usize];
        for (idx, b) in data.iter_mut().enumerate() {
            *b = ((idx / BLOCK as usize).wrapping_mul(41) ^ (idx.wrapping_mul(13) & 0xff)) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
            f.flush().unwrap();
        }
        (std::fs::File::open(&path).unwrap(), data)
    }

    #[test]
    fn pack_persists_across_reopen_and_leaves_legacy_blk_untouched() {
        let tmp = TempDir::new("persist");
        let cache_dir = tmp.0.join("readcache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        // Drop a legacy `.blk` file alongside to prove pack mode never touches it.
        let legacy_blk = cache_dir.join("deadbeef00000001-00000000.blk");
        std::fs::write(&legacy_blk, b"legacy-data").unwrap();

        let size = 3 * BLOCK + 777;
        let (file, expected) = make_source_file(&tmp.0, "game.rpf", size);
        let key = 0x1122_3344_5566_7788;

        {
            let pack = PackCache::open_with_slots(cache_dir.clone(), 64, false, 0, 0).unwrap();
            assert!(!pack.is_cached(key, size, 0, BLOCK as usize));

            let mut out = vec![0u8; size as usize];
            pack.read_with_hint(key, size, &file, 0, &mut out, None)
                .unwrap()
                .unwrap();
            assert_eq!(out, expected);
            assert!(pack.is_cached(key, size, 0, size as usize));

            pack.flush_sync();
            assert!(cache_dir.join(PACK_FILE).exists());
            assert!(cache_dir.join(INDEX_FILE).exists());
            assert_eq!(pack.shared.state.lock().unwrap().index.len(), 4);
        }

        // Legacy file untouched.
        assert_eq!(std::fs::read(&legacy_blk).unwrap(), b"legacy-data");

        // Reopen and serve purely from `pack.bin` (using an unreadable/different file would fail if it missed).
        let (other_file, _) = make_source_file(&tmp.0, "empty.rpf", 0);
        let pack2 = PackCache::open_with_slots(cache_dir, 64, false, 0, 0).unwrap();
        assert_eq!(pack2.shared.state.lock().unwrap().index.len(), 4);
        assert!(pack2.is_cached(key, size, 0, size as usize));

        let mut out2 = vec![0u8; size as usize];
        pack2
            .read_with_hint(key, size, &other_file, 0, &mut out2, None)
            .unwrap()
            .unwrap();
        assert_eq!(out2, expected);
        assert_eq!(pack2.shared.stats.pack_hits.load(Relaxed), 4);
        assert_eq!(pack2.shared.stats.misses.load(Relaxed), 0);
    }

    #[test]
    fn pack_recovers_from_crc_corruption_and_torn_index() {
        let tmp = TempDir::new("corrupt");
        let cache_dir = tmp.0.join("readcache");
        let size = 2 * BLOCK;
        let (file, expected) = make_source_file(&tmp.0, "game.rpf", size);
        let key = 0xaaaa_bbbb_cccc_dddd;

        let pack = PackCache::open_with_slots(cache_dir.clone(), 64, false, 0, 0).unwrap();
        let mut out = vec![0u8; size as usize];
        pack.read_with_hint(key, size, &file, 0, &mut out, None)
            .unwrap()
            .unwrap();
        pack.flush_sync();

        // Corrupt a byte inside slot 0 of `pack.bin`.
        let slot0 = pack.shared.state.lock().unwrap().index[&(key, 0)].slot;
        {
            let wf = open_writer(&cache_dir.join(PACK_FILE)).unwrap();
            let mut b = [0u8; 1];
            read_exact_at(&wf, slot_offset(slot0) + 123, &mut b).unwrap();
            b[0] ^= 0xff;
            write_all_at(&wf, slot_offset(slot0) + 123, &b).unwrap();
        }

        // Reading block 0 detects CRC mismatch, drops bad entry, and reads cleanly from `file`.
        let mut b0 = vec![0u8; BLOCK as usize];
        pack.read_with_hint(key, size, &file, 0, &mut b0, None)
            .unwrap()
            .unwrap();
        assert_eq!(&b0[..], &expected[..BLOCK as usize]);
        assert_eq!(pack.shared.stats.crc_errors.load(Relaxed), 1);
        pack.flush_sync();
        drop(pack);

        // Corrupt `index.bin` (truncate tail -> torn index): reopen starts cleanly empty without panic.
        let index_path = cache_dir.join(INDEX_FILE);
        let mut raw = std::fs::read(&index_path).unwrap();
        raw.truncate(raw.len() - 5);
        std::fs::write(&index_path, &raw).unwrap();

        let pack2 = PackCache::open_with_slots(cache_dir.clone(), 64, false, 0, 0).unwrap();
        assert_eq!(pack2.shared.state.lock().unwrap().index.len(), 0);
        drop(pack2);

        // Slot count mismatch also resets cleanly.
        let pack3 = PackCache::open_with_slots(cache_dir, 128, false, 0, 0).unwrap();
        assert_eq!(pack3.shared.state.lock().unwrap().index.len(), 0);
    }

    #[test]
    fn pack_slot_reader_refcount_prevents_overwriting_active_slot() {
        let tmp = TempDir::new("pin");
        let cache_dir = tmp.0.join("readcache");
        let slots = 16u32;
        let pack = PackCache::open_with_slots(cache_dir.clone(), slots, false, 0, 0).unwrap();
        let pack_file = open_writer(&cache_dir.join(PACK_FILE)).unwrap();

        // Fill all 16 slots directly with deterministic bytes (key 1, blocks 0..16).
        for b in 0..u64::from(slots) {
            let bytes = Arc::new(vec![(b as u8).wrapping_add(1); BLOCK as usize]);
            write_one_block(&pack.shared, &pack_file, 1, b, &bytes, false);
        }

        // Pin slot of block 0 (oldest Probation entry, freq == 0) via an active SlotReadGuard.
        let pinned_slot = pack.shared.state.lock().unwrap().index[&(1, 0)].slot;
        pack.shared.slot_readers[pinned_slot as usize].fetch_add(1, Acquire);
        let guard = SlotReadGuard {
            readers: &pack.shared.slot_readers,
            slot: pinned_slot,
        };

        // Write a new block (key 2, block 0): must NOT evict pinned block (1, 0)!
        let new_bytes = Arc::new(vec![0xEE; BLOCK as usize]);
        write_one_block(&pack.shared, &pack_file, 2, 0, &new_bytes, false);

        {
            let s = pack.shared.state.lock().unwrap();
            assert!(
                s.index.contains_key(&(1, 0)),
                "pinned slot must never be evicted while a reader holds it"
            );
            assert_eq!(s.index[&(1, 0)].slot, pinned_slot);
            assert!(s.index.contains_key(&(2, 0)));
            assert_ne!(s.index[&(2, 0)].slot, pinned_slot);
        }

        // Verify pinned slot bytes on disk are completely untouched.
        let mut disk_buf = vec![0u8; BLOCK as usize];
        read_exact_at(&pack_file, slot_offset(pinned_slot), &mut disk_buf).unwrap();
        assert!(disk_buf.iter().all(|&b| b == 1));
        drop(guard);
    }

    #[test]
    fn pack_s3_fifo_protects_hot_blocks_from_one_shot_scan_and_uses_ghost_set() {
        let tmp = TempDir::new("s3fifo");
        let cache_dir = tmp.0.join("readcache");
        // 20 slots -> probation_cap = 8, main_cap = 12.
        let slots = 20u32;
        let pack = PackCache::open_with_slots(cache_dir.clone(), slots, false, 0, 0).unwrap();
        let pack_file = open_writer(&cache_dir.join(PACK_FILE)).unwrap();

        // Insert 6 hot blocks (key 10, blocks 0..6) and hit each of them so freq > 0.
        for b in 0..6u64 {
            let bytes = Arc::new(vec![0xA0 + b as u8; BLOCK as usize]);
            write_one_block(&pack.shared, &pack_file, 10, b, &bytes, false);
        }
        for b in 0..6u64 {
            let hit = pack.get_block(10, b, BLOCK).expect("hot block hit");
            assert!(!hit.is_ram());
        }

        // Stream a large one-shot cold scan of 40 blocks (key 20, blocks 0..40) that are never re-read.
        for b in 0..40u64 {
            let bytes = Arc::new(vec![(b & 0xff) as u8; BLOCK as usize]);
            write_one_block(&pack.shared, &pack_file, 20, b, &bytes, false);
        }

        // All 6 hot blocks must have been promoted to Main Protected and survived the scan!
        {
            let s = pack.shared.state.lock().unwrap();
            assert!(pack.shared.stats.promotions.load(Relaxed) >= 6);
            for b in 0..6u64 {
                let entry = s
                    .index
                    .get(&(10, b))
                    .unwrap_or_else(|| panic!("hot block {b} should survive one-shot scan"));
                assert_eq!(entry.tier, Tier::Main);
            }
            // Ghost set must have recorded recently evicted cold probation keys and stay bounded.
            assert!(!s.ghost_set.is_empty());
            assert!(s.ghost_set.len() <= s.probation_cap);
        }

        // Re-request a key currently in the ghost set -> must admit directly into Main Protected!
        let ghost_key = *pack
            .shared
            .state
            .lock()
            .unwrap()
            .ghost_set
            .iter()
            .next()
            .expect("ghost key present");
        let before_ghost_hits = pack.shared.stats.ghost_hits.load(Relaxed);
        let bytes = Arc::new(vec![0x77; BLOCK as usize]);
        write_one_block(
            &pack.shared,
            &pack_file,
            ghost_key.0,
            ghost_key.1,
            &bytes,
            false,
        );
        assert_eq!(pack.shared.stats.ghost_hits.load(Relaxed), before_ghost_hits + 1);
        assert_eq!(
            pack.shared.state.lock().unwrap().index[&ghost_key].tier,
            Tier::Main
        );
    }

    #[test]
    fn pack_batch_hint_extends_single_read_and_bridges_small_cached_gap() {
        let tmp = TempDir::new("hint");
        let cache_dir = tmp.0.join("readcache");
        let size = 6 * BLOCK;
        let (file, expected) = make_source_file(&tmp.0, "game.rpf", size);
        let key = 0x5555_6666;
        let pack = PackCache::open_with_slots(cache_dir, 64, false, 0, 0).unwrap();

        // Pre-populate block 1 in `pending` (1-block cached gap <= 2).
        let blk1 = Arc::new(expected[BLOCK as usize..(2 * BLOCK) as usize].to_vec());
        pack.shared
            .state
            .lock()
            .unwrap()
            .pending
            .insert((key, 1), (blk1, 0));

        // Read block 0 with hint_end_block = Some(3): single coalesced read covers blocks 0..=3.
        let mut out0 = vec![0u8; BLOCK as usize];
        pack.read_with_hint(key, size, &file, 0, &mut out0, Some(3))
            .unwrap()
            .unwrap();
        assert_eq!(&out0[..], &expected[..BLOCK as usize]);
        assert_eq!(pack.shared.stats.coalesced_reads.load(Relaxed), 1);

        // Blocks 2 and 3 are now immediately cached (pending RAM hits) with zero extra misses!
        let misses_after = pack.shared.stats.misses.load(Relaxed);
        let mut out23 = vec![0u8; (2 * BLOCK) as usize];
        pack.read_with_hint(key, size, &file, 2 * BLOCK, &mut out23, None)
            .unwrap()
            .unwrap();
        assert_eq!(&out23[..], &expected[(2 * BLOCK) as usize..(4 * BLOCK) as usize]);
        assert_eq!(pack.shared.stats.misses.load(Relaxed), misses_after);
        assert_eq!(pack.shared.stats.ram_hits.load(Relaxed), 2);
    }

    #[test]
    fn pack_ram_hot_cache_serves_disk_hits_with_zero_syscalls_and_skips_readahead() {
        let tmp = TempDir::new("ram");
        let cache_dir = tmp.0.join("readcache");
        let size = 6 * BLOCK;
        let (file, expected) = make_source_file(&tmp.0, "game.rpf", size);
        let key = 0x9999_1111;
        // 2-block RAM cap (128 KiB), readahead = 2.
        let pack = PackCache::open_with_slots(cache_dir, 64, false, 2, 2 * BLOCK).unwrap();

        // Miss block 0 -> enters RAM hot cache.
        let mut b0 = vec![0u8; BLOCK as usize];
        pack.read_with_hint(key, size, &file, 0, &mut b0, None)
            .unwrap()
            .unwrap();
        assert_eq!(&b0[..], &expected[..BLOCK as usize]);
        // Sequential miss block 1 -> triggers 2 readahead blocks (2, 3), which MUST NOT enter RAM hot cache.
        let mut b1 = vec![0u8; BLOCK as usize];
        pack.read_with_hint(key, size, &file, BLOCK, &mut b1, None)
            .unwrap()
            .unwrap();
        assert_eq!(&b1[..], &expected[BLOCK as usize..2 * BLOCK as usize]);

        // Flush writer so pending is drained; RAM hot cache should hold ONLY requested blocks 0 & 1!
        pack.flush_sync();
        {
            let s = pack.shared.state.lock().unwrap();
            assert!(s.pending.is_empty());
            assert_eq!(s.ram.bytes(), 2 * BLOCK);
            assert!(s.ram.contains((key, 0)));
            assert!(s.ram.contains((key, 1)));
            assert!(!s.ram.contains((key, 2)));
            assert!(!s.ram.contains((key, 3)));
        }

        // Re-reading block 0 hits RAM directly (no pack_hits increment!).
        let mut b0_again = vec![0u8; BLOCK as usize];
        pack.read_with_hint(key, size, &file, 0, &mut b0_again, None)
            .unwrap()
            .unwrap();
        assert_eq!(b0_again, b0);
        assert_eq!(pack.shared.stats.ram_hits.load(Relaxed), 1);
        assert_eq!(pack.shared.stats.pack_hits.load(Relaxed), 0);

        // Reading block 2 (on disk, not in RAM) hits pack.bin and promotes into RAM (evicting LRU within cap).
        let mut b2 = vec![0u8; BLOCK as usize];
        pack.read_with_hint(key, size, &file, 2 * BLOCK, &mut b2, None)
            .unwrap()
            .unwrap();
        assert_eq!(&b2[..], &expected[2 * BLOCK as usize..3 * BLOCK as usize]);
        assert_eq!(pack.shared.stats.pack_hits.load(Relaxed), 1);
        {
            let s = pack.shared.state.lock().unwrap();
            assert!(s.ram.bytes() <= 2 * BLOCK);
            assert!(s.ram.contains((key, 2)));
        }
    }

    #[test]
    fn pack_concurrent_readers_and_evictions_never_tear_data() {
        let tmp = TempDir::new("concurrent");
        let cache_dir = tmp.0.join("readcache");
        let num_blocks = 48u64;
        let size = num_blocks * BLOCK;
        let (file, expected) = make_source_file(&tmp.0, "game.rpf", size);
        let expected = Arc::new(expected);
        let file = Arc::new(file);
        // Small container (16 slots) under heavy 48-block churn forces continuous S3-FIFO evictions.
        let pack = Arc::new(PackCache::open_with_slots(cache_dir, 16, false, 0, 4 * BLOCK).unwrap());
        let key = 0xdead_beef_cafe_babe;

        std::thread::scope(|s| {
            for tid in 0..4u64 {
                let pack = Arc::clone(&pack);
                let file = Arc::clone(&file);
                let expected = Arc::clone(&expected);
                s.spawn(move || {
                    let mut buf = vec![0u8; 4096];
                    for iter in 0..200u64 {
                        let b = (iter.wrapping_mul(7) + tid.wrapping_mul(11)) % num_blocks;
                        let off = b * BLOCK + ((iter * 131) % (BLOCK - 4096));
                        pack.read_with_hint(key, size, &file, off, &mut buf, None)
                            .unwrap()
                            .unwrap();
                        assert_eq!(
                            &buf[..],
                            &expected[off as usize..off as usize + 4096],
                            "torn read detected on block {b}"
                        );
                    }
                });
            }
        });
        assert_eq!(pack.shared.stats.crc_errors.load(Relaxed), 0);
    }
}
