//! Lightweight long-frame hitch detector (`LARP_HITCH_MS`, default 300 ms).
//!
//! Normal frames only bump relaxed atomic counters and reset them on present
//! without allocating or formatting. When a present-to-present interval meets
//! or exceeds the configured threshold, a single warning line summarizes what
//! the compatibility layer did during that frame: pipeline waits/creations,
//! GPU copies/transfers, fence waits by reason, tile mappings, heap/resource
//! allocations, DirectStorage reads, pager refusals, and the longest
//! `ExecuteCommandLists` call with its slowest internal phase.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Default long-frame threshold in milliseconds when `LARP_HITCH_MS` is unset
/// or unparseable.
pub const DEFAULT_THRESHOLD_MS: u64 = 300;

/// Parses `LARP_HITCH_MS`. `"0"` disables logging; unset or invalid falls back
/// to [`DEFAULT_THRESHOLD_MS`].
fn parse_threshold_ms(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_THRESHOLD_MS)
        .min(600_000)
}

/// Active long-frame threshold in milliseconds (`0` disables the detector).
pub fn threshold_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = parse_threshold_ms(std::env::var("LARP_HITCH_MS").ok().as_deref());
        if ms == 0 {
            tracing::info!("hitch detector disabled via LARP_HITCH_MS=0");
        } else if ms != DEFAULT_THRESHOLD_MS {
            tracing::info!(threshold_ms = ms, "hitch detector threshold set via LARP_HITCH_MS");
        }
        ms
    })
}

/// Whether hitch logging is enabled (`LARP_HITCH_MS > 0`).
#[inline]
pub fn enabled() -> bool {
    threshold_ms() > 0
}

/// GPU copy / transfer categories tracked per frame.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyKind {
    CpuRefresh = 0,
    CopyQueue = 1,
    Textures = 2,
    CardSync = 3,
    CopyBack = 4,
}

const COPY_KINDS: usize = 5;

const COPY_NAMES: [&str; COPY_KINDS] = ["refresh", "copyq", "tex", "card", "back"];

/// Fence wait categories tracked per frame so the hitch line names who waited
/// and why.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FenceWait {
    RelaySync = 0,
    RelayValue = 1,
    RelayStale = 2,
    RelayRead = 3,
    RelayRun = 4,
    RelayMost = 5,
    RelayFence = 6,
    RelayWorker = 7,
    ReadNow = 8,
    RelayFetch = 9,
    TitleFenceNull = 10,
    QueueReleasing = 11,
}

const FENCE_WAITS: usize = 12;

const FENCE_NAMES: [&str; FENCE_WAITS] = [
    "relay_sync",
    "relay_value",
    "relay_stale",
    "relay_read",
    "relay_run",
    "relay_most",
    "relay_fence",
    "relay_worker",
    "read_now",
    "relay_fetch",
    "title_fence",
    "queue_lock",
];

/// Phases inside a title `ExecuteCommandLists` call, used to identify the
/// slowest stage inside the longest submission call of a hitching frame.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecutePhase {
    QueueDetach = 0,
    MostWait = 1,
    Sweep = 2,
    SubmitLock = 3,
    Plan = 4,
    BlockedWait = 5,
    Begin = 6,
    AskOnce = 7,
    Steps = 8,
    Preludes = 9,
    Flush = 10,
    Snapshots = 11,
    PiecesSend = 12,
    TextureSend = 13,
    SmallSend = 14,
    SparseSend = 15,
    CardBefore = 16,
    HostExecute = 17,
    After = 18,
    SyncWait = 19,
    ReleaseHeld = 20,
}

const EXEC_PHASES: usize = 21;

const EXEC_PHASE_NAMES: [&str; EXEC_PHASES] = [
    "queue_detach",
    "most_wait",
    "sweep",
    "submit_lock",
    "plan",
    "blocked_wait",
    "begin",
    "ask_once",
    "steps",
    "preludes",
    "flush",
    "snapshots",
    "pieces_send",
    "texture_send",
    "small_send",
    "sparse_send",
    "card_before",
    "host_execute",
    "after",
    "sync_wait",
    "release_held",
];

impl ExecutePhase {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::QueueDetach,
            1 => Self::MostWait,
            2 => Self::Sweep,
            3 => Self::SubmitLock,
            4 => Self::Plan,
            5 => Self::BlockedWait,
            6 => Self::Begin,
            7 => Self::AskOnce,
            8 => Self::Steps,
            9 => Self::Preludes,
            10 => Self::Flush,
            11 => Self::Snapshots,
            12 => Self::PiecesSend,
            13 => Self::TextureSend,
            14 => Self::SmallSend,
            15 => Self::SparseSend,
            16 => Self::CardBefore,
            17 => Self::HostExecute,
            18 => Self::After,
            19 => Self::SyncWait,
            20 => Self::ReleaseHeld,
            _ => Self::QueueDetach,
        }
    }

    #[inline]
    fn name(self) -> &'static str {
        EXEC_PHASE_NAMES[self as usize]
    }
}

/// All per-frame counters stored in relaxed atomics so hot paths take no locks
/// and do no formatting on normal frames.
struct Counters {
    // Pipelines: waits, on-thread builds, wait_us, blob count/us, compile count/us, shader translate count/us.
    pipe_waits: AtomicU64,
    pipe_made_here: AtomicU64,
    pipe_wait_us: AtomicU64,
    pipe_blob_count: AtomicU64,
    pipe_blob_us: AtomicU64,
    pipe_compile_count: AtomicU64,
    pipe_compile_us: AtomicU64,
    shader_translate_count: AtomicU64,
    shader_translate_us: AtomicU64,

    // GPU copies / transfers per CopyKind: bytes and microseconds.
    copy_bytes: [AtomicU64; COPY_KINDS],
    copy_us: [AtomicU64; COPY_KINDS],

    // Fence waits per FenceWait: count and microseconds.
    fence_count: [AtomicU64; FENCE_WAITS],
    fence_us: [AtomicU64; FENCE_WAITS],

    // Tile mappings (UpdateTileMappings): calls, mapped tiles, unmapped tiles, microseconds.
    tile_calls: AtomicU64,
    tile_mapped: AtomicU64,
    tile_unmapped: AtomicU64,
    tile_us: AtomicU64,

    // Allocations: new heaps (count, bytes, us) and new resources (count, bytes, us).
    heap_count: AtomicU64,
    heap_bytes: AtomicU64,
    heap_us: AtomicU64,
    res_count: AtomicU64,
    res_bytes: AtomicU64,
    res_us: AtomicU64,

    // DirectStorage reads: count, failed count, bytes, microseconds.
    ds_reads: AtomicU64,
    ds_failed: AtomicU64,
    ds_bytes: AtomicU64,
    ds_us: AtomicU64,

    // Pager refusals & VM operations.
    pager_budget_count: AtomicU64,
    pager_budget_bytes: AtomicU64,
    pager_room_count: AtomicU64,
    pager_room_bytes: AtomicU64,
    pager_maps_undone: AtomicU64,
    pager_vm_us: AtomicU64,

    // ExecuteCommandLists summary: call count, total us, and wait-free packed max
    // (bits 38..64: total_us [26b], bits 12..38: slowest_phase_us [26b], bits 0..6: phase [6b]).
    exec_calls: AtomicU64,
    exec_total_us: AtomicU64,
    exec_max_packed: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            pipe_waits: AtomicU64::new(0),
            pipe_made_here: AtomicU64::new(0),
            pipe_wait_us: AtomicU64::new(0),
            pipe_blob_count: AtomicU64::new(0),
            pipe_blob_us: AtomicU64::new(0),
            pipe_compile_count: AtomicU64::new(0),
            pipe_compile_us: AtomicU64::new(0),
            shader_translate_count: AtomicU64::new(0),
            shader_translate_us: AtomicU64::new(0),
            copy_bytes: [const { AtomicU64::new(0) }; COPY_KINDS],
            copy_us: [const { AtomicU64::new(0) }; COPY_KINDS],
            fence_count: [const { AtomicU64::new(0) }; FENCE_WAITS],
            fence_us: [const { AtomicU64::new(0) }; FENCE_WAITS],
            tile_calls: AtomicU64::new(0),
            tile_mapped: AtomicU64::new(0),
            tile_unmapped: AtomicU64::new(0),
            tile_us: AtomicU64::new(0),
            heap_count: AtomicU64::new(0),
            heap_bytes: AtomicU64::new(0),
            heap_us: AtomicU64::new(0),
            res_count: AtomicU64::new(0),
            res_bytes: AtomicU64::new(0),
            res_us: AtomicU64::new(0),
            ds_reads: AtomicU64::new(0),
            ds_failed: AtomicU64::new(0),
            ds_bytes: AtomicU64::new(0),
            ds_us: AtomicU64::new(0),
            pager_budget_count: AtomicU64::new(0),
            pager_budget_bytes: AtomicU64::new(0),
            pager_room_count: AtomicU64::new(0),
            pager_room_bytes: AtomicU64::new(0),
            pager_maps_undone: AtomicU64::new(0),
            pager_vm_us: AtomicU64::new(0),
            exec_calls: AtomicU64::new(0),
            exec_total_us: AtomicU64::new(0),
            exec_max_packed: AtomicU64::new(0),
        }
    }

    fn take(&self) -> Snapshot {
        Snapshot {
            pipe_waits: self.pipe_waits.swap(0, Relaxed),
            pipe_made_here: self.pipe_made_here.swap(0, Relaxed),
            pipe_wait_us: self.pipe_wait_us.swap(0, Relaxed),
            pipe_blob_count: self.pipe_blob_count.swap(0, Relaxed),
            pipe_blob_us: self.pipe_blob_us.swap(0, Relaxed),
            pipe_compile_count: self.pipe_compile_count.swap(0, Relaxed),
            pipe_compile_us: self.pipe_compile_us.swap(0, Relaxed),
            shader_translate_count: self.shader_translate_count.swap(0, Relaxed),
            shader_translate_us: self.shader_translate_us.swap(0, Relaxed),
            copy_bytes: std::array::from_fn(|i| self.copy_bytes[i].swap(0, Relaxed)),
            copy_us: std::array::from_fn(|i| self.copy_us[i].swap(0, Relaxed)),
            fence_count: std::array::from_fn(|i| self.fence_count[i].swap(0, Relaxed)),
            fence_us: std::array::from_fn(|i| self.fence_us[i].swap(0, Relaxed)),
            tile_calls: self.tile_calls.swap(0, Relaxed),
            tile_mapped: self.tile_mapped.swap(0, Relaxed),
            tile_unmapped: self.tile_unmapped.swap(0, Relaxed),
            tile_us: self.tile_us.swap(0, Relaxed),
            heap_count: self.heap_count.swap(0, Relaxed),
            heap_bytes: self.heap_bytes.swap(0, Relaxed),
            heap_us: self.heap_us.swap(0, Relaxed),
            res_count: self.res_count.swap(0, Relaxed),
            res_bytes: self.res_bytes.swap(0, Relaxed),
            res_us: self.res_us.swap(0, Relaxed),
            ds_reads: self.ds_reads.swap(0, Relaxed),
            ds_failed: self.ds_failed.swap(0, Relaxed),
            ds_bytes: self.ds_bytes.swap(0, Relaxed),
            ds_us: self.ds_us.swap(0, Relaxed),
            pager_budget_count: self.pager_budget_count.swap(0, Relaxed),
            pager_budget_bytes: self.pager_budget_bytes.swap(0, Relaxed),
            pager_room_count: self.pager_room_count.swap(0, Relaxed),
            pager_room_bytes: self.pager_room_bytes.swap(0, Relaxed),
            pager_maps_undone: self.pager_maps_undone.swap(0, Relaxed),
            pager_vm_us: self.pager_vm_us.swap(0, Relaxed),
            exec_calls: self.exec_calls.swap(0, Relaxed),
            exec_total_us: self.exec_total_us.swap(0, Relaxed),
            exec_max_packed: self.exec_max_packed.swap(0, Relaxed),
        }
    }
}

static COUNTERS: Counters = Counters::new();

#[derive(Debug, Default)]
struct Snapshot {
    pipe_waits: u64,
    pipe_made_here: u64,
    pipe_wait_us: u64,
    pipe_blob_count: u64,
    pipe_blob_us: u64,
    pipe_compile_count: u64,
    pipe_compile_us: u64,
    shader_translate_count: u64,
    shader_translate_us: u64,
    copy_bytes: [u64; COPY_KINDS],
    copy_us: [u64; COPY_KINDS],
    fence_count: [u64; FENCE_WAITS],
    fence_us: [u64; FENCE_WAITS],
    tile_calls: u64,
    tile_mapped: u64,
    tile_unmapped: u64,
    tile_us: u64,
    heap_count: u64,
    heap_bytes: u64,
    heap_us: u64,
    res_count: u64,
    res_bytes: u64,
    res_us: u64,
    ds_reads: u64,
    ds_failed: u64,
    ds_bytes: u64,
    ds_us: u64,
    pager_budget_count: u64,
    pager_budget_bytes: u64,
    pager_room_count: u64,
    pager_room_bytes: u64,
    pager_maps_undone: u64,
    pager_vm_us: u64,
    exec_calls: u64,
    exec_total_us: u64,
    exec_max_packed: u64,
}

const US_26_MAX: u64 = (1 << 26) - 1;

/// Packs `(total_us, slowest_phase, slowest_us)` into a single `u64` with
/// `total_us` in the highest bits so `AtomicU64::fetch_max` keeps the longest
/// `ExecuteCommandLists` call together with its slowest phase without tearing.
#[inline]
fn pack_exec_max(total_us: u64, slowest_phase: ExecutePhase, slowest_us: u64) -> u64 {
    let total = total_us.min(US_26_MAX);
    let phase_us = slowest_us.min(US_26_MAX);
    (total << 38) | (phase_us << 12) | u64::from(slowest_phase as u8)
}

#[inline]
fn unpack_exec_max(packed: u64) -> (u64, ExecutePhase, u64) {
    let total_us = packed >> 38;
    let slowest_us = (packed >> 12) & US_26_MAX;
    let phase = ExecutePhase::from_u8((packed & 0x3f) as u8);
    (total_us, phase, slowest_us)
}

/// Records a title-thread pipeline wait (including on-thread builds).
#[inline]
pub(crate) fn note_pipeline_wait(us: u64, made_here: bool) {
    COUNTERS.pipe_waits.fetch_add(1, Relaxed);
    if made_here {
        COUNTERS.pipe_made_here.fetch_add(1, Relaxed);
    }
    COUNTERS.pipe_wait_us.fetch_add(us, Relaxed);
}

/// Records a D3D12 PSO creation (either from a cached blob or compiled anew).
#[inline]
pub(crate) fn note_pipeline_create(from_blob: bool, us: u64) {
    if from_blob {
        COUNTERS.pipe_blob_count.fetch_add(1, Relaxed);
        COUNTERS.pipe_blob_us.fetch_add(us, Relaxed);
    } else {
        COUNTERS.pipe_compile_count.fetch_add(1, Relaxed);
        COUNTERS.pipe_compile_us.fetch_add(us, Relaxed);
    }
}

/// Records a shader DXIL translation.
#[inline]
pub(crate) fn note_shader_translate(us: u64) {
    COUNTERS.shader_translate_count.fetch_add(1, Relaxed);
    COUNTERS.shader_translate_us.fetch_add(us, Relaxed);
}

/// Records bytes copied or submitted to/from the GPU.
#[inline]
pub(crate) fn note_gpu_copy(kind: CopyKind, bytes: u64, us: u64) {
    if bytes != 0 {
        COUNTERS.copy_bytes[kind as usize].fetch_add(bytes, Relaxed);
    }
    if us != 0 {
        COUNTERS.copy_us[kind as usize].fetch_add(us, Relaxed);
    }
}

/// Records a fence / synchronization wait with its reason and duration.
#[inline]
pub(crate) fn note_fence_wait(kind: FenceWait, us: u64) {
    COUNTERS.fence_count[kind as usize].fetch_add(1, Relaxed);
    COUNTERS.fence_us[kind as usize].fetch_add(us, Relaxed);
}

/// Maps `host.rs` `WHY_*` relay settle reasons to [`FenceWait`].
#[inline]
pub(crate) fn fence_wait_for_relay_why(why: usize) -> FenceWait {
    match why {
        2 => FenceWait::RelaySync,
        3 => FenceWait::RelayValue,
        4 => FenceWait::RelayStale,
        5 => FenceWait::RelayRead,
        6 => FenceWait::RelayRun,
        7 => FenceWait::RelayMost,
        8 => FenceWait::RelayFence,
        _ => FenceWait::RelaySync,
    }
}

/// Records one batch of `UpdateTileMappings` calls on the host queue.
#[inline]
pub(crate) fn note_tile_mapping(calls: u64, mapped_tiles: u64, unmapped_tiles: u64, us: u64) {
    COUNTERS.tile_calls.fetch_add(calls, Relaxed);
    if mapped_tiles != 0 {
        COUNTERS.tile_mapped.fetch_add(mapped_tiles, Relaxed);
    }
    if unmapped_tiles != 0 {
        COUNTERS.tile_unmapped.fetch_add(unmapped_tiles, Relaxed);
    }
    COUNTERS.tile_us.fetch_add(us, Relaxed);
}

/// Records a newly created D3D12 heap (or dedicated-heap texture fallback).
#[inline]
pub(crate) fn note_heap_alloc(bytes: u64, us: u64) {
    COUNTERS.heap_count.fetch_add(1, Relaxed);
    COUNTERS.heap_bytes.fetch_add(bytes, Relaxed);
    COUNTERS.heap_us.fetch_add(us, Relaxed);
}

/// Records a newly created D3D12 committed or placed resource.
#[inline]
pub(crate) fn note_resource_alloc(bytes: u64, us: u64) {
    COUNTERS.res_count.fetch_add(1, Relaxed);
    COUNTERS.res_bytes.fetch_add(bytes, Relaxed);
    COUNTERS.res_us.fetch_add(us, Relaxed);
}

/// Records a completed DirectStorage read request (called from `larp-hle`).
#[inline]
pub fn note_dstorage_read(bytes: u64, us: u64, ok: bool) {
    COUNTERS.ds_reads.fetch_add(1, Relaxed);
    if !ok {
        COUNTERS.ds_failed.fetch_add(1, Relaxed);
    }
    COUNTERS.ds_bytes.fetch_add(bytes, Relaxed);
    COUNTERS.ds_us.fetch_add(us, Relaxed);
}

/// Records a streaming pager refusal (budget or arena room).
#[inline]
pub(crate) fn note_pager_refusal(is_budget: bool, bytes: u64) {
    if is_budget {
        COUNTERS.pager_budget_count.fetch_add(1, Relaxed);
        COUNTERS.pager_budget_bytes.fetch_add(bytes, Relaxed);
    } else {
        COUNTERS.pager_room_count.fetch_add(1, Relaxed);
        COUNTERS.pager_room_bytes.fetch_add(bytes, Relaxed);
    }
}

/// Records an undone partial map in the streaming pager.
#[inline]
pub(crate) fn note_pager_map_undone() {
    COUNTERS.pager_maps_undone.fetch_add(1, Relaxed);
}

/// Records time spent in `VirtualAlloc` / `VirtualFree` inside the pager.
#[inline]
pub(crate) fn note_pager_vm(us: u64) {
    COUNTERS.pager_vm_us.fetch_add(us, Relaxed);
}

/// Thread-local state for the active outermost `ExecuteCommandLists` call.
/// Phase durations are accumulated across repeated sub-steps (e.g. multiple
/// command lists in a single submission) without any heap allocation or locks.
struct ExecuteState {
    depth: u32,
    started: Instant,
    phase: ExecutePhase,
    phase_started: Instant,
    phase_us: [u64; EXEC_PHASES],
}

impl ExecuteState {
    fn new(now: Instant) -> Self {
        Self {
            depth: 1,
            started: now,
            phase: ExecutePhase::QueueDetach,
            phase_started: now,
            phase_us: [0; EXEC_PHASES],
        }
    }

    #[inline]
    fn switch_to(&mut self, next: ExecutePhase, now: Instant) {
        let elapsed = now.saturating_duration_since(self.phase_started).as_micros() as u64;
        self.phase_us[self.phase as usize] = self.phase_us[self.phase as usize].saturating_add(elapsed);
        self.phase = next;
        self.phase_started = now;
    }

    fn finish(&mut self, now: Instant) -> (u64, ExecutePhase, u64) {
        let elapsed = now.saturating_duration_since(self.phase_started).as_micros() as u64;
        self.phase_us[self.phase as usize] = self.phase_us[self.phase as usize].saturating_add(elapsed);
        let total_us = now.saturating_duration_since(self.started).as_micros() as u64;
        let mut slowest_idx = 0usize;
        let mut slowest_us = 0u64;
        for (i, &us) in self.phase_us.iter().enumerate() {
            if us > slowest_us {
                slowest_us = us;
                slowest_idx = i;
            }
        }
        (total_us, ExecutePhase::from_u8(slowest_idx as u8), slowest_us)
    }
}

thread_local! {
    static EXEC_STATE: RefCell<Option<ExecuteState>> = const { RefCell::new(None) };
}

/// RAII scope guarding a title `ExecuteCommandLists` call.
pub(crate) struct ExecuteGuard {
    active: bool,
}

/// Begins tracking a title `ExecuteCommandLists` call on the current thread.
#[inline]
pub(crate) fn enter_execute() -> ExecuteGuard {
    if !enabled() {
        return ExecuteGuard { active: false };
    }
    EXEC_STATE.with(|slot| {
        let mut state = slot.borrow_mut();
        match state.as_mut() {
            Some(s) => s.depth = s.depth.saturating_add(1),
            None => *state = Some(ExecuteState::new(Instant::now())),
        }
    });
    ExecuteGuard { active: true }
}

/// Switches the active phase of the current thread's `ExecuteCommandLists`
/// call, if any. Cheap no-op when not inside a tracked `ExecuteCommandLists`.
#[inline]
pub(crate) fn execute_phase(phase: ExecutePhase) {
    EXEC_STATE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.switch_to(phase, Instant::now());
        }
    });
}

impl Drop for ExecuteGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let finished = EXEC_STATE.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let state = borrow.as_mut()?;
            state.depth = state.depth.saturating_sub(1);
            if state.depth == 0 {
                let res = state.finish(Instant::now());
                *borrow = None;
                Some(res)
            } else {
                None
            }
        });
        if let Some((total_us, slowest_phase, slowest_us)) = finished {
            record_execute(&COUNTERS, total_us, slowest_phase, slowest_us);
        }
    }
}

#[inline]
fn record_execute(counters: &Counters, total_us: u64, slowest_phase: ExecutePhase, slowest_us: u64) {
    counters.exec_calls.fetch_add(1, Relaxed);
    counters.exec_total_us.fetch_add(total_us, Relaxed);
    counters
        .exec_max_packed
        .fetch_max(pack_exec_max(total_us, slowest_phase, slowest_us), Relaxed);
}

/// Called once per presented frame with the present-to-present duration in
/// microseconds. Resets all per-frame counters and emits a single summary line
/// only when `frame_us` meets or exceeds `LARP_HITCH_MS`.
pub(crate) fn on_present(frame_us: u64) {
    let limit_ms = threshold_ms();
    if limit_ms == 0 {
        return;
    }
    let snap = COUNTERS.take();
    if frame_us < limit_ms.saturating_mul(1000) {
        return;
    }
    let line = format_hitch_line(crate::frame::current(), frame_us, limit_ms, &snap);
    tracing::warn!("{line}");
}

fn format_hitch_line(frame: u64, frame_us: u64, limit_ms: u64, s: &Snapshot) -> String {
    let mut out = String::with_capacity(384);
    let _ = write!(
        out,
        "hitch: frame #{frame} took {:.1} ms (>= {limit_ms} ms) | ",
        frame_us as f64 / 1e3
    );

    // 1. Longest ExecuteCommandLists call + slowest internal phase.
    if s.exec_calls > 0 {
        let (max_us, phase, phase_us) = unpack_exec_max(s.exec_max_packed);
        let _ = write!(
            out,
            "exec: {}x {:.1}ms (longest {:.1}ms, slowest phase {} {:.1}ms) | ",
            s.exec_calls,
            s.exec_total_us as f64 / 1e3,
            max_us as f64 / 1e3,
            phase.name(),
            phase_us as f64 / 1e3,
        );
    } else {
        out.push_str("exec: 0 | ");
    }

    // 2. Pipelines created or waited for, plus shader translation time.
    let created = s.pipe_blob_count + s.pipe_compile_count;
    let create_us = s.pipe_blob_us + s.pipe_compile_us;
    if s.pipe_waits == 0 && created == 0 && s.shader_translate_count == 0 {
        out.push_str("pipelines: 0 | ");
    } else {
        let _ = write!(
            out,
            "pipelines: wait {} ({:.1}ms, {} on-thread), create {} (blob {} {:.1}ms, compile {} {:.1}ms, total {:.1}ms)",
            s.pipe_waits,
            s.pipe_wait_us as f64 / 1e3,
            s.pipe_made_here,
            created,
            s.pipe_blob_count,
            s.pipe_blob_us as f64 / 1e3,
            s.pipe_compile_count,
            s.pipe_compile_us as f64 / 1e3,
            create_us as f64 / 1e3,
        );
        if s.shader_translate_count > 0 {
            let _ = write!(
                out,
                ", translate {} ({:.1}ms)",
                s.shader_translate_count,
                s.shader_translate_us as f64 / 1e3
            );
        }
        out.push_str(" | ");
    }

    // 3. GPU copies / transfers (MB and ms).
    let total_copy_bytes: u64 = s.copy_bytes.iter().sum();
    let total_copy_us: u64 = s.copy_us.iter().sum();
    if total_copy_bytes == 0 && total_copy_us == 0 {
        out.push_str("gpu_xfer: 0 MB | ");
    } else {
        let _ = write!(
            out,
            "gpu_xfer: {:.2} MB in {:.1}ms (",
            total_copy_bytes as f64 / (1024.0 * 1024.0),
            total_copy_us as f64 / 1e3,
        );
        let mut first = true;
        for i in 0..COPY_KINDS {
            if s.copy_bytes[i] == 0 && s.copy_us[i] == 0 {
                continue;
            }
            if !first {
                out.push_str(", ");
            }
            first = false;
            let _ = write!(
                out,
                "{}={:.2}MB/{:.1}ms",
                COPY_NAMES[i],
                s.copy_bytes[i] as f64 / (1024.0 * 1024.0),
                s.copy_us[i] as f64 / 1e3,
            );
        }
        out.push_str(") | ");
    }

    // 4. Fence waits (by owner / reason).
    let total_fence_us: u64 = s.fence_us.iter().sum();
    let total_fence_n: u64 = s.fence_count.iter().sum();
    if total_fence_n == 0 {
        out.push_str("fences: 0 | ");
    } else {
        let _ = write!(out, "fences: {:.1}ms (", total_fence_us as f64 / 1e3);
        let mut first = true;
        for i in 0..FENCE_WAITS {
            if s.fence_count[i] == 0 {
                continue;
            }
            if !first {
                out.push_str(", ");
            }
            first = false;
            let _ = write!(
                out,
                "{}={}x {:.1}ms",
                FENCE_NAMES[i],
                s.fence_count[i],
                s.fence_us[i] as f64 / 1e3,
            );
        }
        out.push_str(") | ");
    }

    // 5. Tile mappings (UpdateTileMappings).
    if s.tile_calls == 0 {
        out.push_str("tiles: 0 | ");
    } else {
        let _ = write!(
            out,
            "tiles: {} calls ({} map, {} unmap, {:.1}ms) | ",
            s.tile_calls,
            s.tile_mapped,
            s.tile_unmapped,
            s.tile_us as f64 / 1e3,
        );
    }

    // 6. Heap / new resource allocations.
    if s.heap_count == 0 && s.res_count == 0 {
        out.push_str("allocs: 0 | ");
    } else {
        let _ = write!(
            out,
            "allocs: {} heaps ({:.1}MB, {:.1}ms), {} res ({:.1}MB, {:.1}ms) | ",
            s.heap_count,
            s.heap_bytes as f64 / (1024.0 * 1024.0),
            s.heap_us as f64 / 1e3,
            s.res_count,
            s.res_bytes as f64 / (1024.0 * 1024.0),
            s.res_us as f64 / 1e3,
        );
    }

    // 7. DirectStorage reads.
    if s.ds_reads == 0 {
        out.push_str("dstorage: 0 | ");
    } else {
        let _ = write!(
            out,
            "dstorage: {} reads ({:.2}MB, {:.1}ms",
            s.ds_reads,
            s.ds_bytes as f64 / (1024.0 * 1024.0),
            s.ds_us as f64 / 1e3,
        );
        if s.ds_failed > 0 {
            let _ = write!(out, ", {} fail", s.ds_failed);
        }
        out.push_str(") | ");
    }

    // 8. Pager refusals (& VM commit/decommit time).
    let refused = s.pager_budget_count + s.pager_room_count;
    if refused == 0 && s.pager_maps_undone == 0 && s.pager_vm_us == 0 {
        out.push_str("pager: 0");
    } else {
        let _ = write!(
            out,
            "pager: refused {} (budget {} {:.1}MB, room {} {:.1}MB), undone {}, vm {:.1}ms",
            refused,
            s.pager_budget_count,
            s.pager_budget_bytes as f64 / (1024.0 * 1024.0),
            s.pager_room_count,
            s.pager_room_bytes as f64 / (1024.0 * 1024.0),
            s.pager_maps_undone,
            s.pager_vm_us as f64 / 1e3,
        );
    }

    out
}

#[cfg(test)]
pub(crate) fn verify_all_invariants() {
    tests::threshold_parser_defaults_trims_and_disables_on_zero();
    tests::exec_max_packing_preserves_longest_call_and_slowest_phase();
    tests::execute_state_accumulates_repeated_phases_for_slowest();
    tests::counters_take_resets_all_fields_and_formats_single_line();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    pub(super) fn threshold_parser_defaults_trims_and_disables_on_zero() {
        assert_eq!(parse_threshold_ms(None), DEFAULT_THRESHOLD_MS);
        assert_eq!(parse_threshold_ms(Some("")), DEFAULT_THRESHOLD_MS);
        assert_eq!(parse_threshold_ms(Some("bogus")), DEFAULT_THRESHOLD_MS);
        assert_eq!(parse_threshold_ms(Some("0")), 0);
        assert_eq!(parse_threshold_ms(Some(" 150 ")), 150);
        assert_eq!(parse_threshold_ms(Some("9999999")), 600_000);
    }

    #[test]
    pub(super) fn exec_max_packing_preserves_longest_call_and_slowest_phase() {
        let a = pack_exec_max(120_000, ExecutePhase::TextureSend, 85_000);
        let b = pack_exec_max(650_000, ExecutePhase::BlockedWait, 590_000);
        let c = pack_exec_max(400_000, ExecutePhase::SparseSend, 380_000);

        let slot = AtomicU64::new(0);
        slot.fetch_max(a, Relaxed);
        slot.fetch_max(b, Relaxed);
        slot.fetch_max(c, Relaxed);

        assert_eq!(
            unpack_exec_max(slot.load(Relaxed)),
            (650_000, ExecutePhase::BlockedWait, 590_000)
        );
    }

    #[test]
    pub(super) fn execute_state_accumulates_repeated_phases_for_slowest() {
        let t0 = Instant::now();
        let mut s = ExecuteState::new(t0);
        s.switch_to(ExecutePhase::Steps, t0 + Duration::from_millis(5));
        s.switch_to(ExecutePhase::Preludes, t0 + Duration::from_millis(25));
        s.switch_to(ExecutePhase::Steps, t0 + Duration::from_millis(30));
        s.switch_to(ExecutePhase::HostExecute, t0 + Duration::from_millis(70));
        let (total_us, slowest, slowest_us) = s.finish(t0 + Duration::from_millis(85));

        assert_eq!(total_us, 85_000);
        // Steps ran twice: 20 ms + 40 ms = 60 ms total, beating HostExecute (15 ms).
        assert_eq!(slowest, ExecutePhase::Steps);
        assert_eq!(slowest_us, 60_000);
    }

    #[test]
    pub(super) fn counters_take_resets_all_fields_and_formats_single_line() {
        let c = Counters::new();
        c.pipe_waits.fetch_add(2, Relaxed);
        c.pipe_made_here.fetch_add(1, Relaxed);
        c.pipe_wait_us.fetch_add(120_000, Relaxed);
        c.pipe_blob_count.fetch_add(3, Relaxed);
        c.pipe_blob_us.fetch_add(45_000, Relaxed);
        c.pipe_compile_count.fetch_add(1, Relaxed);
        c.pipe_compile_us.fetch_add(90_000, Relaxed);
        c.copy_bytes[CopyKind::Textures as usize].fetch_add(16 << 20, Relaxed);
        c.copy_us[CopyKind::Textures as usize].fetch_add(35_000, Relaxed);
        c.fence_count[FenceWait::RelayRead as usize].fetch_add(2, Relaxed);
        c.fence_us[FenceWait::RelayRead as usize].fetch_add(410_000, Relaxed);
        c.tile_calls.fetch_add(4, Relaxed);
        c.tile_mapped.fetch_add(16, Relaxed);
        c.tile_unmapped.fetch_add(8, Relaxed);
        c.tile_us.fetch_add(18_500, Relaxed);
        c.heap_count.fetch_add(1, Relaxed);
        c.heap_bytes.fetch_add(64 << 20, Relaxed);
        c.heap_us.fetch_add(52_000, Relaxed);
        c.res_count.fetch_add(5, Relaxed);
        c.res_bytes.fetch_add(10 << 20, Relaxed);
        c.res_us.fetch_add(11_000, Relaxed);
        c.ds_reads.fetch_add(7, Relaxed);
        c.ds_bytes.fetch_add(8 << 20, Relaxed);
        c.ds_us.fetch_add(95_000, Relaxed);
        c.pager_budget_count.fetch_add(2, Relaxed);
        c.pager_budget_bytes.fetch_add(4 << 20, Relaxed);
        c.pager_maps_undone.fetch_add(1, Relaxed);
        c.pager_vm_us.fetch_add(22_000, Relaxed);
        record_execute(&c, 612_000, ExecutePhase::BlockedWait, 410_000);

        let snap = c.take();
        let line = format_hitch_line(42, 813_700, 300, &snap);

        assert!(!line.contains('\n'), "hitch report must stay on a single line: {line}");
        assert!(line.contains("hitch: frame #42 took 813.7 ms (>= 300 ms)"));
        assert!(line.contains("longest 612.0ms, slowest phase blocked_wait 410.0ms"));
        assert!(line.contains("pipelines: wait 2 (120.0ms, 1 on-thread), create 4 (blob 3 45.0ms, compile 1 90.0ms"));
        assert!(line.contains("gpu_xfer: 16.00 MB in 35.0ms (tex=16.00MB/35.0ms)"));
        assert!(line.contains("fences: 410.0ms (relay_read=2x 410.0ms)"));
        assert!(line.contains("tiles: 4 calls (16 map, 8 unmap, 18.5ms)"));
        assert!(line.contains("allocs: 1 heaps (64.0MB, 52.0ms), 5 res (10.0MB, 11.0ms)"));
        assert!(line.contains("dstorage: 7 reads (8.00MB, 95.0ms)"));
        assert!(line.contains("pager: refused 2 (budget 2 4.0MB, room 0 0.0MB), undone 1, vm 22.0ms"));

        // Second drain must be completely zeroed.
        let empty = c.take();
        assert_eq!(empty.exec_calls, 0);
        assert_eq!(empty.pipe_waits, 0);
        assert_eq!(empty.ds_reads, 0);
        assert_eq!(empty.pager_budget_count, 0);
    }
}
