//! Runtime buffers and indirect-dispatch preparation for compute-emulated mesh
//! shaders (`larp_shader::emit::MeshEmu`).
//!
//! Each emulated mesh draw runs two passes on the same command list:
//! 1. The translated mesh compute shader (`cs_6_6`) writes packed primitive
//!    indices, vertex attributes, and primitive attributes into `slot.output`.
//! 2. A generated unpack vertex shader (`vs_6_6`) paired with the title's pixel
//!    shader (`ps_6_6`) reads `slot.output` as a raw SRV and rasterizes the
//!    triangles via `DrawInstanced` (or `ExecuteIndirect` for indirect mesh
//!    dispatches).

mod record;

use record::{PrepBindings, unchanged_extra};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Lightweight per-interval counters for `LARP_LOG=info` profiling.
pub(crate) static STAT_DIRECT_BATCH: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_DIRECT_IMM: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_INDIRECT_BATCH: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_INDIRECT_IMM: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_SHADOW_SKIP: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FLUSH_ITEMS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_DIRECT_GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_DIRECT_VERTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_DIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_INDIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_WIDE: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_FAST_WIDE_CAP_MISS: AtomicU64 = AtomicU64::new(0);
static STAT_INDEXED_UNPACK: AtomicU64 = AtomicU64::new(0);
static STAT_PREP_SKIPPED: AtomicU64 = AtomicU64::new(0);
static STAT_SCOPED_BARRIERS: AtomicU64 = AtomicU64::new(0);
static STAT_GLOBAL_BARRIERS: AtomicU64 = AtomicU64::new(0);
static STAT_PREP_ROOT_ELIDED: AtomicU64 = AtomicU64::new(0);
static STAT_EXTRA_ROOT_ELIDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static STAT_ARENA_OVERFLOW: AtomicU64 = AtomicU64::new(0);

/// Logs per-frame mesh emulation breakdown alongside `host.rs`'s 5s FPS summary.
pub(crate) fn report(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let db = STAT_DIRECT_BATCH.swap(0, Ordering::Relaxed);
    let di = STAT_DIRECT_IMM.swap(0, Ordering::Relaxed);
    let ib = STAT_INDIRECT_BATCH.swap(0, Ordering::Relaxed);
    let ii = STAT_INDIRECT_IMM.swap(0, Ordering::Relaxed);
    let sk = STAT_SHADOW_SKIP.swap(0, Ordering::Relaxed);
    let fl = STAT_FLUSHES.swap(0, Ordering::Relaxed);
    let fi = STAT_FLUSH_ITEMS.swap(0, Ordering::Relaxed);
    let dg = STAT_DIRECT_GROUPS.swap(0, Ordering::Relaxed);
    let dv = STAT_DIRECT_VERTS.swap(0, Ordering::Relaxed);
    let fd = STAT_FAST_DIRECT.swap(0, Ordering::Relaxed);
    let fi_fast = STAT_FAST_INDIRECT.swap(0, Ordering::Relaxed);
    let fast_wide = STAT_FAST_WIDE.swap(0, Ordering::Relaxed);
    let fast_wide_cap_miss = STAT_FAST_WIDE_CAP_MISS.swap(0, Ordering::Relaxed);
    let indexed = STAT_INDEXED_UNPACK.swap(0, Ordering::Relaxed);
    let prep_skipped = STAT_PREP_SKIPPED.swap(0, Ordering::Relaxed);
    let scoped = STAT_SCOPED_BARRIERS.swap(0, Ordering::Relaxed);
    let global = STAT_GLOBAL_BARRIERS.swap(0, Ordering::Relaxed);
    let prep_root = STAT_PREP_ROOT_ELIDED.swap(0, Ordering::Relaxed);
    let extra_root = STAT_EXTRA_ROOT_ELIDED.swap(0, Ordering::Relaxed);
    let arena_ovf = STAT_ARENA_OVERFLOW.swap(0, Ordering::Relaxed);
    if db + di + ib + ii + sk + fl == 0 {
        return;
    }
    let active = (NEXT_EMU_ID.load(Ordering::Relaxed) as usize).min(MAX_EMU_PIPELINES);
    let mut hwm_seen = 0u32;
    let mut hwm_wide = 0u32;
    let mut hwm_max = 0u32;
    for slot in &PIPELINE_HWM[..active] {
        let v = slot.load(Ordering::Relaxed);
        if v > 0 {
            hwm_seen += 1;
            if v > 1024 { hwm_wide += 1; }
            if v > hwm_max { hwm_max = v; }
        }
    }
    let avg_batch = if fl > 0 { fi as f64 / fl as f64 } else { 0.0 };
    tracing::info!(
        "mesh_emu/frame: direct={:.0} (batch {:.0}, imm {:.0}), indirect={:.0} (batch {:.0}, imm {:.0}), flushes={:.0} (avg_batch={:.1}, arena_ovf={:.0}), hwm_seen={} (gt1k={}, max={}), shadow_skip={:.0}, direct_groups={:.0}, direct_Mverts={:.2}, fast_direct={:.0}, fast_indirect={:.0}, fast_wide={:.2}, fast_wide_cap_miss={:.2}, indexed_unpack={:.0}, prep_skipped={:.0}, scoped_barriers={:.0}, global_barriers={:.0}, prep_root_elided={:.0}, extra_root_elided={:.0}",
        (db + di) as f64 / frames,
        db as f64 / frames,
        di as f64 / frames,
        (ib + ii) as f64 / frames,
        ib as f64 / frames,
        ii as f64 / frames,
        fl as f64 / frames,
        avg_batch,
        arena_ovf as f64 / frames,
        hwm_seen,
        hwm_wide,
        hwm_max,
        sk as f64 / frames,
        dg as f64 / frames,
        (dv as f64 / frames) / 1_000_000.0,
        fd as f64 / frames,
        fi_fast as f64 / frames,
        fast_wide as f64 / frames,
        fast_wide_cap_miss as f64 / frames,
        indexed as f64 / frames,
        prep_skipped as f64 / frames,
        scoped as f64 / frames,
        global as f64 / frames,
        prep_root as f64 / frames,
        extra_root as f64 / frames,
    );
}

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{Host, host};

/// Maximum number of output buffer slots in the ring.
pub(crate) const RING: usize = 64;

/// Maximum number of mesh groups tracked in `slot_map` per indirect batch.
pub(crate) const MAX_GROUP_CAP: u32 = 4096;

/// Byte offset of `D3D12_DISPATCH_ARGUMENTS` inside `Slot::indirect`.
pub(crate) const INDIRECT_DISPATCH_OFFSET: u64 = 0;

/// Byte offset of `D3D12_DRAW_ARGUMENTS` inside `Slot::indirect`.
pub(crate) const INDIRECT_DRAW_OFFSET: u64 = 16;

/// Byte offset of `D3D12_DISPATCH_ARGUMENTS` for `COMPACT` inside `Slot::indirect`.
pub(crate) const INDIRECT_COMPACT_DISPATCH_OFFSET: u64 = 32;

/// Byte offset of compacted `u32` vertex IDs inside `Slot::compact` (bytes `0..20`
/// hold `D3D12_DRAW_INDEXED_ARGUMENTS`, byte `20` holds `total_prims`).
pub(crate) const COMPACT_IB_OFFSET: u64 = 32;

/// Combined read-only state for `Slot::compact` during Phase 3 (`IASetIndexBuffer` + `ExecuteIndirect`).
pub(crate) const COMPACT_READ_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_INDEX_BUFFER.0 | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0,
);

/// Fallback per-slot sizes for the compacted index buffer (`Slot::compact`).
const COMPACT_FALLBACK_SIZES: &[u64] = &[2 << 20, 1 << 20, 512 << 10];

/// Maximum number of rotating output arenas (must fit in a `u8` bitmask).
pub(crate) const ARENA_COUNT: usize = 6;

/// Stride per slot inside `Arena::indirect` (`64 * 64 = 4096` bytes total per arena).
pub(crate) const ARENA_INDIRECT_STRIDE: u64 = 64;

/// Byte alignment for each bump-allocated draw slice inside an output arena.
pub(crate) const ARENA_ALIGN: u64 = 256;

/// Maximum number of emulated mesh pipelines tracked in the GPU high-water mark table.
pub(crate) const MAX_EMU_PIPELINES: usize = 16384;

/// Byte size of the GPU high-water mark table (`MAX_EMU_PIPELINES * u32`).
const HWM_BYTES: u64 = (MAX_EMU_PIPELINES * 4) as u64;

static NEXT_EMU_ID: AtomicU32 = AtomicU32::new(1);
static PIPELINE_HWM: [AtomicU32; MAX_EMU_PIPELINES] = [const { AtomicU32::new(0) }; MAX_EMU_PIPELINES];

pub(crate) fn alloc_emu_id() -> u32 {
    let id = NEXT_EMU_ID.fetch_add(1, Ordering::Relaxed);
    id.min((MAX_EMU_PIPELINES - 1) as u32)
}

pub(crate) fn adaptive_wide_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("LARP_MESH_ADAPTIVE").as_deref(), Ok("0" | "false" | "off")))
}

#[inline]
pub(crate) fn align_arena(bytes: u64) -> u64 {
    bytes.max(ARENA_ALIGN).next_multiple_of(ARENA_ALIGN)
}

#[inline]
pub(crate) fn direct_bytes(groups: u32, group_bytes: u32) -> u64 {
    align_arena(u64::from(groups).saturating_mul(u64::from(group_bytes)))
}

/// One large rotating output+indirect buffer pair shared by all draws in a batch.
pub(crate) struct Arena {
    pub(crate) output: ID3D12Resource,
    pub(crate) output_va: u64,
    pub(crate) indirect: ID3D12Resource,
    pub(crate) indirect_va: u64,
}

/// One set of per-draw indirect/compact GPU buffers used by an emulated mesh draw.
pub(crate) struct Slot {
    pub(crate) index: usize,
    pub(crate) indirect: ID3D12Resource,
    pub(crate) indirect_va: u64,
    pub(crate) slot_map: ID3D12Resource,
    pub(crate) slot_map_va: u64,
    pub(crate) compact: ID3D12Resource,
    pub(crate) compact_va: u64,
}

/// Shared host-side resources for emulated mesh shader execution.
pub(crate) struct Buffers {
    pub(crate) arenas: Vec<Arena>,
    pub(crate) arena_bytes: u64,
    pub(crate) next_arena: AtomicUsize,
    pub(crate) slots: Vec<Slot>,
    pub(crate) next: AtomicUsize,
    pub(crate) output_bytes: u64,
    pub(crate) compact_bytes: u64,
    pub(crate) hwm_gpu: ID3D12Resource,
    pub(crate) hwm_gpu_va: u64,
    pub(crate) hwm_readback: [ID3D12Resource; 2],
    hwm_ptrs: [*const u32; 2],
    hwm_fences: [AtomicU64; 2],
    hwm_copy_due: AtomicU8,
    hwm_next_slot: AtomicU8,
    pub(crate) prep_root: ID3D12RootSignature,
    pub(crate) prep_pso: ID3D12PipelineState,
    pub(crate) prep_fast_root: ID3D12RootSignature,
    pub(crate) prep_fast_pso: ID3D12PipelineState,
    prep_compact: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    compact: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    pub(crate) ordered_index: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    /// Permanent zeroed upload-heap (`GENERIC_READ`) buffer bound as the unused
    /// `slot_map` SRV during direct dispatches and `single_fast` indirect draws
    /// so `slot.slot_map` is never implicitly promoted on those paths.
    #[allow(dead_code)]
    dummy_srv: ID3D12Resource,
    pub(crate) dummy_srv_va: u64,
    pub(crate) dispatch_sig: ID3D12CommandSignature,
    pub(crate) draw_sig: ID3D12CommandSignature,
    pub(crate) draw_indexed_sig: ID3D12CommandSignature,
}

// SAFETY: D3D12 resources, root signatures, PSOs and command signatures are
// free-threaded; `next` is atomic.
unsafe impl Send for Buffers {}
unsafe impl Sync for Buffers {}

impl Buffers {
    /// Selects the next rotating output arena index.
    pub(crate) fn next_arena(&self) -> usize {
        self.next_arena.fetch_add(1, Ordering::Relaxed) % self.arenas.len()
    }

    pub(crate) fn arena_count(&self) -> usize {
        self.arenas.len()
    }

    pub(crate) fn arena(&self, i: usize) -> &Arena {
        &self.arenas[i]
    }

    /// Selects the next ring slot.
    pub(crate) fn next_slot(&self) -> &Slot {
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        &self.slots[i]
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn slot(&self, i: usize) -> &Slot {
        &self.slots[i]
    }

    /// Maximum number of mesh threadgroups that fit into one draw's baseline
    /// output slice (`8 MiB` unless overridden) for a shader whose per-group
    /// slice is `group_bytes` bytes. Used by `slot_map` paths (`<= MAX_GROUP_CAP`).
    pub(crate) fn group_cap(&self, group_bytes: u32) -> u32 {
        let limit = *GROUP_CAP.get_or_init(|| {
            std::env::var("LARP_MESH_EMU_GROUP_CAP").ok()
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(MAX_GROUP_CAP)
                .min(MAX_GROUP_CAP)
        });
        let bytes = self.output_bytes.min(8 << 20);
        bounded_group_cap(bytes, group_bytes, limit)
    }

    /// Adaptive single-dispatch `(group_cap, reserved_bytes)` for `single_fast`
    /// indirect draws using GPU high-water mark feedback. Gives small pipelines
    /// compact arena slices (256 KiB–2 MiB) so batches stay full while giving
    /// large pipelines full 32 MiB (4x wide) single-dispatch anti-flicker coverage.
    pub(crate) fn indirect_single_budget(&self, emu_id: u32, group_bytes: u32) -> (u32, u64) {
        let hwm = if adaptive_wide_enabled() && (emu_id as usize) < MAX_EMU_PIPELINES {
            PIPELINE_HWM[emu_id as usize].load(Ordering::Relaxed)
        } else {
            0
        };
        adaptive_indirect_budget(self.output_bytes, group_bytes, hwm, adaptive_wide_enabled())
    }

    pub(crate) fn claim_hwm_copy(&self) -> Option<u8> {
        let cur = self.hwm_copy_due.load(Ordering::Relaxed);
        if cur == u8::MAX {
            return None;
        }
        self.hwm_copy_due
            .compare_exchange(cur, u8::MAX, Ordering::AcqRel, Ordering::Relaxed)
            .ok()
    }

    pub(crate) fn mark_hwm_copied(&self, slot: u8, fence: u64) {
        if (slot as usize) < 2 {
            self.hwm_fences[slot as usize].store(fence, Ordering::Release);
        }
    }

    pub(crate) fn poll_hwm(&self, completed: u64) {
        if !adaptive_wide_enabled() {
            return;
        }
        let active = (NEXT_EMU_ID.load(Ordering::Relaxed) as usize).min(MAX_EMU_PIPELINES);
        for s in 0..2 {
            let f = self.hwm_fences[s].load(Ordering::Acquire);
            if f != 0 && completed >= f {
                // SAFETY: `hwm_ptrs[s]` is persistently mapped for `MAX_EMU_PIPELINES` u32s
                // and the GPU copy for this slot completed before `completed`.
                let slice = unsafe { std::slice::from_raw_parts(self.hwm_ptrs[s], active) };
                for (id, &val) in slice.iter().enumerate() {
                    if val != 0 {
                        PIPELINE_HWM[id].fetch_max(val, Ordering::Relaxed);
                    }
                }
                self.hwm_fences[s].store(0, Ordering::Release);
            }
        }
        // Request one new async copy if none is queued and a readback slot is free.
        if self.hwm_copy_due.load(Ordering::Relaxed) == u8::MAX {
            let s = self.hwm_next_slot.load(Ordering::Relaxed) & 1;
            if self.hwm_fences[s as usize].load(Ordering::Acquire) == 0 {
                self.hwm_next_slot.store(s ^ 1, Ordering::Relaxed);
                let _ = self.hwm_copy_due.compare_exchange(u8::MAX, s, Ordering::AcqRel, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn fast_group_cap(&self, info: &larp_shader::emit::MeshEmu) -> u32 {
        // Keep ordinary fast-path dispatch sizing unchanged when the wide
        // experiment has a larger backing allocation.
        fast_index_capacity(self.compact_bytes.min(COMPACT_FALLBACK_SIZES[0]),
            info.max_primitives, self.group_cap(info.fast_group_bytes()))
    }

}

pub(crate) fn adaptive_indirect_budget(
    max_output_bytes: u64,
    group_bytes: u32,
    hwm: u32,
    adaptive: bool,
) -> (u32, u64) {
    if group_bytes == 0 || max_output_bytes == 0 {
        return (0, ARENA_ALIGN);
    }
    let gb = u64::from(group_bytes);
    let max_cap = (max_output_bytes / gb).min(u64::from(MAX_GROUP_CAP * 4)).max(1) as u32;
    if !adaptive {
        let base_bytes = max_output_bytes.min(8 << 20);
        let cap = (base_bytes / gb).min(u64::from(MAX_GROUP_CAP)).max(1) as u32;
        return (cap, align_arena(u64::from(cap) * gb));
    }
    let target_bytes = if hwm == 0 {
        // Unseen pipeline on frame 1: start at 2 MiB so batches stay full while
        // still giving generous initial headroom before the first GPU readback.
        (2 << 20).min(max_output_bytes)
    } else {
        // Observed GPU high-water mark: 1.25x headroom (at least +32 groups),
        // rounded up to 64 KiB within [128 KiB, max_output_bytes (32 MiB)].
        // Avoids next_power_of_two() 2x-4x arena bloat so batches never overflow.
        let headroom = hwm.saturating_add((hwm / 4).max(32));
        let raw = u64::from(headroom).saturating_mul(gb);
        raw.next_multiple_of(64 << 10).clamp(128 << 10, max_output_bytes)
    };
    let cap = (target_bytes / gb).min(u64::from(max_cap)).max(1) as u32;
    let reserve = align_arena(u64::from(cap).saturating_mul(gb)).min(max_output_bytes);
    (cap, reserve)
}

fn bounded_group_cap(output_bytes: u64, group_bytes: u32, limit: u32) -> u32 {
    if group_bytes == 0 {
        return 0;
    }
    (output_bytes / u64::from(group_bytes)).min(u64::from(limit.min(MAX_GROUP_CAP))) as u32
}

static BUFFERS: OnceLock<Option<Buffers>> = OnceLock::new();
static GROUP_CAP: OnceLock<u32> = OnceLock::new();

/// Returns the shared mesh-emulation buffers, creating them on first use.
pub(crate) fn buffers() -> Option<&'static Buffers> {
    BUFFERS.get_or_init(|| create_buffers(host()?)).as_ref()
}

/// Stack-backed inline list with heap spill only when `len > N`.
/// Eliminates ~70,000 per-frame `Vec` heap allocations in `PendingMeshDraw`.
#[derive(Clone)]
pub(crate) enum InlineList<T: Copy + Default, const N: usize> {
    Inline { buf: [T; N], len: u8 },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> InlineList<T, N> {
    pub(crate) fn new() -> Self {
        Self::Inline { buf: [T::default(); N], len: 0 }
    }

    pub(crate) fn with_zeros(len: usize) -> Self {
        if len <= N {
            Self::Inline { buf: [T::default(); N], len: len as u8 }
        } else {
            Self::Heap(vec![T::default(); len])
        }
    }

    pub(crate) fn push(&mut self, value: T) {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n < N {
                    buf[n] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N * 2);
                    v.extend_from_slice(&buf[..n]);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..usize::from(*len)],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// Pre-resolved root arguments for one shader stage inside a deferred
/// emulated mesh draw batch (`PendingMeshDraw`). All title CPU memory reads
/// (descriptor tables, dynamic constant buffers, view addresses) happen at
/// draw-recording time so deferring GPU command emission is 100% exact.
#[derive(Clone)]
pub(crate) struct ResolvedStage {
    pub(crate) user_data: Option<(u32, InlineList<u32, 16>)>,
    /// `(root_param_index, kind: 0=CBV 1=SRV 2=Table, gpu_va_or_handle)`
    pub(crate) views: InlineList<(u32, u8, u64), 8>,
}

fn bind_prep<const N: usize>(
    list: &ID3D12GraphicsCommandList,
    bindings: &mut PrepBindings<N>,
    constants: [u32; N],
    count: u32,
    source: u64,
) -> u64 {
    let (write_constants, write_source) = bindings.update(constants, source);
    unsafe {
        if write_constants {
            list.SetComputeRoot32BitConstants(0, count, constants.as_ptr().cast(), 0);
        }
        if write_source {
            list.SetComputeRootShaderResourceView(1, source);
        }
    }
    u64::from(!write_constants) + u64::from(!write_source)
}

fn same_user_data(a: &ResolvedStage, b: &ResolvedStage) -> bool {
    match (&a.user_data, &b.user_data) {
        (Some((ap, av)), Some((bp, bv))) => ap == bp && av.as_slice() == bv.as_slice(),
        (None, None) => true,
        _ => false,
    }
}

fn changed_view(previous: Option<&[(u32, u8, u64)]>, index: usize, current: &(u32, u8, u64)) -> bool {
    previous.and_then(|v| v.get(index)) != Some(current)
}

fn same_stage_bindings(a: &ResolvedStage, b: &ResolvedStage) -> bool {
    same_user_data(a, b) && a.views.as_slice() == b.views.as_slice()
}

fn same_gfx_bindings(a: &GfxBindings, b: &GfxBindings) -> bool {
    let a = a.as_slice();
    let b = b.as_slice();
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_stage_bindings(a, b))
}

/// Inline container for the 0..2 graphics stages (usually 1 PS) of a batched mesh draw.
#[derive(Clone)]
pub(crate) enum GfxBindings {
    Zero,
    One(ResolvedStage),
    Many(Vec<ResolvedStage>),
}

impl GfxBindings {
    pub(crate) fn push(&mut self, stage: ResolvedStage) {
        match std::mem::replace(self, Self::Zero) {
            Self::Zero => *self = Self::One(stage),
            Self::One(first) => *self = Self::Many(vec![first, stage]),
            Self::Many(mut v) => {
                v.push(stage);
                *self = Self::Many(v);
            }
        }
    }

    pub(crate) fn as_slice(&self) -> &[ResolvedStage] {
        match self {
            Self::Zero => &[],
            Self::One(s) => std::slice::from_ref(s),
            Self::Many(v) => v.as_slice(),
        }
    }
}

/// One deferred emulated mesh draw (direct `DispatchMesh` or `single_fast`
/// indirect `ExecuteIndirect`) queued on a `HostList` for 3-phase batched
/// execution (`N脳 PREP_FAST` -> 1 barrier -> `N脳 mesh CS` -> 1 barrier ->
/// `N脳 unpack VS + PS`).
/// Deferred rasterizer / output-merger state change recorded while an emulated
/// mesh batch is open so viewport, scissor, stencil, blend, and depth-bounds
/// updates never force a Compute<->Graphics pipeline flush.
pub(crate) enum OmChange {
    Viewports(Vec<D3D12_VIEWPORT>),
    Scissors(Vec<windows::Win32::Foundation::RECT>),
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    DepthBounds(f32, f32),
}

fn apply_om(list: &crate::host::HostList, changes: &[OmChange]) {
    for change in changes {
        match change {
            OmChange::Viewports(v) => crate::draw::viewports(list, v),
            OmChange::Scissors(r) => crate::draw::scissors(list, r),
            OmChange::BlendFactor(f) => crate::draw::blend_factor(list, f.as_ref()),
            OmChange::StencilRef(r) => crate::draw::stencil_ref(list, *r),
            OmChange::DepthBounds(min, max) => crate::draw::depth_bounds(list, *min, *max),
        }
    }
}

pub(crate) struct PendingMeshDraw {
    pub(crate) slot_index: usize,
    pub(crate) arena_index: usize,
    pub(crate) output_va: u64,
    pub(crate) output_bytes: u64,
    pub(crate) emu_id: u32,
    /// Non-zero for direct `DispatchMesh` (skips `PREP_FAST` and `slot.indirect`);
    /// 0 for `single_fast` indirect mesh dispatches.
    pub(crate) direct_groups: u32,
    /// First group for both mesh execution and indirect argument preparation.
    pub(crate) direct_base: u32,
    pub(crate) args_base: u64,
    pub(crate) args_resource: Option<ID3D12Resource>,
    pub(crate) args_off: u32,
    pub(crate) cap: u32,
    pub(crate) max_primitives: u32,
    pub(crate) group_bytes: u32,
    pub(crate) cs_pso: ID3D12PipelineState,
    pub(crate) pruned_outputs: bool,
    pub(crate) cs_root: ID3D12RootSignature,
    pub(crate) cs_uav_param: u32,
    pub(crate) cs_base_param: Option<u32>,
    pub(crate) cs_map_param: Option<u32>,
    pub(crate) cs_binding: ResolvedStage,
    pub(crate) gfx_pso: ID3D12PipelineState,
    pub(crate) indexed_pso: Option<ID3D12PipelineState>,
    pub(crate) max_vertices: u32,
    pub(crate) indexed_guard: Option<(u32, u32)>,
    pub(crate) fused_index_param: Option<u32>,
    pub(crate) gfx_root: ID3D12RootSignature,
    pub(crate) gfx_srv_param: u32,
    pub(crate) gfx_bindings: GfxBindings,
    pub(crate) pre_om: Vec<OmChange>,
    /// Pipeline name recorded only when `LARP_D3D12_DRED=1` (`None` during normal play).
    pub(crate) dred_label: Option<String>,
    pub(crate) profile_label: Option<String>,
}

#[inline]
pub(crate) fn note_dred(list: &crate::host::HostList, what: impl FnOnce() -> String) {
    if !crate::host::dred_on() {
        list.trace_close(what);
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    list.note_program(what);
    #[cfg(feature = "diagnostics")]
    list.note_op(what);
}

fn chunk_limit(value: Option<&str>) -> usize {
    match value {
        Some("1") => 65535, // Original full-range diagnostic.
        Some("2") => 2,
        Some("4") => 4,
        _ => 1,
    }
}

pub(crate) fn indirect_chunk_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| chunk_limit(std::env::var("LARP_MESH_INDIRECT_SPLIT").ok().as_deref()))
}

#[test]
fn bounded_mesh_chunks() {
    for (value, expected) in [(None, 1), (Some("0"), 1), (Some("1"), 16),
                              (Some("2"), 2), (Some("4"), 4), (Some("bad"), 1)] {
        let bases = indirect_chunk_bases(4096, true).take(chunk_limit(value));
        assert!(bases.eq((0..expected).map(|i| i * 4096)));
    }
}

pub(crate) fn indirect_chunk_bases(cap: u32, split: bool) -> impl Iterator<Item = u32> {
    let step = cap.max(1);
    let end = if split && cap != 0 { 65535 } else { 1 };
    (0..end).step_by(step as usize)
}

#[cfg(test)]
#[test]
fn indirect_chunks_preserve_group_ids() {
    for cap in [1u32, 7, 256, 4096, 65535] {
        assert_eq!(indirect_chunk_bases(cap, false).collect::<Vec<_>>(), [0]);
        for total in [0u32, 1, cap, 65534, 65535, 65536, u32::MAX] {
            let emitted: Vec<u32> = indirect_chunk_bases(cap, true)
                .flat_map(|base| {
                    let count = if total <= 65535 { total.saturating_sub(base).min(cap) } else { 0 };
                    base..base + count
                }).collect();
            let expected = if total <= 65535 { total } else { 0 };
            assert_eq!(emitted, (0..expected).collect::<Vec<_>>());
        }
    }
}

/// Parses `LARP_MESH_EMU_DEFER_PS_STORES`: enabled only for `"1"`, `"true"`,
/// or `"on"` (case-insensitive, trimmed); off when unset or anything else.
pub(crate) fn parse_defer_ps_stores(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    })
}

/// Returns whether emulated mesh draws with pixel-shader UAV stores may still
/// enter the 3-phase batched flush (`LARP_MESH_EMU_DEFER_PS_STORES=1`, default off).
pub(crate) fn defer_ps_stores_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_defer_ps_stores(
            std::env::var("LARP_MESH_EMU_DEFER_PS_STORES").ok().as_deref(),
        );
        if on {
            tracing::info!(
                "mesh_emu: deferring PS UAV stores into batched flush (LARP_MESH_EMU_DEFER_PS_STORES=1)"
            );
        }
        on
    })
}

/// Returns whether 3-phase emulated mesh batching is enabled (default: on).
pub(crate) fn batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| batch_enabled_for(std::env::var("LARP_MESH_EMU_BATCH").ok().as_deref()))
}

/// Returns whether GPU primitive stream compaction (`COMPACT` -> `DrawIndexedInstanced`)
/// is enabled (default: off on Volta because its 2 extra barriers add WFI drain latency;
/// set `LARP_MESH_EMU_COMPACT=1` to enable).
pub(crate) fn compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| compact_enabled_for(std::env::var("LARP_MESH_EMU_COMPACT").ok().as_deref()))
}

fn indexed_unpack_enabled_for(value: Option<&str>, batch: bool, compact: bool, wine: bool) -> bool {
    matches!(value, Some("1" | "2")) && (batch || compact) && !wine
}

pub(crate) fn indexed_unpack_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| indexed_unpack_enabled_for(std::env::var("LARP_MESH_EMU_INDEXED").ok().as_deref(),
        batch_enabled(), compact_enabled(), crate::host::on_wine()))
}

fn fused_index_enabled_for(value: Option<&str>, batch: bool, wine: bool, clear: bool) -> bool {
    value == Some("2") && batch && !wine && !clear
}

pub(crate) fn fused_index_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| fused_index_enabled_for(std::env::var("LARP_MESH_EMU_INDEXED").ok().as_deref(),
        batch_enabled(), crate::host::on_wine(), std::env::var_os("LARP_MESH_EMU_CLEAR").is_some_and(|v| v == "1")))
}

pub(crate) fn pipeline_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::cardzones::times()
        && std::env::var_os("LARP_CARD_MESH_PIPELINES").is_some_and(|v| v == "1"))
}

pub(crate) fn scoped_barriers_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LARP_MESH_SCOPED_BARRIERS").is_some_and(|v| v == "1"))
}

fn batch_args_barrier(list: &ID3D12GraphicsCommandList, items: &[PendingMeshDraw]) {
    if scoped_barriers_enabled() {
        let mut resources: [Option<&ID3D12Resource>; 8] = [None; 8];
        let mut count = 0;
        let mut known = true;
        for item in items.iter().filter(|item| item.direct_groups == 0) {
            let Some(res) = item.args_resource.as_ref() else {
                known = false;
                break;
            };
            if unsafe { res.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
                continue;
            }
            let raw = windows::core::Interface::as_raw(res);
            if resources[..count].iter().flatten().any(|r| windows::core::Interface::as_raw(*r) == raw) {
                continue;
            }
            if count == resources.len() {
                known = false;
                break;
            }
            resources[count] = Some(res);
            count += 1;
        }
        if known {
            scoped_uav_barriers(list, resources[..count].iter().flatten().copied());
            STAT_SCOPED_BARRIERS.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::mesh_scoped_barrier();
            return;
        }
    }
    uav_barrier_all(list);
    STAT_GLOBAL_BARRIERS.fetch_add(1, Ordering::Relaxed);
}

fn root_delta_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| root_delta_enabled_for(std::env::var("LARP_MESH_ROOT_DELTA").ok().as_deref()))
}

fn root_delta_enabled_for(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(crate) fn batch_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| batch_limit_for(std::env::var("LARP_MESH_EMU_BATCH_LIMIT").ok().as_deref()))
}

fn batch_enabled_for(value: Option<&str>) -> bool {
    value != Some("0")
}

fn compact_enabled_for(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(crate) fn queue_enabled_for(batch: bool, compact: bool) -> bool {
    batch || compact
}

fn batch_limit_for(value: Option<&str>) -> usize {
    value.and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| (1..=RING).contains(&v))
        .unwrap_or(RING)
}

fn gcn_fast_default(amd: bool, wave64: bool, dedicated: u64) -> bool {
    amd && wave64 && dedicated >= 7 << 30
}

fn fast_enabled_for(value: Option<&str>, wine: bool, clear: bool, auto: bool) -> bool {
    !wine && !clear && match value {
        Some("1") => true,
        None => auto,
        _ => false,
    }
}

fn fast_override() -> Option<&'static str> {
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    VALUE.get_or_init(|| std::env::var("LARP_MESH_FAST").ok()).as_deref()
}

pub(crate) fn fast_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = fast_override();
        let amd = larp_shader::emit::host_is_amd();
        let wave64 = larp_shader::emit::host_wave64_only();
        let dedicated = if amd && wave64 { host().map_or(0, |h| h.adapter_memory()) } else { 0 };
        let auto = gcn_fast_default(amd, wave64, dedicated);
        let enabled = fast_enabled_for(value, crate::host::on_wine(),
            std::env::var_os("LARP_MESH_EMU_CLEAR").is_some_and(|v| v == "1"), auto);
        tracing::info!(enabled, auto = enabled && value.is_none(), dedicated_mb = dedicated >> 20,
            "mesh fast: indexed vertex recomputation profile");
        enabled
    })
}

pub(crate) fn fast_wide_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_FAST_WIDE").is_none_or(|v| v == "1"))
}

pub(crate) fn fast_requires_minimal() -> bool {
    fast_override().is_none()
}

fn mesh_output_size_for(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.parse::<u64>().ok())
        .filter(|&mb| (2..=1024).contains(&mb))
        .map(|mb| mb << 20)
}

pub(crate) fn safe_indirect_count(available: u64, stride: u32, max: u32, offset: u32) -> u32 {
    if stride < 4 || stride % 4 != 0 || available < 4 || offset % 4 != 0 {
        return 0;
    }
    let stride = u64::from(stride);
    let last = u64::from(u32::MAX) - 3;
    let offset = u64::from(offset);
    if offset > last {
        return 0;
    }
    u64::from(max.min(4096))
        .min(1 + (available - 4) / stride)
        .min(1 + (last - offset) / stride) as u32
}

pub(crate) fn indirect_fast_cap(baseline: u32, fast: u32) -> Option<u32> {
    (baseline != 0 && fast >= baseline).then_some(fast)
}

/// Reuse the existing one-dispatch VS-recompute path only when it covers
/// exactly the same group range as the ordinary wide batch. A smaller
/// index or output buffer would otherwise silently drop visible geometry.
pub(crate) fn wide_fast_cap(
    indices_only: bool,
    paired_groups: u32,
    paired_dispatches: usize,
    fast_cap: u32,
) -> Option<u32> {
    (indices_only && paired_dispatches == 1 && paired_groups != 0 && fast_cap >= paired_groups)
        .then_some(paired_groups)
}

// The original fast cap models one narrow chunk. A wide draw is already
// restricted by paired_chunks to the exact baseline range and one X dispatch;
// use the actual slot bounds instead of also imposing that narrow cap.
pub(crate) fn wide_fast_storage_cap(
    output_bytes: u64,
    index_bytes: u64,
    group_bytes: u32,
    max_primitives: u32,
) -> u32 {
    let Some(output_groups) = output_bytes.checked_div(u64::from(group_bytes)) else {
        return 0;
    };
    fast_index_capacity(index_bytes, max_primitives, output_groups.min(65_535) as u32)
}

fn wide_fast_index_pool_size(wide_fast: bool, output_bytes: u64, baseline: u64) -> u64 {
    if wide_fast && output_bytes == 32 << 20 {
        baseline.max(8 << 20)
    } else {
        baseline
    }
}

pub(crate) fn fast_index_capacity(bytes: u64, max_primitives: u32, cap: u32) -> u32 {
    let stride = u64::from(max_primitives) * 12;
    if stride == 0 {
        return 0;
    }
    cap.min((bytes / stride).min(u64::from(u32::MAX) / stride) as u32)
}

pub(crate) fn compact_fits(bytes: u64, groups: u32, max_primitives: u32) -> bool {
    let indices = u64::from(groups) * u64::from(max_primitives);
    indices <= bytes.saturating_sub(COMPACT_IB_OFFSET) / 12
        && indices.div_ceil(128) <= 65535
}

pub(crate) fn skip_draw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_EMU_SKIP_DRAW").is_some_and(|v| v == "1"))
}

fn batch_before(mask: u64, slot: usize, used: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_STATES {
    if mask & (1u64 << slot) != 0 { used } else { D3D12_RESOURCE_STATE_COMMON }
}

#[test]
fn mesh_batch_before_tracks_high_slots_and_fresh_resources() {
    let used = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    assert_eq!(batch_before(1u64 << 63, 63, used), used);
    assert_eq!(batch_before(1u64 << 63, 31, used), D3D12_RESOURCE_STATE_COMMON);
    assert_eq!(batch_before(0, 0, used), D3D12_RESOURCE_STATE_COMMON);
}

fn mesh_batch_masks(items: impl Iterator<Item = (usize, bool, bool, bool)>, legacy: bool) -> (u64, u64, u64, u64, u64) {
    let (mut output, mut indirect, mut fits, mut ordered) = (0u64, 0u64, 0u64, 0u64);
    for (slot, is_indirect, fit, ordered_candidate) in items {
        let bit = 1u64 << slot;
        debug_assert_eq!(output & bit, 0);
        output |= bit;
        if is_indirect { indirect |= bit; }
        if fit {
            fits |= bit;
            if ordered_candidate { ordered |= bit; }
        }
    }
    let compact = if legacy && fits == output { output } else { ordered };
    (output, indirect, ordered, compact, indirect | (compact & !ordered))
}

#[test]
fn mesh_batch_masks_match_previous_selection() {
    for legacy in [false, true] {
        for flags in 0..256u32 {
            let items = [0usize, 1, 4, 63].map(|slot| {
                let i = match slot { 0 => 0, 1 => 1, 4 => 2, _ => 3 };
                (slot, flags & (1 << i) != 0, flags & (16 << i) != 0, i % 2 == 0)
            });
            let (out, source, ordered, compact, prep) = mesh_batch_masks(items.into_iter(), legacy);
            let legacy_all = legacy && items.iter().all(|item| item.2);
            for (slot, indirect, fits, candidate) in items {
                let bit = 1u64 << slot;
                let is_ordered = fits && candidate;
                let is_compact = is_ordered || legacy_all;
                assert_ne!(out & bit, 0);
                assert_eq!(source & bit != 0, indirect);
                assert_eq!(ordered & bit != 0, is_ordered);
                assert_eq!(compact & bit != 0, is_compact);
                assert_eq!(prep & bit != 0, indirect || (is_compact && !is_ordered));
            }
        }
    }
}

/// Flushes a batch of up to `RING` deferred emulated mesh draws in batched GPU phases:
/// 1. All `N` `PREP` dispatches (1 root/PSO bind + 1 batched UAV transition)
/// 2. All `N` mesh compute dispatches (1 batched `UAV -> INDIRECT_ARGUMENT` / `output -> UAV` barrier)
/// 2.5. (When `compact_enabled()`) All `N` `COMPACT` dispatches scanning `output` and writing only
///      non-culled triangles into `slot.compact` (`IndexBuffer` + `D3D12_DRAW_INDEXED_ARGUMENTS`)
/// 3. All `N` unpack-VS + PS graphics draws back-to-back, replaying any deferred OM/RS state
///    changes in exact title order (including `tail_om` after the final draw).
pub(crate) fn flush_batch(
    list: &crate::host::HostList,
    items: &[PendingMeshDraw],
    tail_om: &[OmChange],
) {
    let _cpu = crate::benchmark::cpu_zone(crate::benchmark::CpuPhase::Mesh);
    if items.is_empty() {
        apply_om(list, tail_om);
        return;
    }
    STAT_FLUSHES.fetch_add(1, Ordering::Relaxed);
    STAT_FLUSH_ITEMS.fetch_add(items.len() as u64, Ordering::Relaxed);
    let Some(bufs) = buffers() else {
        return;
    };
    list.flush_pending_barriers();
    let l = &list.list;
    let delta = root_delta_enabled();
    let mut prep_root_elided = 0u64;
    let mut extra_root_elided = 0u64;
    let legacy_available = bufs.prep_compact.is_some() && bufs.compact.is_some();
    let ordered_available = bufs.ordered_index.is_some();
    let (output, indirect_source, ordered_mask, compact, indirect) =
        mesh_batch_masks(items.iter().map(|item| {
            let ordered_candidate = ordered_available && item.indexed_pso.is_some();
            let fits = (legacy_available || ordered_candidate) && compact_fits(
                bufs.compact_bytes,
                if item.direct_groups == 0 { item.cap } else { item.direct_groups },
                item.max_primitives,
            );
            (item.slot_index, item.direct_groups == 0, fits, ordered_candidate)
        }), legacy_available);
    let has_indirect = indirect_source != 0;
    let use_compact = compact != 0;
    let has_compact_prep = compact & indirect != 0;
    let ordered = |item: &PendingMeshDraw| ordered_mask & (1u64 << item.slot_index) != 0;
    let indexed_draw = |item: &PendingMeshDraw| compact & (1u64 << item.slot_index) != 0;
    let needs_compact_prep = |item: &PendingMeshDraw| (compact & indirect) & (1u64 << item.slot_index) != 0;
    let arena_index = items[0].arena_index;
    let arena = bufs.arena(arena_index);
    let needs_any_prep = indirect != 0;
    let (arena_before_srv, arena_ind_before_arg, compact_before_mask, hwm_before_uav) =
        list.mesh_batch_states(arena_index, needs_any_prep, compact, has_indirect);
    if use_compact {
        STAT_PREP_SKIPPED.fetch_add((output & !indirect).count_ones() as u64, Ordering::Relaxed);
    }

    // Phase 0 + 1: Transition `arena.indirect` (and `compact` when enabled) to UAV so Phase 1
    // overlaps with the previous batch's graphics draws draining from `output`.
    let mut pre_cs_buf = MeshTransitions::new();
    crate::cardzones::own(list, "mesh emulation prepare");

    if use_compact {
        let mut to_prep_uav = MeshTransitions::new();
        if has_indirect && !hwm_before_uav && to_prep_uav.len() < RING * 2 {
            to_prep_uav.push(
                &bufs.hwm_gpu,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
        }
        if needs_any_prep && to_prep_uav.len() < RING * 2 {
            let ind_before = if arena_ind_before_arg {
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
            } else {
                D3D12_RESOURCE_STATE_COMMON
            };
            to_prep_uav.push(
                &arena.indirect,
                ind_before,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
        }
        for item in items.iter().filter(|item| indexed_draw(item)) {
            let slot = bufs.slot(item.slot_index);
            let comp_before = batch_before(compact_before_mask, item.slot_index, D3D12_RESOURCE_STATE_INDEX_BUFFER | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            if comp_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && to_prep_uav.len() < RING * 2 {
                to_prep_uav.push(
                    &slot.compact,
                    comp_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
            }
        }
        to_prep_uav.record(l);
        if has_indirect {
            batch_args_barrier(l, items);
        }

        // Phase 1: Initialize `compact` header (and `arena.indirect` for indirect draws) in ONE PSO bind.
        if has_compact_prep {
            unsafe {
                let (root, pso) = bufs.prep_compact.as_ref().unwrap();
                l.SetComputeRootSignature(root);
                l.SetPipelineState(pso);
                let mut bindings = PrepBindings::<4>::new();
                for item in items.iter().filter(|item| needs_compact_prep(item)) {
                    let slot = bufs.slot(item.slot_index);
                    let ind_va = arena.indirect_va + (item.slot_index as u64) * ARENA_INDIRECT_STRIDE;
                    let consts: [u32; 4] = [
                        item.cap,
                        item.max_primitives,
                        item.args_off,
                        item.direct_groups,
                    ];
                    let source = if item.direct_groups == 0 { item.args_base } else { bufs.dummy_srv_va };
                    prep_root_elided += bind_prep(l, &mut bindings, consts, 4, source);
                    l.SetComputeRootUnorderedAccessView(2, ind_va);
                    l.SetComputeRootUnorderedAccessView(3, slot.compact_va);
                    note_dred(list, || format!(
                        "mesh_emu prep compact slot={} ind={:#x} comp={:#x} {}",
                        slot.index, ind_va, slot.compact_va,
                        item.dred_label.as_deref().unwrap_or("")
                    ));
                    l.Dispatch(1, 1, 1);
                }
            }
        }

        if indirect_source & !compact != 0 {
            unsafe {
                l.SetComputeRootSignature(&bufs.prep_fast_root);
                l.SetPipelineState(&bufs.prep_fast_pso);
                l.SetComputeRootUnorderedAccessView(3, bufs.hwm_gpu_va);
                let mut bindings = PrepBindings::<5>::new();
                for item in items.iter().filter(|item| item.direct_groups == 0 && !indexed_draw(item)) {
                    let ind_va = arena.indirect_va + (item.slot_index as u64) * ARENA_INDIRECT_STRIDE;
                    let consts = [item.cap, item.max_primitives, item.args_off, item.direct_base, item.emu_id];
                    prep_root_elided += bind_prep(l, &mut bindings, consts, 5, item.args_base);
                    l.SetComputeRootUnorderedAccessView(2, ind_va);
                    l.Dispatch(1, 1, 1);
                }
            }
        }

        if needs_any_prep && pre_cs_buf.len() < RING * 2 {
            pre_cs_buf.push(
                &arena.indirect,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            );
        }
    } else if has_indirect {
        let mut to_ind_uav = MeshTransitions::new();
        if !hwm_before_uav && to_ind_uav.len() < RING * 2 {
            to_ind_uav.push(
                &bufs.hwm_gpu,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
        }
        let ind_before = if arena_ind_before_arg {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        to_ind_uav.push(
            &arena.indirect,
            ind_before,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        to_ind_uav.record(l);
        // Flush any prior compute UAV writes into the title's indirect args buffer
        // before PREP_FAST reads `item.args_base` via root SRV (critical on AMD RDNA 1).
        batch_args_barrier(l, items);

        unsafe {
            l.SetComputeRootSignature(&bufs.prep_fast_root);
            l.SetPipelineState(&bufs.prep_fast_pso);
            l.SetComputeRootUnorderedAccessView(3, bufs.hwm_gpu_va);
            let mut bindings = PrepBindings::<5>::new();
            for item in items {
                if item.direct_groups != 0 {
                    continue;
                }
                let ind_va = arena.indirect_va + (item.slot_index as u64) * ARENA_INDIRECT_STRIDE;
                note_dred(list, || {
                    format!(
                        "mesh_emu prep_fast slot={} args={:#x}+{} {}",
                        item.slot_index,
                        item.args_base,
                        item.args_off,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                let fast_consts: [u32; 5] = [item.cap, item.max_primitives, item.args_off, item.direct_base, item.emu_id];
                prep_root_elided += bind_prep(l, &mut bindings, fast_consts, 5, item.args_base);
                l.SetComputeRootUnorderedAccessView(2, ind_va);
                l.Dispatch(1, 1, 1);
            }
        }

        if pre_cs_buf.len() < RING * 2 {
            pre_cs_buf.push(
                &arena.indirect,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            );
        }
    }

    // Transition the batch's shared output arena (-> UAV) in ONE single barrier before Phase 2.
    let out_before = if arena_before_srv {
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    if pre_cs_buf.len() < RING * 2 {
        pre_cs_buf.push(
            &arena.output,
            out_before,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
    }
    pre_cs_buf.record(l);

    // Phase 2: All emulated mesh compute dispatches back-to-back.
    crate::cardzones::own(list, "mesh emulation compute");
    let mut cur_cs_root = 0usize;
    let mut cur_cs_pso = 0usize;
    let mut prev_cs: Option<&PendingMeshDraw> = None;
    unsafe {
        for item in items {
            if item.pruned_outputs { crate::benchmark::mesh_pruned_draw(); }
            let slot = bufs.slot(item.slot_index);
            let root_raw = windows::core::Interface::as_raw(&item.cs_root) as usize;
            let pso_raw = windows::core::Interface::as_raw(&item.cs_pso) as usize;
            if let Some(label) = item.profile_label.as_ref() {
                crate::cardzones::mark(list, (pso_raw as u64) ^ 0x4db92d8c6400a200, || std::borrow::Cow::Owned(format!("mesh compute: {label}")));
            }
            let same_pipeline = cur_cs_root == root_raw && cur_cs_pso == pso_raw;
            if cur_cs_root != root_raw {
                l.SetComputeRootSignature(&item.cs_root);
                cur_cs_root = root_raw;
            }
            if cur_cs_pso != pso_raw {
                l.SetPipelineState(&item.cs_pso);
                cur_cs_pso = pso_raw;
            }
            let same = same_pipeline && prev_cs.is_some_and(|p| same_stage_bindings(&p.cs_binding, &item.cs_binding));
            let previous = prev_cs.filter(|_| same_pipeline && (delta || same)).map(|p| &p.cs_binding);
            if !same && let Some((param, vals)) = &item.cs_binding.user_data
                && !previous.is_some_and(|p| same_user_data(p, &item.cs_binding))
            {
                let s = vals.as_slice();
                l.SetComputeRoot32BitConstants(*param, s.len() as u32, s.as_ptr().cast(), 0);
            }
            let previous_views = previous.map(|p| p.views.as_slice());
            for (i, view @ &(param, kind, va)) in item.cs_binding.views.as_slice().iter().enumerate().filter(|_| !same) {
                if !changed_view(previous_views, i, view) {
                    continue;
                }
                match kind {
                    0 => l.SetComputeRootConstantBufferView(param, va),
                    2 => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: va }),
                    _ => l.SetComputeRootShaderResourceView(param, va),
                }
            }
            l.SetComputeRootUnorderedAccessView(item.cs_uav_param, item.output_va);
            if let Some(param) = item.fused_index_param {
                l.SetComputeRootUnorderedAccessView(param, slot.compact_va + COMPACT_IB_OFFSET);
            }
            if let Some(base_param) = item.cs_base_param {
                let previous = prev_cs.and_then(|p| p.cs_base_param.map(|param| (param, p.direct_base)));
                if unchanged_extra(same_pipeline, previous, (base_param, item.direct_base)) {
                    extra_root_elided += 1;
                } else {
                    l.SetComputeRoot32BitConstant(base_param, item.direct_base, 0);
                }
            }
            if let Some(map_param) = item.cs_map_param {
                let previous = prev_cs.and_then(|p| p.cs_map_param.map(|param| (param, bufs.dummy_srv_va)));
                if unchanged_extra(same_pipeline, previous, (map_param, bufs.dummy_srv_va)) {
                    extra_root_elided += 1;
                } else {
                    l.SetComputeRootShaderResourceView(map_param, bufs.dummy_srv_va);
                }
            }
            prev_cs = Some(item);
            if item.direct_groups != 0 {
                note_dred(list, || {
                    format!(
                        "mesh_emu cs direct slot={} out={:#x} g={} {}",
                        item.slot_index,
                        item.output_va,
                        item.direct_groups,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                l.Dispatch(item.direct_groups, 1, 1);
            } else {
                let ind_off = (item.slot_index as u64) * ARENA_INDIRECT_STRIDE;
                note_dred(list, || {
                    format!(
                        "mesh_emu cs indirect slot={} out={:#x} ind={:#x} {}",
                        item.slot_index,
                        item.output_va,
                        arena.indirect_va + ind_off,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                l.ExecuteIndirect(
                    &bufs.dispatch_sig,
                    1,
                    &arena.indirect,
                    ind_off + INDIRECT_DISPATCH_OFFSET,
                    None,
                    0,
                );
            }
        }
    }

    // Transition the batch's shared output arena from UAV -> NON_PIXEL_SHADER_RESOURCE in ONE single barrier.
    pre_cs_buf.push(
        &arena.output,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    pre_cs_buf.record(l);

    // Phase 2.5: Compact non-culled primitive indices into `slot.compact` (`IndexBuffer`
    // + `D3D12_DRAW_INDEXED_ARGUMENTS`) so 60-80% culled triangles never enter IA/VS.
    if use_compact {
        crate::cardzones::own(list, "mesh emulation compact");
        if has_compact_prep && scoped_barriers_enabled() {
            scoped_uav_barriers(l, items.iter().filter(|item| needs_compact_prep(item)).map(|item| &bufs.slot(item.slot_index).compact));
            STAT_SCOPED_BARRIERS.fetch_add(1, Ordering::Relaxed);
            crate::benchmark::mesh_scoped_barrier();
        } else if has_compact_prep {
            uav_barrier_all(l);
            STAT_GLOBAL_BARRIERS.fetch_add(1, Ordering::Relaxed);
        }
        let max_compact_indices = ((bufs.compact_bytes - COMPACT_IB_OFFSET) / 4) as u32;
        unsafe {
            let mut previous_ordered = None;
            let mut bindings = PrepBindings::<7>::new();
            for item in items.iter().filter(|item| indexed_draw(item) && item.fused_index_param.is_none()) {
                let is_ordered = ordered(item);
                if previous_ordered != Some(is_ordered) {
                    let (root, pso) = if is_ordered {
                        let (root, pso) = bufs.ordered_index.as_ref().unwrap();
                        (root, pso)
                    } else {
                        let (root, pso) = bufs.compact.as_ref().unwrap();
                        (root, pso)
                    };
                    l.SetComputeRootSignature(root);
                    l.SetPipelineState(pso);
                    previous_ordered = Some(is_ordered);
                    bindings.reset();
                }
                let slot = bufs.slot(item.slot_index);
                let (vertex_stride, position_offset) = if ordered(item) { item.indexed_guard.unwrap_or((0, 0)) } else { (0, 0) };
                let consts: [u32; 7] = [
                    item.max_primitives,
                    item.group_bytes,
                    max_compact_indices,
                    if ordered(item) { item.max_vertices } else { 0 },
                    vertex_stride,
                    position_offset,
                    if is_ordered { item.direct_groups * item.max_primitives } else { 0 },
                ];
                prep_root_elided += bind_prep(l, &mut bindings, consts, if is_ordered { 7 } else { 4 }, item.output_va);
                l.SetComputeRootUnorderedAccessView(2, slot.compact_va);
                note_dred(list, || format!(
                    "mesh_emu compact slot={} out={:#x} comp={:#x} {}",
                    slot.index, item.output_va, slot.compact_va,
                    item.dred_label.as_deref().unwrap_or("")
                ));
                if item.direct_groups != 0 {
                    let total_prims = item.direct_groups.saturating_mul(item.max_primitives);
                    let groups = total_prims.div_ceil(128);
                    if groups > 0 {
                        l.Dispatch(groups, 1, 1);
                    }
                } else {
                    let ind_off = (item.slot_index as u64) * ARENA_INDIRECT_STRIDE;
                    l.ExecuteIndirect(
                        &bufs.dispatch_sig,
                        1,
                        &arena.indirect,
                        ind_off + INDIRECT_COMPACT_DISPATCH_OFFSET,
                        None,
                        0,
                    );
                }
            }
        }

        for item in items.iter().filter(|item| indexed_draw(item)) {
            let slot = bufs.slot(item.slot_index);
            if pre_cs_buf.len() < RING {
                pre_cs_buf.push(
                    &slot.compact,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    COMPACT_READ_STATE,
                );
            }
        }
        pre_cs_buf.record(l);
    }

    // Phase 3: All unpack-VS + PS graphics draws back-to-back.
    crate::cardzones::own(list, "mesh emulation raster");
    let mut cur_gfx_root = 0usize;
    let mut cur_gfx_pso = 0usize;
    let mut prev_gfx: Option<&PendingMeshDraw> = None;
    let ib_bytes = (bufs.compact_bytes - COMPACT_IB_OFFSET) as u32;
    unsafe {
        l.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        for item in items {
            if !item.pre_om.is_empty() {
                apply_om(list, &item.pre_om);
            }
            let slot = bufs.slot(item.slot_index);
            let root_raw = windows::core::Interface::as_raw(&item.gfx_root) as usize;
            let gfx_pso = if ordered(item) { item.indexed_pso.as_ref().unwrap() } else { &item.gfx_pso };
            let pso_raw = windows::core::Interface::as_raw(gfx_pso) as usize;
            if let Some(label) = item.profile_label.as_ref() {
                crate::cardzones::mark(list, (pso_raw as u64) ^ 0xc2389c65d8a8d800, || std::borrow::Cow::Owned(format!("mesh raster: {label}")));
            }
            let same_pipeline = cur_gfx_root == root_raw && cur_gfx_pso == pso_raw;
            if cur_gfx_root != root_raw {
                l.SetGraphicsRootSignature(&item.gfx_root);
                cur_gfx_root = root_raw;
            }
            if cur_gfx_pso != pso_raw {
                l.SetPipelineState(gfx_pso);
                cur_gfx_pso = pso_raw;
            }
            let stages = item.gfx_bindings.as_slice();
            let same = same_pipeline && prev_gfx.is_some_and(|p| same_gfx_bindings(&p.gfx_bindings, &item.gfx_bindings));
            let previous = prev_gfx.filter(|p| same_pipeline && (delta || same) && p.gfx_bindings.as_slice().len() == stages.len())
                .map(|p| p.gfx_bindings.as_slice());
            for (index, stage) in stages.iter().enumerate().filter(|_| !same) {
                let prior = previous.and_then(|p| p.get(index));
                if let Some((param, vals)) = &stage.user_data
                    && !prior.is_some_and(|p| same_user_data(p, stage))
                {
                    let s = vals.as_slice();
                    l.SetGraphicsRoot32BitConstants(*param, s.len() as u32, s.as_ptr().cast(), 0);
                }
                let previous_views = prior.map(|p| p.views.as_slice());
                for (i, view @ &(param, kind, va)) in stage.views.as_slice().iter().enumerate() {
                    if !changed_view(previous_views, i, view) {
                        continue;
                    }
                    match kind {
                        0 => l.SetGraphicsRootConstantBufferView(param, va),
                        2 => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: va }),
                        _ => l.SetGraphicsRootShaderResourceView(param, va),
                    }
                }
            }
            prev_gfx = Some(item);
            l.SetGraphicsRootShaderResourceView(item.gfx_srv_param, item.output_va);
            if skip_draw() {
                continue;
            }
            if indexed_draw(item) {
                if ordered(item) { STAT_INDEXED_UNPACK.fetch_add(1, Ordering::Relaxed); crate::benchmark::mesh_indexed_draw(); }
                note_dred(list, || {
                    format!(
                        "mesh_emu draw compact slot={} out={:#x} comp={:#x} {}",
                        item.slot_index,
                        item.output_va,
                        slot.compact_va,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                let ibv = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: slot.compact_va + COMPACT_IB_OFFSET,
                    SizeInBytes: ib_bytes,
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                };
                l.IASetIndexBuffer(Some(&ibv));
                if item.fused_index_param.is_some() {
                    crate::benchmark::mesh_fused_draw();
                    l.DrawIndexedInstanced(item.direct_groups * item.max_primitives * 3, 1, 0, 0, 0);
                } else {
                l.ExecuteIndirect(
                    &bufs.draw_indexed_sig,
                    1,
                    &slot.compact,
                    0,
                    None,
                    0,
                );
                }
            } else if item.direct_groups != 0 {
                note_dred(list, || {
                    format!(
                        "mesh_emu draw direct slot={} out={:#x} groups={} vertices={} {}",
                        item.slot_index,
                        item.output_va,
                        item.direct_groups,
                        item.direct_groups * item.max_primitives * 3,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                l.DrawInstanced(item.direct_groups * item.max_primitives * 3, 1, 0, 0);
            } else {
                let ind_off = (item.slot_index as u64) * ARENA_INDIRECT_STRIDE;
                note_dred(list, || {
                    format!(
                        "mesh_emu draw indirect slot={} out={:#x} ind={:#x} cap={} max_prims={} stride={} {}",
                        item.slot_index,
                        item.output_va,
                        arena.indirect_va + ind_off,
                        item.cap,
                        item.max_primitives,
                        item.group_bytes,
                        item.dred_label.as_deref().unwrap_or("")
                    )
                });
                l.ExecuteIndirect(
                    &bufs.draw_sig,
                    1,
                    &arena.indirect,
                    ind_off + INDIRECT_DRAW_OFFSET,
                    None,
                    0,
                );
            }
        }
    }
    if !tail_om.is_empty() {
        apply_om(list, tail_om);
    }
    if prep_root_elided != 0 {
        STAT_PREP_ROOT_ELIDED.fetch_add(prep_root_elided, Ordering::Relaxed);
    }
    if extra_root_elided != 0 {
        STAT_EXTRA_ROOT_ELIDED.fetch_add(extra_root_elided, Ordering::Relaxed);
    }
}

struct MeshTransitions<'a> {
    stack: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; RING * 2],
    count: usize,
    resources: std::marker::PhantomData<&'a ID3D12Resource>,
}

impl<'a> MeshTransitions<'a> {
    fn new() -> Self {
        Self { stack: [const { std::mem::MaybeUninit::uninit() }; RING * 2], count: 0, resources: std::marker::PhantomData }
    }

    fn len(&self) -> usize { self.count }

    fn push(&mut self, res: &'a ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
        if before == after || self.count >= self.stack.len() { return; }
        self.stack[self.count].write(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: `res` is borrowed for the lifetime of this batch;
                    // ManuallyDrop avoids AddRef and Release.
                    pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(res) }),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
        self.count += 1;
    }

    fn record(&mut self, list: &ID3D12GraphicsCommandList) {
        if self.count != 0 {
            unsafe {
                list.ResourceBarrier(std::slice::from_raw_parts(self.stack.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), self.count));
            }
            self.count = 0;
        }
    }
}

fn scoped_uav_barriers<'a>(list: &ID3D12GraphicsCommandList, resources: impl Iterator<Item = &'a ID3D12Resource>) {
    let mut stack = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() }; RING];
    let mut n = 0;
    for resource in resources {
        stack[n].write(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(resource) }),
                }),
            },
        });
        n += 1;
    }
    if n != 0 {
        unsafe { list.ResourceBarrier(std::slice::from_raw_parts(stack.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), n)); }
    }
}

/// Emits a global UAV barrier (`pResource = null`) to flush all prior UAV
/// writes on the command list. Valid regardless of individual buffer heap types.
pub(crate) fn uav_barrier_all(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: valid global UAV barrier on an open command list.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Emits a UAV barrier on `resource` ONLY if it was created with
/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`. Calling `ResourceBarrier(UAV)`
/// on an upload-heap buffer makes `ID3D12GraphicsCommandList::Close()` fail
/// with `E_FAIL (0x80004005)`.
#[allow(dead_code)]
pub(crate) fn uav_barrier_if_uav(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    // SAFETY: live D3D12 resource.
    let flags = unsafe { resource.GetDesc() }.Flags;
    if (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0 {
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    };
    // SAFETY: `resource` is alive for the duration of this call; `ManuallyDrop`
    // avoids double-releasing the borrowed reference.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Emits up to 3 resource state transitions in a single `ResourceBarrier` call.
pub(crate) fn transitions(
    list: &ID3D12GraphicsCommandList,
    items: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    let mut barriers: smallvec::SmallVec<[D3D12_RESOURCE_BARRIER; 4]> = smallvec::SmallVec::with_capacity(items.len());
    for &(resource, before, after) in items {
        if before == after {
            continue;
        }
        barriers.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(resource) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
    }
    if !barriers.is_empty() {
        // SAFETY: all resources are alive for the duration of this call.
        unsafe { list.ResourceBarrier(&barriers) };
    }
}

/// Emits a resource state transition on `resource` if `before != after`.
pub(crate) fn transition(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    if before == after {
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    // SAFETY: `resource` is alive for the duration of this call; `ManuallyDrop`
    // avoids double-releasing the borrowed reference.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Compute shader that turns an indirect `DispatchMesh` argument buffer (and
/// optional count buffer) into a single `Dispatch(emitted, 1, 1)` +
/// `DrawInstanced(emitted * max_primitives * 3, 1, 0, 0)` pair, while filling
/// `slot_map[slot]` with each group's original `SV_GroupID.x`.
const PREP_SOURCE: &str = r#"
cbuffer PrepArgs : register(b0) {
    uint max_cmds;
    uint stride_bytes;
    uint group_cap;
    uint max_primitives;
    uint args_offset;
    uint count_offset;
    uint has_count_buf;
    uint first_group;
};

ByteAddressBuffer args_buf  : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer out_ind : register(u0);
RWByteAddressBuffer slot_map: register(u1);

[numthreads(1, 1, 1)]
void main() {
    // Fast path for single-record indirect mesh dispatches without a count
    // buffer (nearly 100% of GTA VI's indirect mesh draws): no loop and no
    // slot_map writes 鈥?the mesh CS uses local_group directly (base_group = 0).
    if (max_cmds == 1u) {
        uint gx = 0;
        if (has_count_buf == 0u || count_buf.Load(count_offset) != 0u) gx = args_buf.Load(args_offset);
        uint emitted = (gx > first_group && gx <= 65535u) ? min(gx - first_group, group_cap) : 0u;
        out_ind.Store3(0, uint3(emitted, 1, 1));
        out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
        out_ind.Store(32, 0u);
        return;
    }
    uint num_cmds = min(max_cmds, 4096u);
    if (has_count_buf != 0) {
        uint c = count_buf.Load(count_offset);
        if (c < num_cmds) num_cmds = c;
    }
    uint emitted = 0;
    uint skip = first_group;
    for (uint i = 0; i < num_cmds && emitted < group_cap; ++i) {
        uint base = args_offset + i * stride_bytes;
        // The console supplies only X for indirect mesh dispatches; unfilled
        // slots can hold X > 65535 (see indirect.rs).
        uint gx = args_buf.Load(base);
        if (gx == 0 || gx > 65535u) continue;
        uint start = min(skip, gx);
        skip -= start;
        for (uint g = start; g < gx && emitted < group_cap; ++g) {
            slot_map.Store(emitted * 4, g);
            emitted++;
        }
    }
    out_ind.Store3(0, uint3(emitted, 1, 1));
    out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
    out_ind.Store(32, 0u);
}
"#;

/// Minimal compute shader for single-record indirect mesh dispatches without a
/// count buffer (`safe_max == 1 && counter.is_none()`). Does NOT bind
/// `count_buf` or `slot_map`, avoiding any implicit state promotion of
/// `slot.slot_map` and cutting root-binding overhead.
const PREP_FAST_SOURCE: &str = r#"
cbuffer PrepFastArgs : register(b0) {
    uint group_cap;
    uint max_primitives;
    uint args_offset;
    uint first_group;
    uint emu_id;
};

ByteAddressBuffer args_buf  : register(t0);
RWByteAddressBuffer out_ind : register(u0);
RWByteAddressBuffer hwm_buf : register(u1);

[numthreads(1, 1, 1)]
void main() {
    uint gx = args_buf.Load(args_offset);
    if (gx > 0u && gx <= 65535u && emu_id < 16384u) {
        uint prev;
        hwm_buf.InterlockedMax(emu_id * 4u, gx, prev);
    }
    uint emitted = (gx > first_group && gx <= 65535u) ? min(gx - first_group, group_cap) : 0u;
    out_ind.Store3(0, uint3(emitted, 1, 1));
    out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
    out_ind.Store(32, 0u);
}
"#;

/// Phase-1 setup shader for compacted batched mesh draws (handles both indirect
/// and direct draws in a single PSO bind).
const PREP_COMPACT_SOURCE: &str = r#"
cbuffer PrepCompactArgs : register(b0) {
    uint group_cap;
    uint max_primitives;
    uint args_offset;
    uint direct_groups;
};

ByteAddressBuffer args_buf   : register(t0);
RWByteAddressBuffer out_ind  : register(u0);
RWByteAddressBuffer out_comp : register(u1);

[numthreads(1, 1, 1)]
void main() {
    uint emitted = direct_groups;
    if (emitted == 0u) {
        uint gx = args_buf.Load(args_offset);
        emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
        uint total_prims = emitted * max_primitives;
        uint compact_groups = (total_prims + 127u) >> 7;
        out_ind.Store3(0, uint3(emitted, 1, 1));
        out_ind.Store4(16, uint4(total_prims * 3u, 1, 0, 0));
        out_ind.Store3(32, uint3(compact_groups, 1, 1));
        out_comp.Store4(0, uint4(0, 1, 0, 0));
        out_comp.Store3(16, uint3(0, total_prims, 0));
    } else {
        uint total_prims = emitted * max_primitives;
        out_comp.Store4(0, uint4(0, 1, 0, 0));
        out_comp.Store3(16, uint3(0, total_prims, 0));
    }
}
"#;

/// Phase-2.5 GPU stream compaction shader: scans `mesh_out` packed primitive
/// index words (bit 31 = culled), performs a 128-thread groupshared prefix sum
/// (1 atomic per 128 primitives), and emits only active triangles' `SV_VertexID`
/// triples into `out_comp[32..]` while updating `D3D12_DRAW_INDEXED_ARGUMENTS`
/// at `out_comp[0..20]`.
const COMPACT_SOURCE: &str = r#"
cbuffer CompactArgs : register(b0) {
    uint max_primitives;
    uint group_bytes;
    uint max_compact_indices;
    uint _pad;
};

ByteAddressBuffer mesh_out   : register(t0);
RWByteAddressBuffer out_comp : register(u0);

groupshared uint sh_bits[4];
groupshared uint sh_base;

[numthreads(128, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID, uint tid : SV_GroupIndex) {
    uint total_prims = out_comp.Load(20);
    uint limit = (max_compact_indices / 3u) * 3u;
    uint tri = gtid.x;
    uint active = 0u;
    if (tri < total_prims) {
        uint g = tri / max_primitives;
        uint p = tri - g * max_primitives;
        int packed = asint(mesh_out.Load(g * group_bytes + p * 4u));
        active = (packed >= 0) ? 1u : 0u;
    }
    if (tid < 4u) sh_bits[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint word = tid >> 5u;
    uint bit = 1u << (tid & 31u);
    if (active != 0u) {
        uint ignored;
        InterlockedOr(sh_bits[word], bit, ignored);
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        uint total = countbits(sh_bits[0]) + countbits(sh_bits[1])
                   + countbits(sh_bits[2]) + countbits(sh_bits[3]);
        sh_base = 0u;
        if (total > 0u) {
            out_comp.InterlockedAdd(0, total * 3u, sh_base);
            if (sh_base + total * 3u > limit) {
                uint ignored;
                out_comp.InterlockedMin(0, limit, ignored);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (active != 0u) {
        uint local_off = countbits(sh_bits[word] & (bit - 1u));
        [unroll]
        for (uint i = 0u; i < 3u; ++i) {
            if (i < word) local_off += countbits(sh_bits[i]);
        }
        uint dst = sh_base + local_off * 3u;
        if (dst + 3u <= limit) {
            uint v0 = tri * 3u;
            out_comp.Store3(32u + dst * 4u, uint3(v0, v0 + 1u, v0 + 2u));
        }
    }
}
"#;

const ORDERED_INDEX_SOURCE: &str = r#"
cbuffer OrderedIndexArgs : register(b0) {
    uint max_primitives;
    uint group_bytes;
    uint max_compact_indices;
    uint max_vertices;
    uint vertex_stride;
    uint position_offset;
    uint direct_prims;
};

ByteAddressBuffer mesh_out : register(t0);
RWByteAddressBuffer out_comp : register(u0);

[numthreads(128, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID) {
    uint total_prims = direct_prims != 0u ? direct_prims : out_comp.Load(20);
    uint limit = (max_compact_indices / 3u) * 3u;
    uint tri = gtid.x;
    if (tri == 0u) {
        uint count = min(total_prims * 3u, limit);
        if (direct_prims != 0u) {
            out_comp.Store4(0, uint4(count, 1u, 0u, 0u));
            out_comp.Store3(16, uint3(0u, total_prims, 0u));
        } else {
            out_comp.Store(0, count);
        }
    }
    if (tri >= total_prims || tri >= limit / 3u) return;
    uint g = tri / max_primitives;
    uint p = tri - g * max_primitives;
    uint packed = mesh_out.Load(g * group_bytes + p * 4u);
    uint3 idx = uint3(packed, packed >> 10u, packed >> 20u) & 511u;
    uint3 result = uint3(0u, 0u, 0u);
    if ((packed & 0x80000000u) == 0u && all(idx < max_vertices)) {
        bool finite = true;
        if (vertex_stride != 0u) {
            [unroll]
            for (uint k = 0u; k < 3u; ++k) {
                uint4 pos = mesh_out.Load4(g * group_bytes + position_offset + idx[k] * vertex_stride);
                finite = finite && all((pos & 0x7f800000u) != 0x7f800000u);
            }
        }
        if (finite) result = g * max_vertices + 1u + idx;
    }
    out_comp.Store3(32u + tri * 12u, result);
}
"#;

fn mesh_memory_limit(dedicated: u64, budget: u64) -> u64 {
    match (dedicated, budget) {
        (0, b) => b,
        (d, 0) => d,
        (d, b) => d.min(b),
    }
}

pub(crate) fn half_chunks() -> bool {
    static HALF: OnceLock<bool> = OnceLock::new();
    *HALF.get_or_init(|| indirect_chunk_limit() == 4
        && std::env::var_os("LARP_MESH_HALF_CHUNKS").is_some_and(|v| v == "1"))
}

// Split each existing range in place. The second half receives any odd
// group, so the following range always starts at the original boundary.
pub(crate) fn batch_ranges(cap: u32, limit: usize, half: bool) -> impl Iterator<Item = (u32, u32)> {
    let split = half && cap > 1 && limit == 4;
    let parts = if split { 2 } else { 1 };
    (0..limit * parts).map(move |i| {
        let base = (i / parts) as u32 * cap;
        if !split {
            (base, cap)
        } else if i % 2 == 0 {
            (base, cap / 2)
        } else {
            (base + cap / 2, cap - cap / 2)
        }
    })
}

#[test]
fn eight_chunks_match_four() {
    for cap in [1, 2, 3, 127, 1024, 2047, 4095, 4096] {
        let mut end = 0;
        let mut count = 0;
        for (base, len) in batch_ranges(cap, 4, true) {
            assert_eq!(base, end);
            assert!(len > 0 && len <= cap);
            end += len;
            count += 1;
        }
        assert_eq!(end, 4 * cap);
        assert_eq!(count, if cap == 1 { 4 } else { 8 });
        assert_eq!(batch_ranges(cap, 4, false).count(), 4);
        assert_eq!(batch_ranges(cap, 1, true).count(), 1);
    }
}

fn wide_mb() -> u64 {
    static SIZE: OnceLock<u64> = OnceLock::new();
    *SIZE.get_or_init(|| {
        if indirect_chunk_limit() != 4 || half_chunks() || std::env::var_os("LARP_MESH_EMU_MB").is_some()
            || std::env::var_os("LARP_MESH_EMU_GROUP_CAP").is_some() {
            return 0;
        }
        match std::env::var("LARP_MESH_WIDE").as_deref() {
            Ok("2") => 32,
            Ok("1") => 16,
            _ => 0,
        }
    })
}

fn wide_pool() -> bool {
    wide_mb() != 0
}

// Only PREP_FAST draws without a slot map. Keep exactly four original
// chunks of coverage, even when a smaller allocation wins on retry.
pub(crate) fn paired_chunks(bytes: u64, stride: u32, cap: u32, limit: usize) -> (u32, usize) {
    if wide_pool() && limit == 4 && cap != 0 && cap <= MAX_GROUP_CAP {
        let factor = match bytes >> 20 { 32 => 4, 16 => 2, _ => 1 };
        if u64::from(stride) * u64::from(cap * factor) <= bytes {
            return (cap * factor, limit / factor as usize);
        }
    }
    (cap, limit)
}

#[test]
fn wide_mesh_coverage() {
    for stride in [128, 2048, 2096, 4096, 8192, 9344, 65536] {
        let cap = bounded_group_cap(8 << 20, stride, MAX_GROUP_CAP);
        for mb in [8, 16, 32] {
            let (groups, count) = paired_chunks(mb << 20, stride, cap, 4);
            assert_eq!(groups * count as u32, cap * 4);
            assert!(u64::from(groups) * u64::from(stride) <= mb << 20);
            assert_eq!(count, if wide_pool() { 32 / mb as usize } else { 4 });
        }
    }
}

// UMA dedicated memory can be only a firmware reservation (#254).
fn scratch_budget(dedicated: u64, local: u64, uma: bool) -> u64 {
    if uma && local > 0 { local.min(2 << 30) }
    else { mesh_memory_limit(dedicated, local) }
}

#[test]
fn adaptive_indirect_budget_and_arena_pool_sizing() {
    // Unseen pipeline starts at 2 MiB.
    let (cap0, res0) = adaptive_indirect_budget(32 << 20, 4096, 0, true);
    assert_eq!(res0, 2 << 20);
    assert_eq!(cap0, 512);
    // Small pipeline (hwm=10, gb=4096): +32 -> 42*4096 = 172 KiB -> 192 KiB (no pow2 bloat!).
    let (cap_s, res_s) = adaptive_indirect_budget(32 << 20, 4096, 10, true);
    assert_eq!(res_s, 192 << 10);
    assert_eq!(cap_s, 48);
    // Medium pipeline (hwm=520, gb=4096): 1.25x -> 650*4096 = 2600 KiB -> 2624 KiB (not 8 MiB!).
    let (cap_m, res_m) = adaptive_indirect_budget(32 << 20, 4096, 520, true);
    assert_eq!(res_m, 2624 << 10);
    assert_eq!(cap_m, 656);
    // Large flickering pipeline (hwm=5000, gb=9344): clamped to full 32 MiB (4x wide).
    let (cap_l, res_l) = adaptive_indirect_budget(32 << 20, 9344, 5000, true);
    assert_eq!(cap_l, ((32 << 20) / 9344) as u32);
    assert!(res_l <= 32 << 20);
    // Zero stride / disabled adaptive fallback.
    assert_eq!(adaptive_indirect_budget(32 << 20, 0, 100, true).0, 0);
    let (cap_off, res_off) = adaptive_indirect_budget(32 << 20, 4096, 5000, false);
    assert_eq!(cap_off, 2048);
    assert_eq!(res_off, 8 << 20);
    // VRAM budget checks: 16 GB (4x112 MiB), 6 GB (4x64 MiB), 4 GB (4x32 MiB).
    assert!(arena_pool_allowed(112 << 20, 4, 64 << 10, 64, 16 << 30));
    assert!(arena_pool_allowed(64 << 20, 4, 64 << 10, 64, 6 << 30));
    assert!(arena_pool_allowed(32 << 20, 4, 64 << 10, 64, 4 << 30));
    // Intel Arc 140T UMA (16 GB shared / 128 MiB dedicated -> 2 GiB cap -> 512 MiB allowance).
    let uma_budget = scratch_budget(128 << 20, 16 << 30, true);
    assert!(arena_pool_allowed(32 << 20, 4, 64 << 10, 64, uma_budget));
}

#[test]
fn uma_scratch_respects_local_budget() {
    let reserved = 128 << 20;
    assert_eq!(scratch_budget(reserved, 16 << 30, false), reserved);
    assert_eq!(scratch_budget(reserved, 0, true), reserved);
    assert_eq!(scratch_budget(reserved, 512 << 20, true), 512 << 20);
    let budget = scratch_budget(reserved, 16 << 30, true);
    assert!(mesh_pool_allowed(32 << 20, 8 << 20, 8, budget));
    assert!(!mesh_pool_allowed(32 << 20, 8 << 20, 16, budget));
}

#[cfg(test)]
fn mesh_ring_size(memory: u64) -> usize {
    if memory != 0 && memory <= 8 << 30 { 32 } else { RING }
}

fn mesh_ring_candidates(preferred: usize) -> impl Iterator<Item = usize> {
    [RING, 32, 16, 8].into_iter().filter(move |&count| count <= preferred)
}

/// Optional `LARP_MESH_ARENAS=<1..=6>` override: when valid, tries the
/// requested arena count first, falling back to `preferred` if budget or
/// allocation refuses it. Unset/invalid keeps `preferred` untouched.
fn arena_count_candidates(raw: Option<&str>, preferred: &[usize]) -> Vec<usize> {
    let custom = raw
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| (1..=ARENA_COUNT).contains(&v));
    let mut counts = Vec::with_capacity(preferred.len() + usize::from(custom.is_some()));
    for count in custom.into_iter().chain(preferred.iter().copied()) {
        if !counts.contains(&count) {
            counts.push(count);
        }
    }
    counts
}

#[cfg(test)]
fn mesh_pool_bytes(size: u64, compact_size: u64, slots: usize) -> u64 {
    (size.next_multiple_of(64 << 10) + compact_size.next_multiple_of(64 << 10) + (128 << 10))
        .saturating_mul(slots as u64)
}

#[cfg(test)]
fn mesh_pool_allowed(size: u64, compact_size: u64, slots: usize, memory: u64) -> bool {
    let allowance = if memory == 0 { 2 << 30 } else { memory / 4 };
    mesh_pool_bytes(size, compact_size, slots) <= allowance
}

fn arena_pool_bytes(arena_size: u64, arena_count: usize, compact_size: u64, slots: usize) -> u64 {
    arena_size.next_multiple_of(64 << 10).saturating_mul(arena_count as u64)
        .saturating_add(
            (compact_size.next_multiple_of(64 << 10) + (128 << 10))
                .saturating_mul(slots as u64),
        )
}

fn arena_pool_allowed(arena_size: u64, arena_count: usize, compact_size: u64, slots: usize, memory: u64) -> bool {
    let allowance = if memory == 0 { 2 << 30 } else { memory / 4 };
    arena_pool_bytes(arena_size, arena_count, compact_size, slots) <= allowance
}

fn create_buffers(h: &Host) -> Option<Buffers> {
    let custom_bytes = mesh_output_size_for(std::env::var("LARP_MESH_EMU_MB").ok().as_deref());

    let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
    // SAFETY: initialized node zero descriptor of the requested type and size.
    let uma = unsafe {
        h.device.CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1,
            (&raw mut arch).cast(), std::mem::size_of_val(&arch) as u32)
    }.is_ok() && arch.UMA.as_bool();
    let budget = h.video_memory_groups().map_or(0, |groups| groups[0][0]);
    let memory = scratch_budget(h.adapter_memory(), budget, uma);

    let fast = fast_enabled();
    let wide_fast = fast && fast_wide_enabled() && wide_mb() == 32
        && !compact_enabled() && !indexed_unpack_enabled();

    let compact_size = if !compact_enabled() && !fast && !indexed_unpack_enabled() {
        64 << 10
    } else if wide_fast {
        wide_fast_index_pool_size(true, 32 << 20, COMPACT_FALLBACK_SIZES[0])
    } else {
        COMPACT_FALLBACK_SIZES[0]
    };

    // Allocate rotating shared output+indirect arenas sized to VRAM budget.
    // On >=12 GB GPUs: 4 x 112 MiB = 448 MiB (-76 MiB vs 0.8.9's 524 MiB, eliminates arena overflow).
    // On 6-8 GB GPUs:  4 x 64 MiB  = 256 MiB (-268 MiB vs 0.8.9).
    // On <=4 GB GPUs:  4 x 32 MiB  = 128 MiB.
    let (default_arena_sizes, preferred_arenas): (&[u64], &[usize]) = if memory == 0 || memory >= 12 << 30 {
        (&[112 << 20, 96 << 20, 64 << 20, 32 << 20], &[4, 2])
    } else if memory >= 6 << 30 {
        (&[64 << 20, 48 << 20, 32 << 20, 16 << 20], &[4, 2])
    } else {
        (&[32 << 20, 24 << 20, 16 << 20, 8 << 20], &[4, 2])
    };
    let custom_arena = std::env::var("LARP_MESH_ARENA_MB").ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| (8..=256).contains(&v))
        .map(|v| v << 20);
    let mut arena_candidates = Vec::new();
    for size in custom_arena.into_iter().chain(default_arena_sizes.iter().copied()) {
        if !arena_candidates.contains(&size) {
            arena_candidates.push(size);
        }
    }

    let arena_counts = arena_count_candidates(
        std::env::var("LARP_MESH_ARENAS").ok().as_deref(),
        preferred_arenas,
    );

    let custom_ring = std::env::var("LARP_MESH_EMU_RING").ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0 && v <= RING);
    let target_ring = custom_ring.unwrap_or(RING);

    let mut chosen_arenas = None;
    'arenas: for arena_size in arena_candidates {
        for &arena_count in &arena_counts {
            if !arena_pool_allowed(arena_size, arena_count, compact_size, target_ring, memory) {
                continue;
            }
            let mut made = Vec::with_capacity(arena_count);
            let mut ok = true;
            for _ in 0..arena_count {
                let Some(output) = h.uav_buffer_now(arena_size) else {
                    ok = false;
                    break;
                };
                let Some(indirect) = h.uav_buffer_now((RING as u64) * ARENA_INDIRECT_STRIDE) else {
                    ok = false;
                    break;
                };
                // SAFETY: valid GPU buffers.
                let (output_va, indirect_va) = unsafe {
                    (output.GetGPUVirtualAddress(), indirect.GetGPUVirtualAddress())
                };
                made.push(Arena { output, output_va, indirect, indirect_va });
            }
            if ok && made.len() == arena_count {
                chosen_arenas = Some((arena_size, made));
                break 'arenas;
            }
        }
    }
    let (arena_bytes, arenas) = chosen_arenas?;
    let output_bytes = custom_bytes.unwrap_or(32 << 20).min(arena_bytes);

    let mut chosen_slots = None;
    for count in mesh_ring_candidates(target_ring) {
        let mut made = Vec::with_capacity(count);
        let mut ok = true;
        for idx in 0..count {
            let Some(indirect) = h.uav_buffer_now(64) else {
                ok = false;
                break;
            };
            let Some(slot_map) = h.uav_buffer_now(u64::from(MAX_GROUP_CAP) * 4) else {
                ok = false;
                break;
            };
            let Some(compact) = h.uav_buffer_now(compact_size) else {
                ok = false;
                break;
            };
            // SAFETY: valid GPU buffers.
            let (indirect_va, slot_map_va, compact_va) = unsafe {
                (
                    indirect.GetGPUVirtualAddress(),
                    slot_map.GetGPUVirtualAddress(),
                    compact.GetGPUVirtualAddress(),
                )
            };
            made.push(Slot {
                index: idx,
                indirect,
                indirect_va,
                slot_map,
                slot_map_va,
                compact,
                compact_va,
            });
        }
        if ok && made.len() == count {
            chosen_slots = Some(made);
            break;
        }
    }
    let slots = chosen_slots?;

    let hwm_gpu = h.uav_buffer_now(HWM_BYTES)?;
    // SAFETY: valid GPU buffer.
    let hwm_gpu_va = unsafe { hwm_gpu.GetGPUVirtualAddress() };
    let hwm_rb0 = h.read_back_buffer(crate::hostmem::Pool::ReadBack, HWM_BYTES)?;
    let hwm_rb1 = h.read_back_buffer(crate::hostmem::Pool::ReadBack, HWM_BYTES)?;
    let mut ptr0 = std::ptr::null_mut();
    let mut ptr1 = std::ptr::null_mut();
    // SAFETY: persistently mapping two READBACK buffers owned by static `Buffers`.
    unsafe {
        hwm_rb0.Map(0, None, Some(&mut ptr0)).ok()?;
        hwm_rb1.Map(0, None, Some(&mut ptr1)).ok()?;
    }
    let hwm_ptrs = [ptr0.cast::<u32>() as *const u32, ptr1.cast::<u32>() as *const u32];

    if output_bytes < custom_bytes.unwrap_or(8 << 20) {
        tracing::warn!(output_mb = output_bytes >> 20, "mesh emulation scratch capacity reduced; large draws may be clipped");
    }

    let (prep_root, prep_pso) = create_prep_pipeline(&h.device)?;
    let (prep_fast_root, prep_fast_pso) = create_prep_fast_pipeline(&h.device)?;
    let (prep_compact, compact) = if compact_enabled() {
        let prep = create_prep_compact_pipeline(&h.device);
        let compact = create_compact_pipeline(&h.device, COMPACT_SOURCE, 4);
        if prep.is_none() || compact.is_none() {
            tracing::warn!("compact mesh pipelines unavailable; using baseline");
            (None, None)
        } else {
            (prep, compact)
        }
    } else if indexed_unpack_enabled() {
        // Ordered indirect draws also initialize their header in phase 1.
        (create_prep_compact_pipeline(&h.device), None)
    } else {
        (None, None)
    };
    let ordered_index = if indexed_unpack_enabled() && prep_compact.is_some() {
        let pipeline = create_compact_pipeline(&h.device, ORDERED_INDEX_SOURCE, 7);
        if pipeline.is_none() {
            tracing::warn!("ordered mesh index compute pipeline unavailable; using baseline");
        }
        pipeline
    } else { None };
    let (dummy_srv, dummy_srv_va) = create_dummy_srv(&h.device)?;
    let dispatch_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12)?;
    let draw_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16)?;
    let draw_indexed_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 20)?;

    let out_va_min = arenas.iter().map(|a| a.output_va).min().unwrap_or(0);
    let out_va_max = arenas
        .iter()
        .map(|a| a.output_va.saturating_add(arena_bytes))
        .max()
        .unwrap_or(0);
    let pool_mb = arena_pool_bytes(arena_bytes, arenas.len(), compact_size, slots.len()) >> 20;
    tracing::info!(
        arenas = arenas.len(),
        arena_mb = arena_bytes >> 20,
        output_mb = output_bytes >> 20,
        compact_kb = compact_size >> 10,
        ring = slots.len(),
        pool_mb,
        adaptive_wide = adaptive_wide_enabled(),
        max_group_cap = MAX_GROUP_CAP,
        batch = batch_enabled(),
        batch_limit = batch_limit(),
        compact = compact_enabled(),
        root_delta = root_delta_enabled(),
        fast,
        wide_fast,
        out_va_range = format_args!("{out_va_min:#x}..{out_va_max:#x}"),
        "mesh emulation runtime buffers ready"
    );

    Some(Buffers {
        arenas,
        arena_bytes,
        next_arena: AtomicUsize::new(0),
        slots,
        next: AtomicUsize::new(0),
        output_bytes,
        compact_bytes: compact_size,
        hwm_gpu,
        hwm_gpu_va,
        hwm_readback: [hwm_rb0, hwm_rb1],
        hwm_ptrs,
        hwm_fences: [AtomicU64::new(0), AtomicU64::new(0)],
        hwm_copy_due: AtomicU8::new(0),
        hwm_next_slot: AtomicU8::new(1),
        prep_root,
        prep_pso,
        prep_fast_root,
        prep_fast_pso,
        prep_compact,
        compact,
        ordered_index,
        dummy_srv,
        dummy_srv_va,
        dispatch_sig,
        draw_sig,
        draw_indexed_sig,
    })
}

fn create_dummy_srv(device: &ID3D12Device) -> Option<(ID3D12Resource, u64)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid committed upload buffer descriptor.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut res,
            )
            .ok()?;
    }
    let res = res?;
    unsafe {
        let mut ptr = std::ptr::null_mut();
        if res.Map(0, None, Some(&mut ptr)).is_ok() {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, 256);
            res.Unmap(0, None);
        }
    }
    let va = unsafe { res.GetGPUVirtualAddress() };
    Some((res, va))
}

fn create_prep_fast_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 5,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            PREP_FAST_SOURCE.as_ptr().cast(),
            PREP_FAST_SOURCE.len(),
            s!("mesh_emu_prep_fast"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_prep_compact_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            PREP_COMPACT_SOURCE.as_ptr().cast(),
            PREP_COMPACT_SOURCE.len(),
            s!("mesh_emu_prep_compact"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_compact_pipeline(
    device: &ID3D12Device,
    source: &str,
    constant_count: u32,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: constant_count,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
        .ok()?;
    }
    let sig_blob = sig_blob?;
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;
    let mut code = None;
    let mut compile_err = None;
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("mesh_emu_compact"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
        .ok()?;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_prep_pipeline(
    device: &ID3D12Device,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 8,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];

    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob = None;
    let mut err_blob = None;
    // SAFETY: valid root signature descriptor.
    let ser = unsafe {
        D3D12SerializeRootSignature(
            &root_desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut err_blob),
        )
    };
    if let Err(e) = ser {
        tracing::warn!(error = %e, "mesh_emu prep root signature serialization failed");
        return None;
    }
    let sig_blob = sig_blob?;
    // SAFETY: `sig_blob` is a valid serialized root signature.
    let sig_slice = unsafe {
        std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        )
    };
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, sig_slice) }.ok()?;

    let mut code = None;
    let mut compile_err = None;
    // SAFETY: `PREP_SOURCE` is valid UTF-8 HLSL.
    let hr = unsafe {
        D3DCompile(
            PREP_SOURCE.as_ptr().cast(),
            PREP_SOURCE.len(),
            s!("mesh_emu_prep"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut compile_err),
        )
    };
    if let Err(e) = hr {
        let msg = compile_err.map(|b| unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(
                b.GetBufferPointer().cast::<u8>(),
                b.GetBufferSize(),
            ))
            .unwrap_or("")
            .to_string()
        });
        tracing::warn!(error = %e, ?msg, "mesh_emu prep CS compilation failed");
        return None;
    }
    let code = code?;
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.ok()?;
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    Some((root, pso))
}

fn create_command_signature(
    device: &ID3D12Device,
    arg_type: D3D12_INDIRECT_ARGUMENT_TYPE,
    stride: u32,
) -> Option<ID3D12CommandSignature> {
    let arg = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: arg_type,
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &arg,
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: `desc` has 1 non-root-constant indirect argument, so root signature is null.
    unsafe { device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig) }.ok()?;
    sig
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::host;

    #[test]
    fn warp_prep_binding_replay() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::core::Interface;
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok() {
                if let Some(debug) = debug { debug.EnableDebugLayer(); }
            }
            let adapter: IDXGIAdapter = CreateDXGIFactory1::<IDXGIFactory4>().unwrap().EnumWarpAdapter().unwrap();
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let (root, pso) = create_prep_fast_pipeline(&device).expect("prep fast");
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
            }).unwrap();
            let make = |heap_type, state, flags| {
                let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 4096, Height: 1,
                    DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
                };
                let mut resource: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource).unwrap();
                resource.unwrap()
            };
            let sources = [3u32, 11].map(|groups| {
                let upload = make(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
                let mut ptr = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::copy_nonoverlapping([groups, groups + 5].as_ptr(), ptr.cast::<u32>(), 2);
                upload.Unmap(0, None);
                upload
            });
            let card = make(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let hwm_card = make(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let back = make(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            let mut cache = PrepBindings::<5>::new();
            let mut skipped = 0;
            let mut expected = Vec::new();
            for i in 0..32usize {
                if i % 8 == 0 {
                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    list.SetComputeRootUnorderedAccessView(3, hwm_card.GetGPUVirtualAddress());
                    cache.reset();
                }
                let source = (i / 4) % 2;
                let offset = (i / 2) % 2;
                let cap = if i < 16 { 8 } else { 4 };
                let constants = [cap, 16, offset as u32 * 4, 0, 1];
                skipped += bind_prep(&list, &mut cache, constants, 5, sources[source].GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, card.GetGPUVirtualAddress() + (i * 64) as u64);
                list.Dispatch(1, 1, 1);
                let groups = ([3u32, 11][source] + offset as u32 * 5).min(cap);
                expected.push(groups);
            }
            assert_eq!(skipped, 40);
            transition(&list, &card, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&back, 0, &card, 0, 2048);
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while fence.GetCompletedValue() < 1 {
                device.GetDeviceRemovedReason().unwrap();
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            device.GetDeviceRemovedReason().unwrap();
            let mut ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut ptr)).unwrap();
            let words = std::slice::from_raw_parts(ptr.cast::<u32>(), 512);
            for (i, &groups) in expected.iter().enumerate() {
                let row = &words[i * 16..(i + 1) * 16];
                assert_eq!(&row[..3], &[groups, 1, 1]);
                assert_eq!(&row[4..8], &[groups * 48, 1, 0, 0]);
                assert_eq!(row[8], 0);
            }
            back.Unmap(0, None);
            if let Ok(info) = device.cast::<ID3D12InfoQueue>() {
                for i in 0..info.GetNumStoredMessages() {
                    let mut size = 0;
                    if info.GetMessage(i, None, &mut size).is_err() || size == 0 { continue; }
                    let mut storage = vec![0u64; size.div_ceil(8)];
                    let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    info.GetMessage(i, Some(message), &mut size).unwrap();
                    let message = &*message;
                    let body = std::slice::from_raw_parts(message.pDescription, message.DescriptionByteLength);
                    assert!(message.Severity.0 > D3D12_MESSAGE_SEVERITY_ERROR.0, "{}", String::from_utf8_lossy(body));
                }
            }
        }
    }

    #[test]
    fn mesh_root_binding_comparison_requires_exact_match() {
        let mut a = ResolvedStage { user_data: Some((0, InlineList::with_zeros(2))), views: InlineList::new() };
        a.views.push((1, 0, 256));
        let mut b = a.clone();
        assert!(same_stage_bindings(&a, &b));
        b.views.as_mut_slice()[0].1 = 1;
        assert!(!same_stage_bindings(&a, &b));
        b = a.clone();
        b.user_data.as_mut().unwrap().1.as_mut_slice()[0] = 1;
        assert!(!same_stage_bindings(&a, &b));
        b = a.clone();
        b.user_data.as_mut().unwrap().0 = 2;
        assert!(!same_stage_bindings(&a, &b));
        assert!(same_gfx_bindings(&GfxBindings::One(a.clone()), &GfxBindings::One(a)));
        assert!(!same_gfx_bindings(&GfxBindings::Zero, &GfxBindings::One(b)));
    }

    #[test]
    fn delta_view_bindings_match_exact_replay() {
        let mut state = [(0u8, 0u64); 8];
        let mut full = state;
        let mut previous: Option<Vec<(u32, u8, u64)>> = None;
        let mut calls = [0usize; 2];
        for draw in 0..128 {
            let views: Vec<_> = (0..8).map(|i| (i, (i % 3) as u8, if i == 1 { draw * 256 } else { i as u64 * 256 })).collect();
            if draw % 32 == 0 {
                previous = None;
                state.fill((0, 0));
                full.fill((0, 0));
            }
            if previous.as_deref() != Some(views.as_slice()) {
                for &(p, kind, va) in &views {
                    full[p as usize] = (kind, va);
                    calls[0] += 1;
                }
            }
            for (i, v @ &(p, kind, va)) in views.iter().enumerate() {
                if changed_view(previous.as_deref(), i, v) {
                    state[p as usize] = (kind, va);
                    calls[1] += 1;
                }
            }
            assert_eq!(state, full);
            previous = Some(views);
        }
        assert_eq!(calls, [1024, 156]);
        assert!(changed_view(Some(&[(1, 0, 256)]), 0, &(1, 1, 256)));
        assert!(changed_view(Some(&[(1, 0, 256)]), 0, &(2, 0, 256)));
        assert!(changed_view(Some(&[]), 0, &(1, 0, 256)));
    }

    #[test]
    fn mesh_indirect_count_and_compact_capacity_are_bounded() {
        assert_eq!(safe_indirect_count(3, 4, 1, 0), 0);
        assert_eq!(safe_indirect_count(4, 16, 1, 12), 1);
        assert_eq!(safe_indirect_count(19, 16, 2, 0), 1);
        assert_eq!(safe_indirect_count(20, 16, 2, 0), 2);
        assert_eq!(safe_indirect_count(u64::MAX, 4, u32::MAX, 0), 4096);
        assert_eq!(safe_indirect_count(u64::MAX, 0xffff_fffc, 9, 12), 1);
        assert_eq!(safe_indirect_count(u64::MAX, 0xffff_fffc, 9, 0), 2);
        assert_eq!(safe_indirect_count(64, 0, 1, 0), 0);
        assert_eq!(safe_indirect_count(64, 6, 1, 0), 0);
        assert!(!compact_fits(43, 1, 1));
        assert!(compact_fits(44, 1, 1));
        assert!(!compact_fits(2 << 20, 4096, 256));
        assert!(compact_fits(2 << 20, 256, 256));
    }

    #[test]
    fn mesh_pool_scales_slots_not_geometry_capacity() {
        assert_eq!(mesh_ring_size(mesh_memory_limit(8 << 30, 6810 << 20)), 32);
        assert_eq!(mesh_ring_size(mesh_memory_limit(16 << 30, 14 << 30)), 64);
        assert_eq!(mesh_ring_size(0), 64);
        assert_eq!(mesh_ring_candidates(64).collect::<Vec<_>>(), [64, 32, 16, 8]);
        assert_eq!(mesh_ring_candidates(32).collect::<Vec<_>>(), [32, 16, 8]);
        assert!(mesh_pool_allowed(8 << 20, 64 << 10, 8, 512 << 20));
        assert!(!mesh_pool_allowed(8 << 20, 64 << 10, 32, 512 << 20));
        assert_eq!(mesh_memory_limit(0, 6 << 30), 6 << 30);
        assert_eq!(mesh_memory_limit(8 << 30, 0), 8 << 30);
        assert!(mesh_pool_allowed(8 << 20, 64 << 10, 32, 6 << 30));
        assert!(!mesh_pool_allowed(128 << 20, 2 << 20, 32, 8 << 30));
        assert_eq!(mesh_pool_bytes(8 << 20, 64 << 10, 32), 262 << 20);
        assert_eq!(mesh_pool_bytes(8 << 20, 64 << 10, 64), 524 << 20);
        assert!(!mesh_pool_allowed(128 << 20, 64 << 10, 32, 0));
    }

    #[test]
    fn arena_count_candidates_respect_valid_override_and_preserve_defaults() {
        let preferred = &[4, 2];
        for unset_or_invalid in [None, Some(""), Some("0"), Some("7"), Some("-1"), Some("abc")] {
            assert_eq!(arena_count_candidates(unset_or_invalid, preferred), vec![4, 2], "{unset_or_invalid:?}");
        }
        assert_eq!(arena_count_candidates(Some("2"), preferred), vec![2, 4]);
        assert_eq!(arena_count_candidates(Some(" 4 "), preferred), vec![4, 2]);
        assert_eq!(arena_count_candidates(Some("1"), preferred), vec![1, 4, 2]);
        assert_eq!(arena_count_candidates(Some("3"), preferred), vec![3, 4, 2]);
        assert_eq!(arena_count_candidates(Some("6"), preferred), vec![6, 4, 2]);
    }

    #[test]
    fn gcn_fast_profile_preserves_low_memory_and_non_gcn_defaults() {
        assert!(gcn_fast_default(true, true, 8 << 30));
        assert!(gcn_fast_default(true, true, 16 << 30));
        assert!(!gcn_fast_default(true, true, 4 << 30));
        assert!(!gcn_fast_default(true, true, 0));
        assert!(!gcn_fast_default(true, false, 16 << 30));
        assert!(!gcn_fast_default(false, true, 16 << 30));
        assert!(!fast_enabled_for(Some("0"), false, false, true));
        assert!(!fast_enabled_for(None, true, false, true));
        assert!(!fast_enabled_for(None, false, true, true));
        assert!(fast_enabled_for(Some("1"), false, false, false));
    }

    #[test]
    fn mesh_switch_matrix() {
        for batch in [false, true] {
            for compact in [false, true] {
                assert_eq!(queue_enabled_for(batch, compact), batch || compact);
            }
        }
        for value in [None, Some("0"), Some("1"), Some("2"), Some("invalid")] {
            assert_eq!(batch_enabled_for(value), value != Some("0"));
            assert_eq!(compact_enabled_for(value), value == Some("1"));
            assert_eq!(root_delta_enabled_for(value), value == Some("1"));
            for wine in [false, true] {
                for clear in [false, true] {
                    for auto in [false, true] {
                        assert_eq!(fast_enabled_for(value, wine, clear, auto),
                            !wine && !clear && (value == Some("1") || (value.is_none() && auto)));
                    }
                }
                for batch in [false, true] {
                    for compact in [false, true] {
                        for clear in [false, true] {
                            assert_eq!(fused_index_enabled_for(value, batch, wine, clear), value == Some("2") && batch && !wine && !clear);
                        }
                        assert_eq!(indexed_unpack_enabled_for(value, batch, compact, wine),
                            matches!(value, Some("1" | "2")) && (batch || compact) && !wine);
                    }
                }
            }
        }
        for (value, expected) in [(None, 64), (Some("0"), 64), (Some("1"), 1), (Some("16"), 16), (Some("64"), 64), (Some("65"), 64)] {
            assert_eq!(batch_limit_for(value), expected);
        }
        for (value, expected) in [(None, None), (Some("1"), None), (Some("2"), Some(2 << 20)), (Some("4"), Some(4 << 20)), (Some("8"), Some(8 << 20)), (Some("1024"), Some(1024 << 20)), (Some("1025"), None)] {
            assert_eq!(mesh_output_size_for(value), expected);
        }
    }

    #[test]
    fn fast_indirect_never_reduces_original_group_capacity() {
        assert_eq!(fast_index_capacity(65536, 0, 4096), 0);
        assert_eq!(fast_index_capacity(65536, 64, 128), 85);
        assert_eq!(fast_index_capacity(2 << 20, 64, 128), 128);
        assert_eq!(fast_index_capacity(128 * 12, 1, 128), 128);
        assert_eq!(fast_index_capacity(128 * 12 - 1, 1, 128), 127);
    }

    #[test]
    fn indirect_fast_cap_preserves_coverage() {
        assert_eq!(indirect_fast_cap(128, 127), None);
        assert_eq!(indirect_fast_cap(128, 128), Some(128));
        assert_eq!(indirect_fast_cap(128, 512), Some(512));
        assert_eq!(indirect_fast_cap(0, 512), None);
        assert_eq!(indirect_fast_cap(128, 0), None);
    }

    #[test]
    fn defer_ps_stores_flag_defaults_off_and_parses_truthy_values() {
        assert!(!parse_defer_ps_stores(None));
        assert!(!parse_defer_ps_stores(Some("")));
        assert!(!parse_defer_ps_stores(Some("0")));
        assert!(!parse_defer_ps_stores(Some("false")));
        assert!(!parse_defer_ps_stores(Some("off")));
        assert!(!parse_defer_ps_stores(Some("yes")));
        assert!(parse_defer_ps_stores(Some("1")));
        assert!(parse_defer_ps_stores(Some(" 1 ")));
        assert!(parse_defer_ps_stores(Some("true")));
        assert!(parse_defer_ps_stores(Some(" True ")));
        assert!(parse_defer_ps_stores(Some("on")));
        assert!(parse_defer_ps_stores(Some(" ON ")));
    }

    #[test]
    fn mesh_group_cap_never_exceeds_allocation() {
        assert_eq!(bounded_group_cap(4096, 0, 4096), 0);
        assert_eq!(bounded_group_cap(4096, 4097, 4096), 0);
        assert_eq!(bounded_group_cap(4096, 1024, 4096), 4);
        assert_eq!(bounded_group_cap(4096, 1, 2), 2);
        assert_eq!(bounded_group_cap(u64::MAX, 1, u32::MAX), MAX_GROUP_CAP);
    }

    /// End-to-end V100 GPU test with `LARP_D3D12_DEBUG=1`:
    /// 1. Allocates 32-slot mesh_emu ring + PREP_FAST / PREP / dummy_srv / command signatures.
    /// 2. Compiles `unpack_vertex_shader` + creates D3D12 Graphics PSO with `t0, space 3`.
    /// 3. Runs 128 mixed `single_fast` + `!single_fast` + 3-phase batched draws on ONE
    ///    command list (wrapping `RING = 32` 4x over), closes cleanly, executes on V100,
    ///    and verifies 0 D3D12 debug errors.
    #[test]
    fn v100_mesh_emu_full_e2e_test() {
        let Some(h) = host() else {
            eprintln!("no host GPU; skipping");
            return;
        };
        let bufs = buffers().expect("mesh_emu buffers");
        assert!((8..=RING).contains(&bufs.slot_count()));

        let emu = larp_shader::emit::MeshEmu {
            threads: 128,
            max_vertices: 64,
            max_primitives: 64,
            vertex_dwords: 4,
            prim_dwords: 0,
            reads_group_id: false,
            vertex_outputs: vec![larp_shader::emit::MeshOutput {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                dword_offset: 0,
            }],
            prim_outputs: vec![],
        };
        let indexed = indexed_unpack_enabled();
        let guard = indexed && larp_shader::emit::mesh_position_guard_enabled();
        let inline_indices = fused_index_enabled() && !guard;
        let inline_pipeline = inline_indices.then(|| create_compact_pipeline(&h.device, r#"
RWByteAddressBuffer target : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID) {
    uint p = lane.x;
    uint v = group.x * 64u + 1u;
    uint3 indices = (p == 0u || p == 2u || p == 63u) ? uint3(v, v+1u, v+2u) : uint3(0u,0u,0u);
    target.Store3((group.x * 64u + p) * 12u, indices);
}
"#, 1).expect("inline index fixture PSO"));
        let unpack_vs = if indexed {
            larp_shader::emit::unpack_vertex_shader_indexed(&emu, None).expect("indexed unpack_vs")
        } else {
            larp_shader::emit::unpack_vertex_shader(&emu, None).expect("unpack_vs")
        };
        let gfx_param = [D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: larp_shader::emit::MESH_EMU_SPACE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        }];
        let mut sig_blob = None;
        unsafe {
            D3D12SerializeRootSignature(
                &D3D12_ROOT_SIGNATURE_DESC {
                    NumParameters: 1,
                    pParameters: gfx_param.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
                    ..Default::default()
                },
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut sig_blob,
                None,
            )
            .unwrap();
        }
        let sig_blob = sig_blob.unwrap();
        let gfx_root: ID3D12RootSignature = unsafe {
            h.device
                .CreateRootSignature(
                    0,
                    std::slice::from_raw_parts(
                        sig_blob.GetBufferPointer().cast::<u8>(),
                        sig_blob.GetBufferSize(),
                    ),
                )
                .unwrap()
        };
        let pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(gfx_root.clone())),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: unpack_vs.as_ptr().cast(),
                BytecodeLength: unpack_vs.len(),
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            DSVFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let gfx_pso: ID3D12PipelineState =
            unsafe { h.device.CreateGraphicsPipelineState(&pso_desc) }.unwrap();
        let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);

        let mut dsv_tex: Option<ID3D12Resource> = None;
        unsafe {
            h.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 640,
                        Height: 360,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    None,
                    &mut dsv_tex,
                )
                .unwrap();
        }
        let dsv_tex = dsv_tex.unwrap();
        let dsv_heap: ID3D12DescriptorHeap = unsafe {
            h.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap()
        };
        let dsv_cpu = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe { h.device.CreateDepthStencilView(&dsv_tex, None, dsv_cpu) };

        use crate::hostmem::Pool;
        let (args, args_data) = h.upload_buffer(Pool::Upload, 12).expect("args");
        let args_va = unsafe { args.GetGPUVirtualAddress() };
        unsafe {
            std::ptr::copy_nonoverlapping([2u32, 3, 0].as_ptr().cast::<u8>(), args_data, 12);
        }
        let group_bytes = emu.group_bytes();
        let mut words = vec![0u32; (5 * group_bytes / 4) as usize];
        for group in words.chunks_exact_mut((group_bytes / 4) as usize) {
            group[..64].fill(0x8000_0000);
            group[0] = 1 << 10 | 2 << 20;
            group[63] = group[0];
            if indexed {
                group[1] = 64 | (1 << 10) | (2 << 20);
                group[2] = group[0] | (1 << 9) | (1 << 19) | (1 << 29);
                if guard {
                    group[3] = 3 | (1 << 10) | (2 << 20);
                    group[4] = 4 | (1 << 10) | (2 << 20);
                    group[64 + 3 * 4] = f32::NAN.to_bits();
                    group[64 + 4 * 4 + 3] = f32::INFINITY.to_bits();
                }
            }
            for (i, pos) in [[-0.5f32, -0.5, 0.5, 1.0], [0.5, -0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0]].iter().enumerate() {
                for (j, value) in pos.iter().enumerate() {
                    group[64 + i * 4 + j] = value.to_bits();
                }
            }
        }
        let output_bytes = words.len() as u64 * 4;
        let (output, output_data) = h.upload_buffer(Pool::Upload, output_bytes).expect("output");
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), output_data, output_bytes as usize);
        }
        let compact = compact_enabled() || indexed;
        let test_prep = if indexed && bufs.prep_compact.is_none() {
            create_prep_compact_pipeline(&h.device)
        } else {
            None
        };
        let read_stride = if indexed { COMPACT_IB_OFFSET + 5 * 64 * 3 * 4 }
            else if compact { COMPACT_IB_OFFSET + 5 * 2 * 3 * 4 } else { 56 };
        let readback = h.read_back_buffer(Pool::ReadBack, 128 * read_stride).expect("readback");

        let alloc: ID3D12CommandAllocator = unsafe {
            h.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap()
        };
        let list: ID3D12GraphicsCommandList = unsafe {
            h.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap()
        };
        let vp = D3D12_VIEWPORT {
            Width: 640.0,
            Height: 360.0,
            MaxDepth: 1.0,
            ..Default::default()
        };
        let sc = windows::Win32::Foundation::RECT {
            right: 640,
            bottom: 360,
            ..Default::default()
        };
        unsafe {
            list.RSSetViewports(&[vp]);
            list.RSSetScissorRects(&[sc]);
            list.OMSetRenderTargets(0, None, false, Some(&dsv_cpu));
        }

        let mut timestamp_heap: Option<ID3D12QueryHeap> = None;
        unsafe {
            h.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 },
                &mut timestamp_heap,
            ).expect("mesh E2E timestamp heap");
        }
        let timestamp_heap = timestamp_heap.unwrap();
        let timestamps = h.read_back_buffer(Pool::ReadBack, 16).expect("mesh E2E timestamp readback");
        unsafe { list.EndQuery(&timestamp_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0); }
        let arena = bufs.arena(0);
        transition(&list, &bufs.hwm_gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for i in 0..128u32 {
            let slot = bufs.slot(i as usize % bufs.slot_count());
            let direct = i % 4 == 0;
            let counted_window = !compact && i % 16 == 0;
            let counted_zero = !compact && i % 16 == 8;
            let groups = if counted_window { 1 } else if counted_zero { 0 } else if direct { 5 } else { 2 };
            transition(&list, &arena.output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            unsafe { list.CopyBufferRegion(&arena.output, 0, &output, 0, output_bytes) };
            transition(&list, &arena.output, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            let fused_direct = indexed && direct;
            if compact {
                assert!(compact_fits(bufs.compact_bytes, groups, emu.max_primitives));
                transition(&list, &slot.compact, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if !fused_direct {
                    transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    let prep = [5u32, emu.max_primitives, 0, if direct { groups } else { 0 }];
                    unsafe {
                        let (root, pso) = bufs.prep_compact.as_ref().or(test_prep.as_ref()).expect("compact prep pipeline");
                        list.SetComputeRootSignature(root);
                        list.SetPipelineState(pso);
                        list.SetComputeRoot32BitConstants(0, 4, prep.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, args_va);
                        list.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                        list.SetComputeRootUnorderedAccessView(3, slot.compact_va);
                        list.Dispatch(1, 1, 1);
                    }
                    transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
                    if scoped_barriers_enabled() {
                        scoped_uav_barriers(&list, std::iter::once(&slot.compact));
                    } else {
                        uav_barrier_all(&list);
                    }
                }
                if direct && inline_indices {
                    let (root, pso) = inline_pipeline.as_ref().unwrap();
                    unsafe {
                        list.SetComputeRootSignature(root);
                        list.SetPipelineState(pso);
                        list.SetComputeRoot32BitConstant(0, 0, 0);
                        list.SetComputeRootShaderResourceView(1, arena.output_va);
                        list.SetComputeRootUnorderedAccessView(2, slot.compact_va + COMPACT_IB_OFFSET);
                        list.Dispatch(groups, 1, 1);
                    }
                } else {
                let (stride, offset) = if guard { emu.position_guard_layout().unwrap() } else { (0, 0) };
                let c = [emu.max_primitives, group_bytes, ((bufs.compact_bytes - COMPACT_IB_OFFSET) / 4) as u32, if indexed { emu.max_vertices } else { 0 }, stride, offset, if fused_direct { groups * emu.max_primitives } else { 0 }];
                unsafe {
                    let (root, pso) = if indexed {
                        let (root, pso) = bufs.ordered_index.as_ref().expect("ordered index pipeline");
                        (root, pso)
                    } else {
                        let (root, pso) = bufs.compact.as_ref().expect("compact pipeline");
                        (root, pso)
                    };
                    list.SetComputeRootSignature(root);
                    list.SetPipelineState(pso);
                    list.SetComputeRoot32BitConstants(0, if indexed { 7 } else { 4 }, c.as_ptr().cast(), 0);
                    list.SetComputeRootShaderResourceView(1, arena.output_va);
                    list.SetComputeRootUnorderedAccessView(2, slot.compact_va);
                    if direct {
                        list.Dispatch((groups * emu.max_primitives).div_ceil(128), 1, 1);
                    } else {
                        list.ExecuteIndirect(&bufs.dispatch_sig, 1, &slot.indirect, INDIRECT_COMPACT_DISPATCH_OFFSET, None, 0);
                    }
                }
                }
                transition(&list, &slot.compact, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, COMPACT_READ_STATE);
            } else {
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                unsafe {
                    if direct {
                        transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        let c = if counted_window || counted_zero { [1u32, 4, 5, emu.max_primitives, 0, if counted_zero { 8 } else { 0 }, 1, 1] } else { [2u32, 4, 5, emu.max_primitives, 0, 0, u32::from(i % 8 == 0), 0] };
                        list.SetComputeRootSignature(&bufs.prep_root);
                        list.SetPipelineState(&bufs.prep_pso);
                        list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, args_va);
                        list.SetComputeRootShaderResourceView(2, args_va);
                        list.SetComputeRootUnorderedAccessView(3, slot.indirect_va);
                        list.SetComputeRootUnorderedAccessView(4, slot.slot_map_va);
                        list.Dispatch(1, 1, 1);
                        transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
                    } else {
                        let c = [5u32, emu.max_primitives, 0, 0, 1];
                        list.SetComputeRootSignature(&bufs.prep_fast_root);
                        list.SetPipelineState(&bufs.prep_fast_pso);
                        list.SetComputeRoot32BitConstants(0, 5, c.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, args_va);
                        list.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                        list.SetComputeRootUnorderedAccessView(3, bufs.hwm_gpu_va);
                        list.Dispatch(1, 1, 1);
                    }
                }
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            }
            unsafe {
                list.SetGraphicsRootSignature(&gfx_root);
                list.SetPipelineState(&gfx_pso);
                list.SetGraphicsRootShaderResourceView(0, arena.output_va);
                list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                if compact {
                    let ibv = D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: slot.compact_va + COMPACT_IB_OFFSET,
                        SizeInBytes: (bufs.compact_bytes - COMPACT_IB_OFFSET) as u32,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                    };
                    list.IASetIndexBuffer(Some(&ibv));
                    if direct && inline_indices {
                        list.DrawIndexedInstanced(groups * emu.max_primitives * 3, 1, 0, 0, 0);
                    } else {
                        list.ExecuteIndirect(&bufs.draw_indexed_sig, 1, &slot.compact, 0, None, 0);
                    }
                } else {
                    list.ExecuteIndirect(&bufs.draw_sig, 1, &slot.indirect, INDIRECT_DRAW_OFFSET, None, 0);
                }
            }
            if compact {
                transition(&list, &slot.compact, COMPACT_READ_STATE, D3D12_RESOURCE_STATE_COPY_SOURCE);
                unsafe { list.CopyBufferRegion(&readback, i as u64 * read_stride, &slot.compact, 0, read_stride) };
                transition(&list, &slot.compact, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                if !fused_direct {
                    transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
                }
            } else {
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
                unsafe { list.CopyBufferRegion(&readback, i as u64 * read_stride, &slot.indirect, 0, 36) };
                if direct {
                    transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    unsafe { list.CopyBufferRegion(&readback, i as u64 * read_stride + 36, &slot.slot_map, 0, 20) };
                    transition(&list, &slot.slot_map, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                }
                transition(&list, &slot.indirect, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            }
            transition(&list, &arena.output, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        }
        transition(&list, &bufs.hwm_gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        unsafe {
            list.EndQuery(&timestamp_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&timestamp_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &timestamps, 0);
            list.Close().expect("v100 list.Close failed");
        }

        let queue: ID3D12CommandQueue = unsafe {
            h.device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap()
        };
        let fence: ID3D12Fence =
            unsafe { h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
        unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while fence.GetCompletedValue() < 1 {
                h.device.GetDeviceRemovedReason().expect("mesh E2E device removed");
                assert!(std::time::Instant::now() < deadline, "mesh E2E GPU timeout");
                std::thread::yield_now();
            }
            h.device.GetDeviceRemovedReason().expect("mesh E2E device removed");
        }
        assert!(h.log_messages().is_none(), "mesh E2E D3D12 debug error");
        let mut stamp_ptr = std::ptr::null_mut();
        unsafe { timestamps.Map(0, None, Some(&mut stamp_ptr)).expect("mesh E2E timestamp map"); }
        let ticks = unsafe { std::slice::from_raw_parts(stamp_ptr.cast::<u64>(), 2) };
        let frequency = unsafe { queue.GetTimestampFrequency() }.expect("mesh E2E timestamp frequency");
        let elapsed_ms = ticks[1].saturating_sub(ticks[0]) as f64 * 1000.0 / frequency as f64;
        unsafe { timestamps.Unmap(0, None); }
        eprintln!("mesh E2E synthetic 128 draws: gpu_ms={elapsed_ms:.3}, indexed={indexed}, inline_indices={inline_indices}, compact={compact}, scoped={}", scoped_barriers_enabled());
        let mut data = std::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut data)).expect("readback map") };
        let results = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), (128 * read_stride / 4) as usize) };
        for (i, result) in results.chunks_exact((read_stride / 4) as usize).enumerate() {
            let counted_window = !compact && i % 16 == 0;
            let counted_zero = !compact && i % 16 == 8;
            let groups = if counted_window { 1u32 } else if counted_zero { 0 } else if i % 4 == 0 { 5 } else { 2 };
            if indexed {
                if i % 4 != 0 || !inline_indices {
                    assert_eq!(&result[..6], &[groups * 64 * 3, 1, 0, 0, 0, groups * 64]);
                }
                for g in 0..groups {
                    for p in 0..64 {
                        let offset = (8 + (g * 64 + p) * 3) as usize;
                        let expected = if matches!(p, 0 | 2 | 63) {
                            [g * 64 + 1, g * 64 + 2, g * 64 + 3]
                        } else { [0; 3] };
                        assert_eq!(&result[offset..offset + 3], &expected, "indexed draw {i}, group {g}, primitive {p}");
                    }
                }
            } else if compact {
                assert_eq!(&result[..6], &[groups * 6, 1, 0, 0, 0, groups * emu.max_primitives]);
                let mut actual = result[8..8 + (groups * 6) as usize].to_vec();
                actual.sort_unstable();
                let expected: Vec<u32> = (0..groups).flat_map(|g| {
                    [g * 64, g * 64 + 63].into_iter().flat_map(|p| [p * 3, p * 3 + 1, p * 3 + 2])
                }).collect();
                assert_eq!(actual, expected, "compact indices for draw {i}");
            } else {
                assert_eq!(&result[..3], &[groups, 1, 1]);
                assert_eq!(&result[4..8], &[groups * emu.max_primitives * 3, 1, 0, 0]);
                assert_eq!(result[8], 0, "indexed StartInstanceLocation for draw {i}");
                if i % 4 == 0 && !counted_window && !counted_zero {
                    assert_eq!(&result[9..14], &[0, 1, 0, 1, 2], "group map for draw {i}");
                }
            }
        }
        unsafe { readback.Unmap(0, None) };
        eprintln!("mesh E2E: 128 draws (including counted/split/zero), indirect argument/readback assertions, compact={compact}: PASSED!");

    }
}
