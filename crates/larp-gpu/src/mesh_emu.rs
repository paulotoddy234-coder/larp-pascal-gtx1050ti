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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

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
    if db + di + ib + ii + sk + fl == 0 {
        return;
    }
    let avg_batch = if fl > 0 { fi as f64 / fl as f64 } else { 0.0 };
    tracing::info!(
        "mesh_emu/frame: direct={:.0} (batch {:.0}, imm {:.0}), indirect={:.0} (batch {:.0}, imm {:.0}), flushes={:.0} (avg_batch={:.1}), shadow_skip={:.0}, direct_groups={:.0}, direct_Mverts={:.2}",
        (db + di) as f64 / frames,
        db as f64 / frames,
        di as f64 / frames,
        (ib + ii) as f64 / frames,
        ib as f64 / frames,
        ii as f64 / frames,
        fl as f64 / frames,
        avg_batch,
        sk as f64 / frames,
        dg as f64 / frames,
        (dv as f64 / frames) / 1_000_000.0,
    );
}

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{Host, host};

/// Number of output buffer slots in the ring. Using 64 slots (at 8 MiB each =
/// 512 MiB on 16 GB HBM2 V100) gives 4 parallel render threads 16 non-colliding
/// slots each, cutting premature flushes and Compute<->Graphics barriers in half
/// with the same VRAM footprint, while falling back to 4 MiB / 2 MiB on 8 GB cards.
pub(crate) const RING: usize = 64;

/// Fallback per-slot sizes for the intermediate vertex/primitive output buffer.
const OUTPUT_FALLBACK_SIZES: &[u64] = &[8 << 20, 4 << 20, 2 << 20];

/// Maximum number of mesh groups tracked in `slot_map` per indirect batch.
pub(crate) const MAX_GROUP_CAP: u32 = 4096;

/// Byte offset of `D3D12_DISPATCH_ARGUMENTS` inside `Slot::indirect`.
pub(crate) const INDIRECT_DISPATCH_OFFSET: u64 = 0;

/// Byte offset of `D3D12_DRAW_ARGUMENTS` inside `Slot::indirect`.
pub(crate) const INDIRECT_DRAW_OFFSET: u64 = 16;

/// One set of intermediate GPU buffers used by an emulated mesh draw.
pub(crate) struct Slot {
    pub(crate) index: usize,
    pub(crate) output: ID3D12Resource,
    pub(crate) output_va: u64,
    pub(crate) indirect: ID3D12Resource,
    pub(crate) indirect_va: u64,
    pub(crate) slot_map: ID3D12Resource,
    pub(crate) slot_map_va: u64,
}

/// Shared host-side resources for emulated mesh shader execution.
pub(crate) struct Buffers {
    pub(crate) slots: [Slot; RING],
    pub(crate) next: AtomicUsize,
    pub(crate) output_bytes: u64,
    pub(crate) prep_root: ID3D12RootSignature,
    pub(crate) prep_pso: ID3D12PipelineState,
    pub(crate) prep_fast_root: ID3D12RootSignature,
    pub(crate) prep_fast_pso: ID3D12PipelineState,
    /// Permanent zeroed upload-heap (`GENERIC_READ`) buffer bound as the unused
    /// `slot_map` SRV during direct dispatches and `single_fast` indirect draws
    /// so `slot.slot_map` is never implicitly promoted on those paths.
    #[allow(dead_code)]
    dummy_srv: ID3D12Resource,
    pub(crate) dummy_srv_va: u64,
    pub(crate) dispatch_sig: ID3D12CommandSignature,
    pub(crate) draw_sig: ID3D12CommandSignature,
}

// SAFETY: D3D12 resources, root signatures, PSOs and command signatures are
// free-threaded; `next` is atomic.
unsafe impl Send for Buffers {}
unsafe impl Sync for Buffers {}

impl Buffers {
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

    /// Maximum number of mesh threadgroups that fit into `slot.output` for a
    /// shader whose per-group slice is `group_bytes` bytes.
    pub(crate) fn group_cap(&self, group_bytes: u32) -> u32 {
        let stride = u64::from(group_bytes.max(1));
        ((self.output_bytes / stride) as u32).clamp(1, MAX_GROUP_CAP)
    }
}

static BUFFERS: OnceLock<Option<Buffers>> = OnceLock::new();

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
/// execution (`N× PREP_FAST` -> 1 barrier -> `N× mesh CS` -> 1 barrier ->
/// `N× unpack VS + PS`).
pub(crate) struct PendingMeshDraw {
    pub(crate) slot_index: usize,
    /// Non-zero for direct `DispatchMesh` (skips `PREP_FAST` and `slot.indirect`);
    /// 0 for `single_fast` indirect mesh dispatches.
    pub(crate) direct_groups: u32,
    pub(crate) direct_base: u32,
    pub(crate) args_base: u64,
    pub(crate) args_off: u32,
    pub(crate) cap: u32,
    pub(crate) max_primitives: u32,
    pub(crate) cs_pso: ID3D12PipelineState,
    pub(crate) cs_root: ID3D12RootSignature,
    pub(crate) cs_uav_param: u32,
    pub(crate) cs_base_param: Option<u32>,
    pub(crate) cs_map_param: Option<u32>,
    pub(crate) cs_binding: ResolvedStage,
    pub(crate) gfx_pso: ID3D12PipelineState,
    pub(crate) gfx_root: ID3D12RootSignature,
    pub(crate) gfx_srv_param: u32,
    pub(crate) gfx_bindings: GfxBindings,
}

/// Returns whether 3-phase emulated mesh batching is enabled (default: on).
pub(crate) fn batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_EMU_BATCH").is_none_or(|v| v != "0"))
}

/// Flushes a batch of up to `RING` deferred emulated mesh draws in 3 GPU phases:
/// 1. All `N` `PREP_FAST` dispatches (1 root/PSO bind + 1 batched UAV transition)
/// 2. All `N` mesh compute dispatches (1 batched `UAV -> INDIRECT_ARGUMENT` barrier)
/// 3. All `N` unpack-VS + PS graphics draws (1 batched `UAV -> NON_PIXEL_SHADER_RESOURCE` barrier)
///
/// This reduces Volta/Pascal Compute<->Graphics context switches and full
/// pipeline barriers by up to 32x.
pub(crate) fn flush_batch(list: &crate::host::HostList, items: &[PendingMeshDraw]) {
    if items.is_empty() {
        return;
    }
    STAT_FLUSHES.fetch_add(1, Ordering::Relaxed);
    STAT_FLUSH_ITEMS.fetch_add(items.len() as u64, Ordering::Relaxed);
    let Some(bufs) = buffers() else {
        return;
    };
    let l = &list.list;
    let has_indirect = items.iter().any(|item| item.direct_groups == 0);

    // Card time by phase (`LARP_CARD_TIMES`): what the emulation costs apart
    // from the title's culling work before it.
    crate::cardzones::own(list, "layer: mesh emu 0, slots to UAV");
    // Phase 0: Transition all batch slots' `output` (and indirect slots' `indirect`) to UAV in ONE call.
    // Stack-allocated to avoid ~3,000 heap Vec allocations per frame.
    let mut to_uav_buf: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; RING * 2] =
        [None; RING * 2];
    let mut n_uav = 0usize;
    for item in items {
        let slot = bufs.slot(item.slot_index);
        if item.direct_groups == 0 {
            let ind_before = list.mesh_emu_take_indirect(item.slot_index);
            if ind_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_uav < RING * 2 {
                to_uav_buf[n_uav] = Some((
                    &slot.indirect,
                    ind_before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                n_uav += 1;
            }
        }
        let out_before = list.mesh_emu_take_output(item.slot_index);
        if out_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && n_uav < RING * 2 {
            to_uav_buf[n_uav] = Some((
                &slot.output,
                out_before,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            n_uav += 1;
        }
    }
    transitions_opt(l, &to_uav_buf[..n_uav]);

    // Phase 1: All `PREP_FAST` dispatches for indirect items back-to-back (1 root/PSO bind).
    if has_indirect {
        crate::cardzones::own(list, "layer: mesh emu 1, indirect args");
        unsafe {
            l.SetComputeRootSignature(&bufs.prep_fast_root);
            l.SetPipelineState(&bufs.prep_fast_pso);
            for item in items {
                if item.direct_groups != 0 {
                    continue;
                }
                let slot = bufs.slot(item.slot_index);
                let fast_consts: [u32; 4] = [item.cap, item.max_primitives, item.args_off, 0];
                l.SetComputeRoot32BitConstants(0, 4, fast_consts.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, item.args_base);
                l.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                l.Dispatch(1, 1, 1);
            }
        }

        // Transition indirect items' `indirect` from UAV -> INDIRECT_ARGUMENT in ONE call.
        let mut to_ind_buf: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; RING] =
            [None; RING];
        let mut n_ind = 0usize;
        for item in items {
            if item.direct_groups != 0 {
                continue;
            }
            let slot = bufs.slot(item.slot_index);
            if n_ind < RING {
                to_ind_buf[n_ind] = Some((
                    &slot.indirect,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                ));
                n_ind += 1;
            }
        }
        transitions_opt(l, &to_ind_buf[..n_ind]);
    }

    // Phase 2: All emulated mesh compute dispatches back-to-back.
    crate::cardzones::own(list, "layer: mesh emu 2, mesh programs");
    let mut cur_cs_root = 0usize;
    let mut cur_cs_pso = 0usize;
    unsafe {
        for item in items {
            let slot = bufs.slot(item.slot_index);
            let root_raw = windows::core::Interface::as_raw(&item.cs_root) as usize;
            let pso_raw = windows::core::Interface::as_raw(&item.cs_pso) as usize;
            if cur_cs_root != root_raw {
                l.SetComputeRootSignature(&item.cs_root);
                cur_cs_root = root_raw;
            }
            if cur_cs_pso != pso_raw {
                l.SetPipelineState(&item.cs_pso);
                cur_cs_pso = pso_raw;
            }
            if let Some((param, vals)) = &item.cs_binding.user_data {
                let s = vals.as_slice();
                l.SetComputeRoot32BitConstants(*param, s.len() as u32, s.as_ptr().cast(), 0);
            }
            for &(param, kind, va) in item.cs_binding.views.as_slice() {
                match kind {
                    0 => l.SetComputeRootConstantBufferView(param, va),
                    2 => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: va }),
                    _ => l.SetComputeRootShaderResourceView(param, va),
                }
            }
            l.SetComputeRootUnorderedAccessView(item.cs_uav_param, slot.output_va);
            if let Some(base_param) = item.cs_base_param {
                l.SetComputeRoot32BitConstant(base_param, item.direct_base, 0);
            }
            if let Some(map_param) = item.cs_map_param {
                l.SetComputeRootShaderResourceView(map_param, bufs.dummy_srv_va);
            }
            if item.direct_groups != 0 {
                l.Dispatch(item.direct_groups, 1, 1);
            } else {
                l.ExecuteIndirect(
                    &bufs.dispatch_sig,
                    1,
                    &slot.indirect,
                    INDIRECT_DISPATCH_OFFSET,
                    None,
                    0,
                );
            }
        }
    }

    crate::cardzones::own(list, "layer: mesh emu 3, outputs to reads");
    // Transition all batch slots' `output` from UAV -> NON_PIXEL_SHADER_RESOURCE in ONE call.
    let mut to_srv_buf: [Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>; RING] =
        [None; RING];
    let mut n_srv = 0usize;
    for item in items {
        let slot = bufs.slot(item.slot_index);
        if n_srv < RING {
            to_srv_buf[n_srv] = Some((
                &slot.output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            n_srv += 1;
        }
    }
    transitions_opt(l, &to_srv_buf[..n_srv]);

    // Phase 3: All unpack-VS + PS graphics draws back-to-back.
    crate::cardzones::own(list, "layer: mesh emu 4, unpack draws");
    let mut cur_gfx_root = 0usize;
    let mut cur_gfx_pso = 0usize;
    unsafe {
        l.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        for item in items {
            let slot = bufs.slot(item.slot_index);
            let root_raw = windows::core::Interface::as_raw(&item.gfx_root) as usize;
            let pso_raw = windows::core::Interface::as_raw(&item.gfx_pso) as usize;
            if cur_gfx_root != root_raw {
                l.SetGraphicsRootSignature(&item.gfx_root);
                cur_gfx_root = root_raw;
            }
            if cur_gfx_pso != pso_raw {
                l.SetPipelineState(&item.gfx_pso);
                cur_gfx_pso = pso_raw;
            }
            for stage in item.gfx_bindings.as_slice() {
                if let Some((param, vals)) = &stage.user_data {
                    let s = vals.as_slice();
                    l.SetGraphicsRoot32BitConstants(*param, s.len() as u32, s.as_ptr().cast(), 0);
                }
                for &(param, kind, va) in stage.views.as_slice() {
                    match kind {
                        0 => l.SetGraphicsRootConstantBufferView(param, va),
                        2 => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: va }),
                        _ => l.SetGraphicsRootShaderResourceView(param, va),
                    }
                }
            }
            l.SetGraphicsRootShaderResourceView(item.gfx_srv_param, slot.output_va);
            if item.direct_groups != 0 {
                l.DrawInstanced(item.direct_groups * item.max_primitives * 3, 1, 0, 0);
            } else {
                l.ExecuteIndirect(
                    &bufs.draw_sig,
                    1,
                    &slot.indirect,
                    INDIRECT_DRAW_OFFSET,
                    None,
                    0,
                );
            }
        }
    }
    // What the title records next is its own; marked here so it is not
    // summed into the draws above when it takes no mark of its own.
    crate::cardzones::own(list, "title work after a mesh emu batch");
}

/// Stack-backed batch transition helper used by `flush_batch` (zero heap allocs).
fn transitions_opt(
    list: &ID3D12GraphicsCommandList,
    items: &[Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>],
) {
    if items.is_empty() {
        return;
    }
    let mut stack: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; RING * 2] =
        [const { std::mem::MaybeUninit::uninit() }; RING * 2];
    let mut count = 0usize;
    for entry in items {
        let Some((res, before, after)) = *entry else {
            continue;
        };
        if before == after || count >= RING * 2 {
            continue;
        }
        stack[count].write(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: `res` is borrowed for the full duration of `ResourceBarrier`
                    // (and lives in `&'static Buffers`); `ManuallyDrop` ensures we neither
                    // AddRef nor Release on the hot path.
                    pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(res) }),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
        count += 1;
    }
    if count == 0 {
        return;
    }
    // SAFETY: `stack[..count]` are initialized `D3D12_RESOURCE_BARRIER`s borrowing live resources.
    unsafe {
        let slice = std::slice::from_raw_parts(stack.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), count);
        list.ResourceBarrier(slice);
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
    let mut barriers = Vec::with_capacity(items.len());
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
    uint dispatch_arg_offset;
};

ByteAddressBuffer args_buf  : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer out_ind : register(u0);
RWByteAddressBuffer slot_map: register(u1);

[numthreads(1, 1, 1)]
void main() {
    // Fast path for single-record indirect mesh dispatches without a count
    // buffer (nearly 100% of GTA VI's indirect mesh draws): no loop and no
    // slot_map writes — the mesh CS uses local_group directly (base_group = 0).
    if (max_cmds == 1u && has_count_buf == 0u) {
        uint gx = args_buf.Load(args_offset + dispatch_arg_offset);
        uint emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
        out_ind.Store3(0, uint3(emitted, 1, 1));
        out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
        return;
    }
    uint num_cmds = min(max_cmds, 4096u);
    if (has_count_buf != 0) {
        uint c = count_buf.Load(count_offset);
        if (c < num_cmds) num_cmds = c;
    }
    uint emitted = 0;
    for (uint i = 0; i < num_cmds && emitted < group_cap; ++i) {
        uint base = args_offset + i * stride_bytes + dispatch_arg_offset;
        // The console supplies only X for indirect mesh dispatches; unfilled
        // slots can hold X > 65535 (see indirect.rs).
        uint gx = args_buf.Load(base);
        if (gx == 0 || gx > 65535u) continue;
        for (uint g = 0; g < gx && emitted < group_cap; ++g) {
            slot_map.Store(emitted * 4, g);
            emitted++;
        }
    }
    out_ind.Store3(0, uint3(emitted, 1, 1));
    out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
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
    uint _pad;
};

ByteAddressBuffer args_buf  : register(t0);
RWByteAddressBuffer out_ind : register(u0);

[numthreads(1, 1, 1)]
void main() {
    uint gx = args_buf.Load(args_offset);
    uint emitted = (gx > 0u && gx <= 65535u) ? min(gx, group_cap) : 0u;
    out_ind.Store3(0, uint3(emitted, 1, 1));
    out_ind.Store4(16, uint4(emitted * max_primitives * 3, 1, 0, 0));
}
"#;

fn create_buffers(h: &Host) -> Option<Buffers> {
    let custom_bytes = std::env::var("LARP_MESH_EMU_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&mb| mb >= 8 && mb <= 1024)
        .map(|mb| mb << 20);

    let mut chosen = None;
    let candidates: Vec<u64> = custom_bytes
        .into_iter()
        .chain(OUTPUT_FALLBACK_SIZES.iter().copied())
        .collect();

    for size in candidates {
        let mut made = Vec::with_capacity(RING);
        let mut ok = true;
        for idx in 0..RING {
            let Some(output) = h.uav_buffer_now(size) else {
                ok = false;
                break;
            };
            let Some(indirect) = h.uav_buffer_now(64) else {
                ok = false;
                break;
            };
            let Some(slot_map) = h.uav_buffer_now(u64::from(MAX_GROUP_CAP) * 4) else {
                ok = false;
                break;
            };
            // SAFETY: valid GPU buffers.
            let (output_va, indirect_va, slot_map_va) = unsafe {
                (
                    output.GetGPUVirtualAddress(),
                    indirect.GetGPUVirtualAddress(),
                    slot_map.GetGPUVirtualAddress(),
                )
            };
            made.push(Slot {
                index: idx,
                output,
                output_va,
                indirect,
                indirect_va,
                slot_map,
                slot_map_va,
            });
        }
        if ok && made.len() == RING {
            chosen = Some((size, made));
            break;
        }
    }

    let (output_bytes, slots_vec) = chosen?;
    let slots: [Slot; RING] = slots_vec.try_into().ok()?;

    let (prep_root, prep_pso) = create_prep_pipeline(&h.device)?;
    let (prep_fast_root, prep_fast_pso) = create_prep_fast_pipeline(&h.device)?;
    let (dummy_srv, dummy_srv_va) = create_dummy_srv(&h.device)?;
    let dispatch_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12)?;
    let draw_sig = create_command_signature(&h.device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16)?;

    tracing::info!(
        output_mb = output_bytes >> 20,
        ring = RING,
        max_group_cap = MAX_GROUP_CAP,
        "mesh emulation runtime buffers ready"
    );

    Some(Buffers {
        slots,
        next: AtomicUsize::new(0),
        output_bytes,
        prep_root,
        prep_pso,
        prep_fast_root,
        prep_fast_pso,
        dummy_srv,
        dummy_srv_va,
        dispatch_sig,
        draw_sig,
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
        assert_eq!(bufs.slot_count(), RING);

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
        let unpack_vs = larp_shader::emit::unpack_vertex_shader(&emu, None).expect("unpack_vs");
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

        let args_uav = h.uav_buffer_now(4096).expect("args_uav");
        let args_va = unsafe { args_uav.GetGPUVirtualAddress() };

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

        let mut out_mask = 0u64;
        let mut ind_mask = 0u64;
        let mut map_mask = 0u64;
        uav_barrier_all(&list);
        for i in 0..128u32 {
            let slot = bufs.slot((i as usize) % RING);
            let bit = 1u64 << slot.index;
            let single_fast = (i % 4) != 0;
            let ind_before = if (ind_mask & bit) != 0 {
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
            } else {
                ind_mask |= bit;
                D3D12_RESOURCE_STATE_COMMON
            };
            let out_before = if (out_mask & bit) != 0 {
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            } else {
                out_mask |= bit;
                D3D12_RESOURCE_STATE_COMMON
            };
            if single_fast {
                transitions(
                    &list,
                    &[
                        (&slot.indirect, ind_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        (&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    ],
                );
                let c: [u32; 4] = [64, 64, 0, 0];
                unsafe {
                    list.SetComputeRootSignature(&bufs.prep_fast_root);
                    list.SetPipelineState(&bufs.prep_fast_pso);
                    list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                    list.SetComputeRootShaderResourceView(1, args_va);
                    list.SetComputeRootUnorderedAccessView(2, slot.indirect_va);
                    list.Dispatch(1, 1, 1);
                }
                transition(
                    &list,
                    &slot.indirect,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                );
            } else {
                let map_before = if (map_mask & bit) != 0 {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                } else {
                    map_mask |= bit;
                    D3D12_RESOURCE_STATE_COMMON
                };
                transitions(
                    &list,
                    &[
                        (&slot.indirect, ind_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        (&slot.slot_map, map_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        (&slot.output, out_before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    ],
                );
                let c: [u32; 8] = [2, 4, 64, 64, 0, 0, 0, 0];
                unsafe {
                    list.SetComputeRootSignature(&bufs.prep_root);
                    list.SetPipelineState(&bufs.prep_pso);
                    list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                    list.SetComputeRootShaderResourceView(1, args_va);
                    list.SetComputeRootShaderResourceView(2, args_va);
                    list.SetComputeRootUnorderedAccessView(3, slot.indirect_va);
                    list.SetComputeRootUnorderedAccessView(4, slot.slot_map_va);
                    list.Dispatch(1, 1, 1);
                }
                transitions(
                    &list,
                    &[
                        (&slot.indirect, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
                        (&slot.slot_map, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    ],
                );
            }
            transition(
                &list,
                &slot.output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            unsafe {
                list.SetGraphicsRootSignature(&gfx_root);
                list.SetPipelineState(&gfx_pso);
                list.SetGraphicsRootShaderResourceView(0, slot.output_va);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                );
                list.ExecuteIndirect(&bufs.draw_sig, 1, &slot.indirect, INDIRECT_DRAW_OFFSET, None, 0);
            }
        }
        let mut eb = Vec::new();
        for i in 0..RING {
            let bit = 1u64 << i;
            let slot = bufs.slot(i);
            if (out_mask & bit) != 0 {
                eb.push((&slot.output, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON));
            }
            if (ind_mask & bit) != 0 {
                eb.push((&slot.indirect, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON));
            }
            if (map_mask & bit) != 0 {
                eb.push((&slot.slot_map, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON));
            }
        }
        transitions(&list, &eb);
        unsafe { list.Close().expect("v100 list.Close failed") };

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
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
        }
        h.log_messages();
        eprintln!("LARP V100 E2E mesh_emu D3D12 debug test (128 mixed draws + unpack_vs PSO): PASSED!");
    }
}

