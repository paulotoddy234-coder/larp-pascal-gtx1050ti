use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{Global, Texture, LAYOUT_UNDEFINED};
use crate::askwhy::Who;

static ENABLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn enable() {
    ENABLED.store(true, Relaxed);
}

pub(crate) fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

pub(crate) fn state(layout: u32, flags: u32) -> D3D12_RESOURCE_STATES {
    let read = 0xc0 | 0x800;
    let depth = if flags & 2 != 0 { 0x20 } else { 0 };
    let bits = match layout {
        0 | 18 | 24 | 30 | 31 | LAYOUT_UNDEFINED => 0,
        1 | 19 | 25 => read | depth,
        2 => 0x4,
        3 | 20 | 26 => 0x8,
        4 => 0x10,
        5 => 0x20,
        6 | 21 | 27 => read,
        7 | 22 | 28 => 0x800,
        8 | 23 | 29 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        11 => 0x100_0000,
        _ => crate::host::fail(format_args!("legacy barriers: unsupported texture layout {layout}")),
    };
    D3D12_RESOURCE_STATES(crate::host::legal_for(flags, bits) as i32)
}

fn subresources(sub: [u32; 6], [mips, slices, planes]: [u32; 3]) -> smallvec::SmallVec<[u32; 4]> {
    if sub[1] == 0 {
        if sub[0] == u32::MAX || sub[0] < mips.saturating_mul(slices).saturating_mul(planes) {
            return smallvec::smallvec![sub[0]];
        }
        return smallvec::SmallVec::new();
    }
    let mut indices = smallvec::SmallVec::new();
    for plane in sub[4]..sub[4].saturating_add(sub[5]).min(planes) {
        for slice in sub[2]..sub[2].saturating_add(sub[3]).min(slices) {
            for mip in sub[0]..sub[0].saturating_add(sub[1]).min(mips) {
                indices.push(mip + slice * mips + plane * mips * slices);
            }
        }
    }
    indices
}

fn uav() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }),
        },
    }
}

// #167: a discard flag alone says nothing about the backing allocation.
// Require positive placement evidence even when the debug layer is absent.
fn alias(resource: &ID3D12Resource) -> Option<D3D12_RESOURCE_BARRIER> {
    if !crate::poolheap::holds_alias_heap(resource) && !crate::texheap::is_placed(resource) {
        return None;
    }
    Some(D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: ManuallyDrop::new(None),
                pResourceAfter: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    })
}

fn transition(resource: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES, sub: u32) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: sub,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

pub(super) fn record(list: &ID3D12GraphicsCommandList, globals: &[Global], textures: &[Texture]) {
    if !globals.is_empty() {
        unsafe { list.ResourceBarrier(&[uav()]); }
    }
    for t in textures {
        let Some(resource) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
        let desc = unsafe { resource.GetDesc() };
        let from = state(t.layout[0], desc.Flags.0 as u32);
        let to = state(t.layout[1], desc.Flags.0 as u32);
        if (t.layout[0] == LAYOUT_UNDEFINED || t.flags & 1 != 0)
            && let Some(activation) = alias(resource)
        {
            unsafe { list.ResourceBarrier(&[activation]); }
        }
        if from != to {
            // The common all-subresources transition needs neither a shape
            // lookup nor heap storage. Keep activation before transition (#167).
            if t.sub[0] == u32::MAX && t.sub[1] == 0 {
                unsafe { list.ResourceBarrier(&[transition(resource, from, to, u32::MAX)]); }
                continue;
            }
            let indices = subresources(t.sub, crate::resource::shape_of(resource, &desc));
            let barriers: smallvec::SmallVec<[D3D12_RESOURCE_BARRIER; 4]> =
                indices.into_iter().map(|sub| transition(resource, from, to, sub)).collect();
            if !barriers.is_empty() {
                unsafe { list.ResourceBarrier(&barriers); }
            }
        } else if from == D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            unsafe { list.ResourceBarrier(&[uav()]); }
        }
    }
}

#[derive(Default)]
pub(crate) struct Buffers {
    states: HashMap<usize, (ID3D12Resource, Option<D3D12_RESOURCE_STATES>)>,
    /// Host-internal textures tracked from COMMON (`texture::alias` placed
    /// targets). `finish` returns them to COMMON with the buffers above.
    resources: HashMap<usize, (ID3D12Resource, D3D12_RESOURCE_STATES)>,
    compute: Option<bool>,
}

fn buffer_state(who: Who, compute: bool) -> D3D12_RESOURCE_STATES {
    match who {
        Who::RootUav | Who::TableUav => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        Who::CopyDest => D3D12_RESOURCE_STATE_COPY_DEST,
        _ if compute => D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
            | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
            | D3D12_RESOURCE_STATE_COPY_SOURCE,
        _ => D3D12_RESOURCE_STATE_GENERIC_READ,
    }
}

impl Buffers {
    pub(crate) fn clear(&mut self) {
        self.states.clear();
        self.resources.clear();
        self.compute = None;
    }

    pub(crate) fn use_buffer(&mut self, list: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource, who: Who) -> bool {
        let (_, stored) = self.states.entry(buffer.as_raw() as usize).or_insert_with(|| {
            let mut heap = D3D12_HEAP_PROPERTIES::default();
            let desc = unsafe { buffer.GetDesc() };
            let ok = unsafe { buffer.GetHeapProperties(Some(&mut heap), None) }.is_ok();
            let track = ok && heap.Type == D3D12_HEAP_TYPE_DEFAULT &&
                desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
            (buffer.clone(), track.then_some(D3D12_RESOURCE_STATE_COMMON))
        });
        let Some(old) = *stored else { return false };
        let compute = *self.compute.get_or_insert_with(|| unsafe { list.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE);
        let next = buffer_state(who, compute);
        if old != next {
            unsafe { list.ResourceBarrier(&[crate::host::transition(buffer, old, next)]); }
            *stored = Some(next);
            return true;
        }
        false
    }

    /// Tracks a host-internal texture (such as a placed alias target the title
    /// does not track) as starting in COMMON, recording a legacy transition to
    /// `next` whenever its tracked state changes. `finish` restores every
    /// tracked texture to COMMON. Returns true when a transition was recorded.
    pub(crate) fn use_resource(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        resource: &ID3D12Resource,
        next: D3D12_RESOURCE_STATES,
    ) -> bool {
        let (_, old) = self
            .resources
            .entry(resource.as_raw() as usize)
            .or_insert_with(|| (resource.clone(), D3D12_RESOURCE_STATE_COMMON));
        if *old == next {
            return false;
        }
        let before = *old;
        unsafe { list.ResourceBarrier(&[crate::host::transition(resource, before, next)]); }
        *old = next;
        true
    }

    pub(crate) fn finish(&mut self, list: &ID3D12GraphicsCommandList) {
        let mut barriers: Vec<_> = self.states.drain().filter_map(|(_, (buffer, old))| {
            let old = old?;
            if old == D3D12_RESOURCE_STATE_COMMON { return None; }
            Some((buffer, old))
        }).collect();
        barriers.extend(self.resources.drain().filter_map(|(_, (resource, old))| {
            (old != D3D12_RESOURCE_STATE_COMMON).then_some((resource, old))
        }));
        let transitions: Vec<_> = barriers.iter().map(|(buffer, old)| {
            crate::host::transition(buffer, *old, D3D12_RESOURCE_STATE_COMMON)
        }).collect();
        if !transitions.is_empty() {
            unsafe { list.ResourceBarrier(&transitions); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warp_device() -> ID3D12Device {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok() {
                if let Some(debug) = debug {
                    debug.EnableDebugLayer();
                }
            }
            let adapter: IDXGIAdapter = CreateDXGIFactory1::<IDXGIFactory4>().unwrap().EnumWarpAdapter().unwrap();
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            device.unwrap()
        }
    }

    #[test]
    fn legacy_warp_copy_and_texture_transitions() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok() {
                if let Some(debug) = debug { debug.EnableDebugLayer(); }
            }
            let adapter: IDXGIAdapter = CreateDXGIFactory1::<IDXGIFactory4>().unwrap().EnumWarpAdapter().unwrap();
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
            }).unwrap();
            let make = |desc: &D3D12_RESOURCE_DESC, heap_type, state| {
                let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() };
                let mut resource: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut resource).unwrap();
                resource.unwrap()
            };
            let buffer_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256, Height: 1,
                DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
            };
            let upload = make(&buffer_desc, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let back = make(&buffer_desc, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let card_desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..buffer_desc };
            let card = make(&card_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::write_bytes(ptr.cast::<u8>(), 0x5a, 256);
            upload.Unmap(0, None);
            let mut tracked = Buffers::default();
            tracked.use_buffer(&list, &card, Who::CopyDest);
            list.CopyBufferRegion(&card, 0, &upload, 0, 256);
            let scratch = make(&card_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            tracked.use_buffer(&list, &card, Who::CopySource);
            tracked.use_buffer(&list, &scratch, Who::CopyDest);
            list.CopyBufferRegion(&scratch, 0, &card, 0, 256);
            tracked.use_buffer(&list, &scratch, Who::CopySource);
            tracked.use_buffer(&list, &card, Who::CopyDest);
            list.CopyBufferRegion(&card, 0, &scratch, 0, 256);
            tracked.use_buffer(&list, &card, Who::CopySource);
            list.CopyBufferRegion(&back, 0, &card, 0, 256);
            tracked.finish(&list);
            let texture_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 32, Height: 32, MipLevels: 2,
                DepthOrArraySize: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..Default::default()
            };
            let src = make(&texture_desc, D3D12_HEAP_TYPE_DEFAULT, state(0, 0));
            let dst = make(&texture_desc, D3D12_HEAP_TYPE_DEFAULT, state(0, 0));
            let barrier = |resource: &ID3D12Resource, from, to| Texture {
                sync: [1, 1], access: [0, 0], layout: [from, to],
                resource: resource.as_raw(), sub: super::super::WHOLE, flags: 0,
            };
            assert!(!crate::poolheap::holds_alias_heap(&src));
            assert!(!crate::poolheap::holds_alias_heap(&dst));
            let heap_properties = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default()
            };
            let allocation = device.GetResourceAllocationInfo(0, &[texture_desc]);
            let mut heap: Option<ID3D12Heap> = None;
            device.CreateHeap(&D3D12_HEAP_DESC {
                SizeInBytes: allocation.SizeInBytes,
                Properties: heap_properties,
                Alignment: allocation.Alignment,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            }, &mut heap).unwrap();
            let heap = heap.unwrap();
            let mut placed: Option<ID3D12Resource> = None;
            device.CreatePlacedResource(&heap, 0, &texture_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed).unwrap();
            let placed = placed.unwrap();
            assert!(crate::poolheap::hold(&placed, &heap));
            assert!(crate::poolheap::holds_alias_heap(&placed));
            assert!(alias(&src).is_none());
            assert!(alias(&dst).is_none());
            assert_eq!(alias(&placed).unwrap().Type, D3D12_RESOURCE_BARRIER_TYPE_ALIASING);
            // All three declarations look like alias activations at the
            // title boundary. Only the resource in the shared host heap
            // should get an aliasing barrier; all still get transitions.
            record(&list, &[super::super::FULL], &[
                barrier(&src, LAYOUT_UNDEFINED, 7),
                Texture { flags: 1, ..barrier(&dst, 0, 8) },
                barrier(&placed, LAYOUT_UNDEFINED, 8),
            ]);
            list.CopyResource(&placed, &src);
            record(&list, &[], &[barrier(&placed, 8, 0)]);
            list.CopyResource(&dst, &src);
            record(&list, &[], &[barrier(&src, 7, 0), barrier(&dst, 8, 1)]);
            record(&list, &[], &[barrier(&dst, 1, 0)]);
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
            ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut ptr)).unwrap();
            assert_eq!(std::slice::from_raw_parts(ptr.cast::<u8>(), 256), &[0x5a; 256]);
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
    fn legacy_layouts_and_ranges() {
        assert_eq!(state(0, 0), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(state(31, 0), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(state(u32::MAX, 0), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(state(2, 1), D3D12_RESOURCE_STATE_RENDER_TARGET);
        assert_eq!(state(20, 4), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        assert_eq!(state(8, 0), D3D12_RESOURCE_STATE_COPY_DEST);
        assert_eq!(state(22, 0), D3D12_RESOURCE_STATE_COPY_SOURCE);
        assert_eq!(state(19, 2).0, 0x8e0);
        assert_eq!(state(19, 8).0, 0x800);
        assert_eq!(subresources([u32::MAX, 0, 0, 0, 0, 0], [4, 3, 2]).as_slice(), &[u32::MAX]);
        assert_eq!(subresources([1, 2, 1, 2, 1, 1], [4, 3, 2]).as_slice(), &[17, 18, 21, 22]);
        assert!(!subresources([1, 2, 1, 2, 1, 1], [4, 3, 2]).spilled());
        let large = subresources([0, 4, 0, 3, 0, 2], [4, 3, 2]);
        assert!(large.into_iter().eq(0..24));
        assert!(subresources([24, 0, 0, 0, 0, 0], [4, 3, 2]).is_empty());
        assert_eq!(buffer_state(Who::RootUav, false), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        assert_eq!(buffer_state(Who::CopyDest, false), D3D12_RESOURCE_STATE_COPY_DEST);
        assert_eq!(buffer_state(Who::Indirect, false), D3D12_RESOURCE_STATE_GENERIC_READ);
    }

    #[test]
    fn legacy_warp_alias_texture_states_close_and_execute_direct_and_compute() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        for compute in [false, true] {
            let device = warp_device();
            unsafe {
                let kind = if compute {
                    D3D12_COMMAND_LIST_TYPE_COMPUTE
                } else {
                    D3D12_COMMAND_LIST_TYPE_DIRECT
                };
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
                    .unwrap();
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, kind, &alloc, None)
                    .unwrap();
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    CreationNodeMask: 1,
                    VisibleNodeMask: 1,
                    ..Default::default()
                };
                let make = |state| {
                    let mut resource: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource)
                        .unwrap();
                    resource.unwrap()
                };
                let from = make(D3D12_RESOURCE_STATE_COMMON);
                let to = make(D3D12_RESOURCE_STATE_COMMON);
                let shader_read = if compute {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                } else {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                };
                let mut tracked = Buffers::default();
                list.ResourceBarrier(&[crate::host::transition(
                    &from,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                for _ in 0..2 {
                    assert!(tracked.use_resource(&list, &to, D3D12_RESOURCE_STATE_COPY_DEST));
                    if compute {
                        let dst = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&to),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        let src = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&from),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                    } else {
                        list.CopyResource(&to, &from);
                    }
                    assert!(tracked.use_resource(&list, &to, shader_read));
                }
                assert!(!tracked.use_resource(&list, &to, shader_read));
                tracked.finish(&list);
                assert!(tracked.resources.is_empty() && tracked.states.is_empty());
                // After finish the alias target is back in COMMON; a fresh use
                // starts with COMMON -> COPY_DEST (validated by the debug layer).
                assert!(tracked.use_resource(&list, &to, D3D12_RESOURCE_STATE_COPY_DEST));
                tracked.finish(&list);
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
                if let Ok(info) = device.cast::<ID3D12InfoQueue>() {
                    for i in 0..info.GetNumStoredMessages() {
                        let mut size = 0;
                        if info.GetMessage(i, None, &mut size).is_err() || size == 0 {
                            continue;
                        }
                        let mut storage = vec![0u64; size.div_ceil(8)];
                        let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
                        info.GetMessage(i, Some(message), &mut size).unwrap();
                        let message = &*message;
                        let body =
                            std::slice::from_raw_parts(message.pDescription, message.DescriptionByteLength);
                        assert!(
                            message.Severity.0 > D3D12_MESSAGE_SEVERITY_ERROR.0,
                            "compute={compute}: {}",
                            String::from_utf8_lossy(body)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn compat_legacy_compute_buffer_read_states_are_legal() {
    let read = buffer_state(Who::Indirect, true);
    assert_eq!(read, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        | D3D12_RESOURCE_STATE_COPY_SOURCE);
    assert_eq!(buffer_state(Who::RootUav, true), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    assert_eq!(buffer_state(Who::CopyDest, true), D3D12_RESOURCE_STATE_COPY_DEST);
}
