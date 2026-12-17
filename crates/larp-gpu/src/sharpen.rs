//! Sharpening of the upscaled picture, one strength for whichever upscaler
//! answers the title's (the layer's settings, [`ask`]): DLSS sharpens via
//! [`record`] with AMD FidelityFX RCAS (default, with anti-ringing + denoise)
//! or AMD FidelityFX CAS (`LARP_SHARPEN_MODE=cas`); FSR keeps its own native
//! RCAS by default unless `LARP_FSR_RCAS` opts into the layer's HDR-safe
//! RCAS/CAS pass (`prepare_target` + `record_from`).
//!
//! # HDR-safe math (`SHARPEN_HDR`)
//!
//! When the upscaler runs pre-tonemap on linear, scene-referred HDR
//! (`FFX_HDR`), naive sharpening creates dark halos around bright edges and
//! spikes specular highlights into bloom blowups. Both RCAS and CAS wrap their
//! taps in a hue-preserving perceptual Reinhard transform
//! (`tm = sqrt(m / (1 + m))`), run in `[0, 1)`, and invert back to linear HDR
//! with a local neighborhood radiance ceiling so highlights stay crisp without
//! fireflies or halo rings.
//!
//! Ported from `vodka` (`crates/larp-gpu/src/sharpen.rs`, GPL-3.0-or-later)
//! and wired into `crate::fsr` via zero-copy `prepare_target` + `record_from`,
//! with `LARP_FSR_RCAS` strictly opt-in.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_COPY_SOURCE, LAYOUT_UNORDERED_ACCESS};
use crate::host::HostList;

/// Which sharpening filter runs (`Mode::Rcas` by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Mode {
    /// AMD FidelityFX RCAS: analytical anti-ringing lobe bounds + single-pixel
    /// noise damping.
    Rcas = 0,
    /// AMD FidelityFX CAS: 3x3 contrast-adaptive micro-contrast sharpening.
    Cas = 1,
}

impl Mode {
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Cas,
            _ => Self::Rcas,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Rcas => "AMD RCAS",
            Self::Cas => "AMD CAS",
        }
    }

    fn index(self, hdr: bool) -> usize {
        (self as usize) * 2 + usize::from(hdr)
    }
}

/// How [`crate::fsr`] applies sharpening on a dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FsrPlan {
    Off,
    Native(f32),
    HdrRcas(f32),
}

fn parse_fsr_plan(override_var: Option<&str>, user_strength: f32) -> FsrPlan {
    let s = if user_strength.is_finite() { user_strength.clamp(0.0, 1.0) } else { 0.0 };
    let native_or_off = || if s > 0.0 { FsrPlan::Native(s) } else { FsrPlan::Off };
    let Some(raw) = override_var else {
        return native_or_off();
    };
    let v = raw.trim();
    if v.is_empty() {
        return native_or_off();
    }
    let lower = v.to_ascii_lowercase();
    if matches!(lower.as_str(), "native" | "0" | "off" | "false" | "no") {
        return native_or_off();
    }
    if matches!(lower.as_str(), "on" | "true" | "yes" | "hdr" | "rcas" | "cas") {
        return FsrPlan::HdrRcas(if s > 0.0 { s } else { 0.5 });
    }
    if let Ok(val) = v.parse::<f32>()
        && val.is_finite()
    {
        return if val <= 0.0 { native_or_off() } else { FsrPlan::HdrRcas(val.clamp(0.0, 1.0)) };
    }
    native_or_off()
}

/// Effective sharpening plan for FSR (`LARP_FSR_RCAS`, strictly opt-in).
pub(crate) fn fsr_plan() -> FsrPlan {
    static OVERRIDE: OnceLock<Option<String>> = OnceLock::new();
    let var = OVERRIDE
        .get_or_init(|| std::env::var("LARP_FSR_RCAS").ok())
        .as_deref();
    parse_fsr_plan(var, strength())
}

/// The strength asked for, 0 (off) to 1, as an `f32`'s bits.
static ASKED: AtomicU32 = AtomicU32::new(0);

/// Which sharpening filter is selected (`Mode::Rcas` by default, or `LARP_SHARPEN_MODE=cas`).
static MODE: AtomicU32 = AtomicU32::new(Mode::Rcas as u32);
static MODE_INIT: OnceLock<()> = OnceLock::new();

fn parse_mode(mode_var: Option<&str>, fsr_var: Option<&str>) -> Mode {
    if let Some(raw) = mode_var {
        let v = raw.trim();
        if !v.is_empty() {
            return if v.eq_ignore_ascii_case("cas") { Mode::Cas } else { Mode::Rcas };
        }
    }
    if let Some(raw) = fsr_var
        && raw.trim().eq_ignore_ascii_case("cas")
    {
        return Mode::Cas;
    }
    Mode::Rcas
}

fn ensure_mode_init() {
    MODE_INIT.get_or_init(|| {
        let selected = parse_mode(
            std::env::var("LARP_SHARPEN_MODE").ok().as_deref(),
            std::env::var("LARP_FSR_RCAS").ok().as_deref(),
        );
        MODE.store(selected as u32, Relaxed);
    });
}

/// Asks for a strength, 0 (off) to 1; taken at the next dispatch.
pub fn ask(strength: f64) {
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) as f32 } else { 0.0 };
    ASKED.store(s.to_bits(), Relaxed);
}

/// The strength asked for, 0 (off) to 1.
pub fn strength() -> f32 {
    f32::from_bits(ASKED.load(Relaxed))
}

/// Selects the sharpening filter (`0` = RCAS, `1` = CAS); taken at the next dispatch.
pub fn ask_mode(mode: u32) {
    let _ = MODE_INIT.set(());
    MODE.store(Mode::from_u32(mode) as u32, Relaxed);
}

/// The currently selected sharpening filter.
pub fn mode() -> Mode {
    ensure_mode_init();
    Mode::from_u32(MODE.load(Relaxed))
}

const GROUP_DIM: u32 = 8;

/// Views in our heap, used as a ring: a pass writes two (our scratch texture's
/// SRV, the title output's UAV), which last until its list has run.
const VIEWS: u32 = 64;

/// The first subresource, as a barrier's range.
const FIRST: [u32; 6] = [0; 6];

/// Why the pass was given up for the run.
static GIVEN_UP: OnceLock<String> = OnceLock::new();
/// The frame of the last evaluation (0: none yet) and whether it was linear HDR.
static LAST_PASS: AtomicU64 = AtomicU64::new(0);
static HDR: AtomicBool = AtomicBool::new(false);
/// Passes recorded since the last report; scratch textures made since start.
static PASSES: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("sharpening: HDR-safe RCAS/CAS given up for the run; upscaled picture is not sharpened: {why}");
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    width: u32,
    height: u32,
    strength: f32,
    _pad: u32,
}

const CONSTANTS: u32 = (size_of::<Params>() / 4) as u32;
const _: () = assert!(CONSTANTS == 4);

const SHADER_BODY: &str = r#"
cbuffer Params : register(b0) {
    uint g_width;
    uint g_height;
    float g_strength;
    uint g_pad;
};

Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

float3 sanitize(float3 c) {
    return float3(
        (c.r > 0.0) ? min(c.r, 65000.0) : 0.0,
        (c.g > 0.0) ? min(c.g, 65000.0) : 0.0,
        (c.b > 0.0) ? min(c.b, 65000.0) : 0.0
    );
}

float4 load_clamped(int2 p) {
    int2 q = clamp(p, int2(0, 0), int2((int)g_width - 1, (int)g_height - 1));
    return g_src.Load(int3(q, 0));
}

float3 to_work(float3 c) {
    c = sanitize(c);
#if SHARPEN_HDR
    // Hue-preserving perceptual Reinhard: maps linear [0, +inf) -> [0, 1)
    // with ~gamma-2 perceptual spacing in shadows/midtones and smooth roll-off
    // on bright specular highlights.
    float m = max(c.r, max(c.g, c.b));
    float tm = sqrt(m / (1.0 + m));
    return (m > 1e-6) ? c * (tm / m) : float3(0.0, 0.0, 0.0);
#else
    return saturate(c);
#endif
}

float3 from_work(float3 t, float max_linear) {
#if SHARPEN_HDR
    t = max(t, 0.0);
    float tm = max(t.r, max(t.g, t.b));
    if (tm <= 1e-6) {
        return float3(0.0, 0.0, 0.0);
    }
    float u = min(tm, 0.9999);
    float u2 = u * u;
    float m = u2 / max(1.0 - u2, 1e-4);
    // Bound linear peak relative to local neighborhood so highlights never
    // spike near the Reinhard asymptote into bloom blowups or fireflies.
    m = min(m, max_linear * 1.25 + 0.25);
    return t * (m / tm);
#else
    return saturate(t);
#endif
}

float fast_luma(float3 c) {
    return 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
}

float max3(float3 v) {
    return max(v.r, max(v.g, v.b));
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_width || tid.y >= g_height) {
        return;
    }
    int2 pos = int2(tid.xy);
    float4 center = load_clamped(pos);
    float3 b_lin = sanitize(load_clamped(pos + int2( 0, -1)).rgb);
    float3 d_lin = sanitize(load_clamped(pos + int2(-1,  0)).rgb);
    float3 e_lin = sanitize(center.rgb);
    float3 f_lin = sanitize(load_clamped(pos + int2( 1,  0)).rgb);
    float3 h_lin = sanitize(load_clamped(pos + int2( 0,  1)).rgb);

    float3 b = to_work(b_lin);
    float3 d = to_work(d_lin);
    float3 e = to_work(e_lin);
    float3 f = to_work(f_lin);
    float3 h = to_work(h_lin);

    float max_lin = max(max(max(max3(b_lin), max3(d_lin)), max(max3(f_lin), max3(h_lin))), max3(e_lin));
    float s = saturate(g_strength);

#if SHARPEN_CAS
    // AMD FidelityFX CAS (Contrast Adaptive Sharpening) with 3x3 soft min/max.
    float3 a_lin = sanitize(load_clamped(pos + int2(-1, -1)).rgb);
    float3 c_lin = sanitize(load_clamped(pos + int2( 1, -1)).rgb);
    float3 g_lin = sanitize(load_clamped(pos + int2(-1,  1)).rgb);
    float3 i_lin = sanitize(load_clamped(pos + int2( 1,  1)).rgb);
    float3 a = to_work(a_lin);
    float3 c = to_work(c_lin);
    float3 g = to_work(g_lin);
    float3 i = to_work(i_lin);
    max_lin = max(max_lin, max(max(max3(a_lin), max3(c_lin)), max(max3(g_lin), max3(i_lin))));

    float3 mnRGB = min(min(min(d, e), min(f, b)), h);
    float3 mnRGB2 = min(mnRGB, min(min(a, c), min(g, i)));
    mnRGB += mnRGB2;

    float3 mxRGB = max(max(max(d, e), max(f, b)), h);
    float3 mxRGB2 = max(mxRGB, max(max(a, c), max(g, i)));
    mxRGB += mxRGB2;

    float3 rcpMRGB = rcp(max(mxRGB, 1e-5));
    float3 ampRGB = sqrt(saturate(min(mnRGB, 2.0 - mxRGB) * rcpMRGB));

    float3 wRGB = ampRGB * (-0.2 * s);
    float3 rcpWeightRGB = rcp(1.0 + 4.0 * wRGB);
    float3 outRGB = (b * wRGB + d * wRGB + f * wRGB + h * wRGB + e) * rcpWeightRGB;
#else
    // AMD FidelityFX RCAS (Robust Contrast Adaptive Sharpening) with single-
    // pixel denoise damping and analytical anti-ringing lobe bounds.
    float bL = fast_luma(b);
    float dL = fast_luma(d);
    float eL = fast_luma(e);
    float fL = fast_luma(f);
    float hL = fast_luma(h);

    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float maxL = max(max(max(bL, dL), max(fL, hL)), eL);
    float minL = min(min(min(bL, dL), min(fL, hL)), eL);
    nz = saturate(abs(nz) * rcp(max(maxL - minL, 1e-5)));
    nz = -0.5 * nz + 1.0;

    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));

    float3 hitMin = min(mn4, e) * rcp(max(4.0 * mx4, 1e-5));
    float3 hitMax = (1.0 - max(mx4, e)) * rcp(min(4.0 * mn4 - 4.0, -1e-5));
    float3 lobeRGB = max(-hitMin, hitMax);

    // RCAS limit: 0.25 - 1/16 = 0.1875.
    float lobe = max(-0.1875, min(max3(lobeRGB), 0.0)) * s * nz;
    float3 outRGB = (lobe * (b + d + f + h) + e) * rcp(4.0 * lobe + 1.0);
#endif

    g_dst[pos] = float4(from_work(outRGB, max_lin), center.a);
}
"#;

/// The HLSL compute shader source for `mode` (RCAS or CAS) and `hdr` (linear
/// HDR or SDR).
fn source(mode: Mode, hdr: bool) -> String {
    format!(
        "#define SHARPEN_HDR {}\n#define SHARPEN_CAS {}\n{SHADER_BODY}",
        u8::from(hdr),
        u8::from(mode == Mode::Cas),
    )
}

/// What the pass records with: the heap of its views, the root signature,
/// pipelines for `(RCAS|CAS) x (SDR|HDR)`, and our scratch texture.
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    pipelines: [OnceLock<Option<ID3D12PipelineState>>; 4],
    copy: Mutex<Option<ID3D12Resource>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        Pass::new(device)
            .map_err(|e| give_up(format!("its heap or root signature ({e})")))
            .ok()
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        // t0, then u0.
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
        ];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameters and ranges;
        // the blob's bytes are used before it is dropped; plain heap creation.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                pipelines: [OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new()],
                copy: Mutex::new(None),
            })
        }
    }

    /// The pipeline for `(mode, hdr)`.
    fn pipeline(&self, device: &ID3D12Device, mode: Mode, hdr: bool) -> Option<&ID3D12PipelineState> {
        self.pipelines[mode.index(hdr)]
            .get_or_init(|| {
                let made = self.make(device, mode, hdr);
                made.map_err(|e| give_up(format!("{} pipeline, HDR {hdr} ({e})", mode.label())))
                    .ok()
            })
            .as_ref()
    }

    fn make(&self, device: &ID3D12Device, mode: Mode, hdr: bool) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let code = crate::host::compile(&source(mode, hdr), s!("main"), s!("cs_5_1"))?;
        // SAFETY: the description points at the live code and root signature.
        unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
        }
    }

    /// Our scratch UAV texture matching `desc`'s size and format.
    fn copy(
        &self,
        device: &ID3D12Device,
        desc: &D3D12_RESOURCE_DESC,
        mode: Mode,
        hdr: bool,
        strength: f32,
    ) -> Option<ID3D12Resource> {
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = copy.as_ref() {
            // SAFETY: a live resource.
            let d = unsafe { c.GetDesc() };
            if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
                return Some(c.clone());
            }
        }
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.DepthOrArraySize != 1
            || desc.SampleDesc.Count != 1
        {
            give_up(format!("the output is no plain 2D texture ({desc:?})"));
            return None;
        }
        if !usable(device, desc.Format) {
            give_up(format!(
                "the output's format {} cannot be loaded and stored by shaders on this host",
                desc.Format.0
            ));
            return None;
        }
        let made_desc = D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..*desc
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture; starts in legacy UAV state so
        // the upscaler can write directly into it before RCAS/CAS sharpens into
        // the title's output.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &made_desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut made,
            )
        };
        let made = match (result, made) {
            (Ok(()), Some(t)) => t,
            (result, _) => {
                give_up(format!(
                    "a scratch target ({}x{}, format {}: {result:?})",
                    desc.Width, desc.Height, desc.Format.0
                ));
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
        MADE.fetch_add(1, Relaxed);
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            format = desc.Format.0,
            filter = mode.label(),
            space = if hdr { "linear HDR" } else { "SDR" },
            strength,
            "sharpening: {} on upscaled picture; scratch target made",
            mode.label(),
        );
        *copy = Some(made.clone());
        Some(made)
    }
}

/// Whether shaders on the host can load from `format` and store to it through
/// a typed unordered access view.
fn usable(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 != 0
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

/// Prepares our scratch UAV texture for the upscaler (FSR / DLSS) to write
/// directly into when HDR-safe sharpening is active, avoiding a full-frame
/// `CopyTextureRegion` on the title's output texture.
pub(crate) fn prepare_target(output: *mut c_void, hdr: bool, strength: f32) -> Option<(ID3D12Resource, f32, Mode)> {
    LAST_PASS.store(crate::frame::current().max(1), Relaxed);
    HDR.store(hdr, Relaxed);
    if strength <= 0.0 || GIVEN_UP.get().is_some() {
        return None;
    }
    let mode = mode();
    // SAFETY: the host texture of the title's output, alive through this call.
    let output = unsafe { ID3D12Resource::from_raw_borrowed(&output) }?;
    let host = crate::host::host()?;
    let pass = pass(&host.device)?;
    let _pipeline = pass.pipeline(&host.device, mode, hdr)?;
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    pass.copy(&host.device, &desc, mode, hdr, strength)
        .map(|src| (src, strength, mode))
}

/// Runs RCAS or CAS sharpening reading directly from `src` (which the upscaler
/// just wrote in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`) and writing into the
/// title's `output` (already in `LAYOUT_UNORDERED_ACCESS`), with zero full-frame
/// copy.
pub(crate) fn record_from(
    list: &HostList,
    state: &mut crate::draw::State,
    src: &ID3D12Resource,
    output: *mut c_void,
    hdr: bool,
    strength: f32,
    mode: Mode,
) {
    if GIVEN_UP.get().is_some() {
        return;
    }
    // SAFETY: the host texture of the title's output, alive through this call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else {
        return;
    };
    let Some(host) = crate::host::host() else { return };
    let Some(pass) = pass(&host.device) else { return };
    let Some(pipeline) = pass.pipeline(&host.device, mode, hdr) else {
        return;
    };
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    let (width, height) = (desc.Width as u32, desc.Height);
    let params = Params {
        width,
        height,
        strength,
        _pad: 0,
    };
    let slot = pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: pass.cpu + ((slot + at) * pass.step) as usize,
    };
    let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    let zone_name = match mode {
        Mode::Rcas => "layer: AMD RCAS sharpening (HDR-safe)",
        Mode::Cas => "layer: AMD CAS sharpening (HDR-safe)",
    };
    crate::cardzones::own(list, zone_name);
    list.flush_barriers();
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("{} sharpening (ours): zero-copy sharpen into output", mode.label()));
    let l = &list.list;
    // SAFETY: an open list; slots of our heap; `src` kept alive on the list and
    // `output` live; our heap, root signature and pipeline live for the process.
    // `src` is a layer-owned resource using legacy states, staying in
    // `UNORDERED_ACCESS` outside the shader read.
    unsafe {
        host.device.CreateShaderResourceView(src, Some(&read), cpu(0));
        crate::shows::wrote(cpu(0), Some(src), "as sharpener's view of upscaler scratch output");
        host.device
            .CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
        crate::shows::wrote(cpu(1), Some(output), "as sharpener's view of the upscaled picture");
        l.ResourceBarrier(&[crate::host::transition(
            src,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(pipeline);
        l.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const params).cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            },
        );
        l.Dispatch(width.div_ceil(GROUP_DIM), height.div_ceil(GROUP_DIM), 1);
        l.ResourceBarrier(&[crate::host::transition(
            src,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    list.keep(src);
    state.after_foreign(list);
    PASSES.fetch_add(1, Relaxed);
}

/// Compatibility entry point for `crate::dlss::dispatch`: copies `output` into
/// our scratch UAV texture and runs [`record_from`] back into `output`.
pub(crate) fn record(list: &HostList, state: &mut crate::draw::State, output: *mut c_void, hdr: bool) {
    let strength = strength();
    let Some((src, s, mode)) = prepare_target(output, hdr, strength) else {
        return;
    };
    // SAFETY: the host texture of the title's output, alive through this call.
    let Some(out_res) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else {
        return;
    };
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    // `out_res` is a title texture driven by enhanced barriers; `src` is a
    // layer-owned resource created in legacy `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`,
    // so keep `src` strictly on legacy transitions to avoid mixing barrier models.
    let [out_to_src, out_back] =
        crate::barriers::around(out_res, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
    list.flush_barriers();
    // SAFETY: an open list, two live textures of identical format and size.
    unsafe {
        crate::barriers::record_textures(&list.list, &[out_to_src]);
        list.list.ResourceBarrier(&[crate::host::transition(
            &src,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.list
            .CopyTextureRegion(&location(&src), 0, 0, 0, &location(out_res), None);
        crate::barriers::record_textures(&list.list, &[out_back]);
        list.list.ResourceBarrier(&[crate::host::transition(
            &src,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    record_from(list, state, &src, output, hdr, s, mode);
}

/// For the settings menu: which sharpener runs, or why none.
pub fn status() -> String {
    let upscaler = crate::dlss::upscaler();
    if upscaler == crate::dlss::FSR {
        match fsr_plan() {
            FsrPlan::Off => return larp_core::i18n::text("status.sharpen_off").to_owned(),
            FsrPlan::Native(_) => return larp_core::i18n::text("status.sharpen_fsr").to_owned(),
            FsrPlan::HdrRcas(_) => {
                if let Some(why) = GIVEN_UP.get() {
                    return larp_core::i18n::format("status.sharpen_nis_failed", &[why]);
                }
                return format!("{} (HDR-safe) on FSR.", mode().label());
            }
        }
    }
    if strength() <= 0.0 {
        return larp_core::i18n::text("status.sharpen_off").to_owned();
    }
    if let Some(why) = GIVEN_UP.get() {
        return larp_core::i18n::format("status.sharpen_nis_failed", &[why]);
    }
    match upscaler {
        crate::dlss::DLSS if LAST_PASS.load(Relaxed) != 0 => {
            let space = if HDR.load(Relaxed) {
                larp_core::i18n::text("status.sharpen_mode_hdr")
            } else {
                "SDR"
            };
            format!("{} ({space}) on DLSS.", mode().label())
        }
        crate::dlss::DLSS => format!("{} on DLSS.", mode().label()),
        _ => larp_core::i18n::text("status.sharpen_title_unsupported").to_owned(),
    }
}

/// The report's line (diagnostics builds), once a pass has evaluated.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if LAST_PASS.load(Relaxed) == 0 {
        return;
    }
    tracing::debug!(
        "  sharpening ({} HDR-safe) per frame: {:.2} passes; strength {:.2}; since the start {} scratch targets made{}",
        mode().label(),
        PASSES.swap(0, Relaxed) as f64 / frames,
        strength(),
        MADE.load(Relaxed),
        GIVEN_UP.get().map_or(String::new(), |why| format!("; given up: {why}")),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_rcas_and_cas_shader_variants_compile_cleanly() {
        use windows::core::s;
        for filter in [Mode::Rcas, Mode::Cas] {
            for hdr in [false, true] {
                let hlsl = source(filter, hdr);
                let bytecode = crate::host::compile(&hlsl, s!("main"), s!("cs_5_1"))
                    .unwrap_or_else(|e| panic!("{} (hdr={hdr}) failed to compile: {e}", filter.label()));
                assert!(
                    bytecode.len() > 64,
                    "{} (hdr={hdr}) bytecode unexpectedly tiny",
                    filter.label()
                );
            }
        }
    }

    #[test]
    fn shader_source_and_constants_match_variants() {
        assert_eq!(CONSTANTS, 4);
        assert_eq!(GROUP_DIM, 8);

        let rcas_sdr = source(Mode::Rcas, false);
        assert!(rcas_sdr.starts_with("#define SHARPEN_HDR 0\n#define SHARPEN_CAS 0\n"));
        let rcas_hdr = source(Mode::Rcas, true);
        assert!(rcas_hdr.starts_with("#define SHARPEN_HDR 1\n#define SHARPEN_CAS 0\n"));
        let cas_sdr = source(Mode::Cas, false);
        assert!(cas_sdr.starts_with("#define SHARPEN_HDR 0\n#define SHARPEN_CAS 1\n"));
        let cas_hdr = source(Mode::Cas, true);
        assert!(cas_hdr.starts_with("#define SHARPEN_HDR 1\n#define SHARPEN_CAS 1\n"));
    }

    #[test]
    fn mode_and_strength_round_trip_and_clamp() {
        assert_eq!(Mode::from_u32(0), Mode::Rcas);
        assert_eq!(Mode::from_u32(1), Mode::Cas);
        assert_eq!(Mode::from_u32(99), Mode::Rcas);
        assert_eq!(Mode::Rcas.label(), "AMD RCAS");
        assert_eq!(Mode::Cas.label(), "AMD CAS");
        assert_eq!(Mode::Rcas.index(false), 0);
        assert_eq!(Mode::Rcas.index(true), 1);
        assert_eq!(Mode::Cas.index(false), 2);
        assert_eq!(Mode::Cas.index(true), 3);

        assert_eq!(parse_mode(None, None), Mode::Rcas);
        assert_eq!(parse_mode(Some("rcas"), None), Mode::Rcas);
        assert_eq!(parse_mode(Some("CAS"), None), Mode::Cas);
        assert_eq!(parse_mode(Some("rcas"), Some("cas")), Mode::Rcas);
        assert_eq!(parse_mode(Some("  "), Some("cas")), Mode::Cas);
        assert_eq!(parse_mode(None, Some("cas")), Mode::Cas);
        assert_eq!(parse_mode(None, Some("hdr")), Mode::Rcas);

        ask(0.35);
        assert!((strength() - 0.35).abs() < 1e-6);
        ask(2.0);
        assert_eq!(strength(), 1.0);
        ask(-1.0);
        assert_eq!(strength(), 0.0);
        ask(f64::NAN);
        assert_eq!(strength(), 0.0);

        ask_mode(1);
        assert_eq!(mode(), Mode::Cas);
        ask_mode(0);
        assert_eq!(mode(), Mode::Rcas);
    }

    #[test]
    fn fsr_plan_parsing_is_strictly_opt_in() {
        // Unset or empty MUST preserve existing default behavior (Native/Off).
        assert_eq!(parse_fsr_plan(None, 0.0), FsrPlan::Off);
        assert_eq!(parse_fsr_plan(None, 0.4), FsrPlan::Native(0.4));
        assert_eq!(parse_fsr_plan(Some(""), 0.0), FsrPlan::Off);
        assert_eq!(parse_fsr_plan(Some(""), 0.4), FsrPlan::Native(0.4));
        assert_eq!(parse_fsr_plan(Some("   "), 0.4), FsrPlan::Native(0.4));

        // Explicit off/native words preserve Native/Off.
        for word in ["0", "off", "OFF", "false", "no", "native", "Native"] {
            assert_eq!(parse_fsr_plan(Some(word), 0.0), FsrPlan::Off, "word={word}");
            assert_eq!(
                parse_fsr_plan(Some(word), 0.25),
                FsrPlan::Native(0.25),
                "word={word}"
            );
        }

        // Explicit opt-in keywords activate HdrRcas (using user_strength if > 0, else 0.5).
        for word in ["on", "ON", "true", "yes", "hdr", "rcas", "cas", "CAS"] {
            assert_eq!(
                parse_fsr_plan(Some(word), 0.0),
                FsrPlan::HdrRcas(0.5),
                "word={word}"
            );
            assert_eq!(
                parse_fsr_plan(Some(word), 0.7),
                FsrPlan::HdrRcas(0.7),
                "word={word}"
            );
        }

        // Positive finite floats activate HdrRcas clamped to [0, 1].
        assert_eq!(parse_fsr_plan(Some("0.55"), 0.0), FsrPlan::HdrRcas(0.55));
        assert_eq!(parse_fsr_plan(Some("1"), 0.0), FsrPlan::HdrRcas(1.0));
        assert_eq!(parse_fsr_plan(Some(" 1.5 "), 0.0), FsrPlan::HdrRcas(1.0));

        // Non-positive, negative, NaN, inf, or unknown strings fall back to Native/Off.
        for bad in ["-0.25", "-1", "NaN", "inf", "-inf", "bogus"] {
            assert_eq!(parse_fsr_plan(Some(bad), 0.0), FsrPlan::Off, "bad={bad}");
            assert_eq!(
                parse_fsr_plan(Some(bad), 0.3),
                FsrPlan::Native(0.3),
                "bad={bad}"
            );
        }

        // Non-finite user_strength is sanitized to 0.0.
        assert_eq!(parse_fsr_plan(None, f32::NAN), FsrPlan::Off);
        assert_eq!(parse_fsr_plan(Some("on"), f32::NAN), FsrPlan::HdrRcas(0.5));
    }
}
