#![allow(dead_code)]
//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! With the builder running the title's rays find something and its traced
//! diffuse light is its own; but while the structures its rays walk are
//! partly wrong, that light flickers and goes black indoors (walls and
//! ceilings under lit lamps). `LARP_AMBIENT_RT=<least>,<most>` (off by
//! default, [`rt_band`]) keeps the diffuse stand-in on with rays too, and
//! keeps what the resolve left between `least` and `most` times the
//! estimate (`LARP_AMBIENT`'s share: without one, or with a constant,
//! the band does nothing); reflections and the air stay the title's then,
//! and `LARP_PROBE_NEUTRAL` does not replace the traced light.
//! From avatarmanz/VIctory-7900XTX 77137b9 and 126acb3 (GPL-3.0-or-later),
//! which ships it at 0.7,1.5.
//!
//! `LARP_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `LARP_PROBE_NEUTRAL=<level>` replaces diffuse screen-probe light with
//! neutral irradiance (positive finite, capped at 2; unset/0: unchanged).
//! This opt-in workaround removes stale flashing colour and valid indirect
//! colour alike. It follows only direct, nonempty diffuse resolves, requires
//! the existing stand-in to be enabled, and does not read depth or UI pixels.
//!
//! `LARP_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `LARP_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//! `LARP_AMBIENT_SKY=<strength>` (unset or `0`: off, capped at `4.0`):
//! opt-in outdoor sky-light floor for the estimate, combining visible sky
//! cells and `CS_RayMiss` sky radiance, weighted by outdoor visibility,
//! upward hemisphere orientation, and depth AO (`open`).
//! `LARP_AMBIENT_SCALE=<1|2|4>` (unset or `1`: full resolution): opt-in
//! coarse-resolution mode for low-end GPUs. Runs `raise` at `1/scale` width
//! and height followed by a depth-bilateral full-resolution upsample, and
//! shrinks the `gather` point grid (`80x45` at 2, `64x36` at 4).
//! `LARP_AMBIENT_AO_SAMPLES=<n>` (unset: `12`, `0`/`off` disables AO):
//! opt-in override for the depth-AO sample count in `raise`.
//! `LARP_AMBIENT_EVERY=<n>` (unset or `1`: every frame, capped at `16`):
//! opt-in cadence for updating the slow-changing indirect estimate (`keep`,
//! `mean`, `place`, `sky_eval`, `sky_miss`, `gather`) once every `n` frames
//! while `raise` still runs every frame against current depth.
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `LARP_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (in a
//! cutscene frame, capture haze2: 10 to 30 against 0.01 to 0.1 for the room
//! the eyes and floors are in, and blue). `LARP_AMBIENT_SPECULAR` puts in,
//! right after that program, the same estimate taken along the reflected
//! direction ([`Role::Miss`]); the screen-space resolve that comes next
//! still writes what it found over it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Filters the light transparent surfaces and particles get, a volume
    /// before the eye (`CS_SpatialFilterAlpha`, the last program that writes
    /// it; `LARP_AMBIENT_ALPHA`).
    Alpha,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if alpha() > 0.0 && has(b"CS_SpatialFilterAlpha") {
        Some(Role::Alpha)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else {
        None
    }
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME) && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit) && w[NAME.len() + 8] == b'_'
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where `CS_SpatialFilterAlpha` writes the light of transparent surfaces and
/// particles (a volume of R11G11B10).
pub(crate) const ALPHA: (u8, u32) = (1, 24);
/// Where the miss program writes the reflected light (R11G11B10, half the
/// picture's size) and where it reads the depth it is given (a 32-bit depth
/// of the picture's size).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(val) = std::env::var("LARP_AMBIENT") {
            return parse(&val);
        }
        if !crate::rt::on() {
            tracing::info!(
                "ambient fallback: enabled automatically at 0.72 (once=0, hold=0.45, floor={}, alpha=0.5, air_room=1, aside=1; set LARP_AMBIENT=0 to disable)",
                floor_level()
            );
            return Set::Estimate(0.72);
        }
        Set::Off
    })
}

/// Whether the stand-in runs after the title's program of `role`: set, and
/// the title's rays find nothing; or, with them, the band asked for, the
/// estimate on and the program one of the diffuse light's ([`runs`]). With
/// no stand-in set the builder is not asked (asking it can make its
/// pipelines).
pub(crate) fn on(role: Role) -> bool {
    let set = set();
    if set == Set::Off && specular().is_none() {
        return false;
    }
    let builder = crate::rt::on();
    runs(role, true, matches!(set, Set::Estimate(_)), builder, builder && band_now().is_some())
}

/// [`on`] from what it depends on: `any` stand-in set, the diffuse one an
/// `estimate`, the `builder` running, the `band` asked for. Frames where the
/// builder rests count as frames without rays, as for `LARP_AMBIENT`.
fn runs(role: Role, any: bool, estimate: bool, builder: bool, band: bool) -> bool {
    if builder {
        band && estimate && matches!(role, Role::Resolve | Role::Radiance)
    } else {
        any
    }
}

/// With ray tracing (`LARP_AMBIENT_RT=<least>,<most>`; unset: off, the
/// title's own light whenever the builder runs): the diffuse light the
/// title's resolve leaves is kept between `least` and `most` times the
/// estimate, its detail inside the band, its swings and black rooms not.
/// The estimate is `LARP_AMBIENT`'s share (`darner play` sets 0.8): with
/// it unset or a constant, the band does nothing, and says so once.
/// (77137b9's third field, a share of its own, is not taken.)
#[derive(Clone, Copy, PartialEq, Debug)]
struct Band {
    least: f32,
    most: f32,
}

/// What `LARP_AMBIENT_RT` is when only `LARP_AB` names it.
#[cfg(feature = "diagnostics")]
const BAND: Band = Band { least: 0.7, most: 1.5 };

fn parse_band(set: &str) -> Option<Band> {
    let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0));
    let least = parts.next().flatten()?;
    // The top is never under the floor; a missing top is four times, as without rays.
    let most = parts.next().flatten().unwrap_or(4.0).max(least).max(1e-3);
    Some(Band { least, most })
}

fn rt_band() -> Option<Band> {
    static SET: OnceLock<Option<Band>> = OnceLock::new();
    *SET.get_or_init(|| {
        let text = std::env::var("LARP_AMBIENT_RT").ok()?;
        let Some(band) = parse_band(&text) else {
            tracing::warn!(set = %text, "LARP_AMBIENT_RT is not <least>,<most>: no band");
            return None;
        };
        if !matches!(set(), Set::Estimate(_)) {
            tracing::warn!("LARP_AMBIENT_RT needs LARP_AMBIENT=<share> (the estimate): no band");
            return None;
        }
        if text.split(',').count() > 2 {
            tracing::warn!(set = %text, "LARP_AMBIENT_RT: only <least>,<most> are taken");
        }
        tracing::info!(least = band.least, most = band.most, "the stand-in keeps the traced indirect light in a band (LARP_AMBIENT_RT)");
        Some(band)
    })
}

/// The band now: with `LARP_AB` naming `LARP_AMBIENT_RT` (diagnostics
/// builds), on and off while the title runs, at its value or 0.7,1.5.
fn band_now() -> Option<Band> {
    rt_band()
}

/// The multiples of the estimate the title's leftover light is kept
/// between ([`bounds_of`]).
/// `LARP_AMBIENT_HOLD=<share>` (0 to 0.9; unset or 0: off): how much of a
/// point's light comes from the room's slow mean instead of what is on screen
/// now (0.2 without it), with the mean falling four times slower than it
/// rises. For rooms that go dark when their lamp leaves the view (#305).
fn hold() -> f32 {
    static HOLD: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *HOLD.get_or_init(|| {
        let share = match std::env::var("LARP_AMBIENT_HOLD") {
            Ok(v) => v.trim().parse::<f32>().ok().unwrap_or(0.0),
            Err(_) if !crate::rt::on() => 0.45,
            Err(_) => 0.0,
        };
        let share = if share.is_finite() { share.clamp(0.0, 0.9) } else { 0.0 };
        if share > 0.0 {
            tracing::info!(share, "the stand-in holds the room's light (LARP_AMBIENT_HOLD)");
        }
        share
    })
}

fn bounds() -> (f32, f32) {
    match band_now() {
        Some(band) => bounds_of(Some(band), crate::rt::on()),
        None => bounds_of(None, false),
    }
}

/// With rays and a band, the band's; else at least the estimate and at most
/// four times it.
fn bounds_of(band: Option<Band>, builder: bool) -> (f32, f32) {
    match band {
        Some(b) if builder => (b.least, b.most),
        _ => (1.0, 4.0),
    }
}

/// `LARP_AMBIENT_SPECULAR=<share>[,<sky>]`: reflections whose rays found
/// nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than the estimate. Unset or 0: the
/// title's sky.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut parts = set.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

/// Whether the reflection stand-in is asked for (`LARP_AMBIENT_SPECULAR`): only then does
/// anything follow a dispatch of the miss program.
pub(crate) fn specular_on() -> bool {
    specular().is_some()
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(val) = std::env::var("LARP_AMBIENT_SPECULAR") {
            return parse_specular(&val);
        }
        if !crate::rt::on() {
            tracing::info!(
                "ambient specular fallback: enabled automatically at 0.75,0.0 (fill=1; set LARP_AMBIENT_SPECULAR=0 to disable)"
            );
            return Some(Specular { share: 0.75, sky: 0.0 });
        }
        None
    })
}

/// `LARP_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too.
///
/// The light the visible surfaces send out (the estimate's source) is that of
/// the frame before, which the stand-in had raised: its own light comes back
/// to it, reflected. With a share `level` of what surfaces send out, and
/// surfaces sending out a share `a` of the light they get (`e` their own),
/// the light settles at `level * e / (1 - level * a)` instead of
/// `level * (a * l + e)`: at 0.8 and walls that send out 0.6, 1.9 times
/// one bounce, more near pale surfaces and lamps (the overexposed rooms).
/// With this switch the raise notes, at the 25 places of each cell that the
/// next keep reads, which share of the light there is the title's own; the
/// keep counts each place's light by that share. Light that is the
/// surface's own (lamps) is counted down as well where the stand-in raised
/// it: shortcut, no albedo to tell the two apart.
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// The most the air scatters, as a multiple of the light around
/// (`LARP_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(set) = std::env::var("LARP_AMBIENT_AIR") {
            return set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0);
        }
        if !crate::rt::on() { 1.0 } else { 0.0 }
    })
}

/// The most light transparent surfaces and particles get from their volume,
/// as a multiple of the light around (`LARP_AMBIENT_ALPHA=<multiple>`;
/// unset: 1, on; 0: what the title has; [`Role::Alpha`]).
fn alpha() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        if let Ok(set) = std::env::var("LARP_AMBIENT_ALPHA") {
            return alpha_from(&set);
        }
        if !crate::rt::on() { 0.5 } else { 1.0 }
    })
}

/// [`alpha`] from its setting: a finite multiple over 0, else 0 (off).
fn alpha_from(set: &str) -> f32 {
    set.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// Opt-in chromatic probe-garbage scrub (`LARP_AMBIENT_CHROMA_SCRUB=1`; off
/// by default): drops acid-green and electric-cyan spikes left by unbuilt or
/// stale screen probes on thin foliage edges while preserving neutral daylight,
/// blue sky, coastal/deep water tones, warm lighting, and natural foliage
/// bounce.
fn chroma_scrub() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| chroma_scrub_for(std::env::var_os("LARP_AMBIENT_CHROMA_SCRUB").as_deref()))
}

fn chroma_scrub_for(env: Option<&std::ffi::OsStr>) -> bool {
    env.is_some_and(|v| v == "1")
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("LARP_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=14, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define RS_COARSE "RootConstants(num32BitConstants=14, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#ifndef PX
#define PX 160
#endif
#ifndef PY
#define PY 90
#endif
#ifndef SCALE
#define SCALE 1
#endif
#ifndef AO_SAMPLES
#define AO_SAMPLES 12
#endif
#ifndef EVERY
#define EVERY 1
#endif
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    uint chroma_scrub;
    float least;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, from SHARES on the share of the title's own
// light at each of the 25 places of a cell the keep reads (x; y: written),
// followed by outdoor sky state slots used when `LARP_AMBIENT_SKY` is enabled.
#define SHARES (2 * CELLS + 1)
#define SKY_STATE_SLOT (SHARES + 25 * CELLS)
#define SKY_MISS_SLOT (SKY_STATE_SLOT + 1)
#define SKY_META_SLOT (SKY_STATE_SLOT + 2)
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
#define POINTS_READY (PX * PY * 3)
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
// `LARP_AMBIENT_HOLD` (#305): the slow mean's share of a point's light (0:
// the old 0.2), and the mean falls four times slower than it rises, so a lamp
// leaving the view no longer darkens the room at once.
#ifndef HOLD
#define HOLD 0.0
#endif
#ifndef SKY
#define SKY 0.0
#endif
#ifndef SKY_ON
#define SKY_ON 0
#endif
static const float MEAN_SHARE = HOLD > 0.0 ? HOLD : 0.2;

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        c /= max(1.0, dot(c, LUMA) / 20.0);
        // Avoid reading the 921 KB `SHARES` table unless `once` is enabled.
        if (once > 0.0) {
            // Not the stand-in's own light, reflected (`once`).
            float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
            if (share.y > 0.0) c *= saturate(share.x);
        }
        sum += c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
groupshared float3 sh_mean[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void mean(uint tid : SV_GroupIndex) {
    float3 acc = 0;
    for (uint i = tid; i < CELLS; i += 64) acc += cells[i].rgb;
    sh_mean[tid] = acc;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) sh_mean[tid] += sh_mean[tid + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0) {
        float4 was = cells[CELLS];
        float3 now = sh_mean[0] / CELLS;
        float rate = HOLD > 0.0 && dot(now, LUMA) < dot(was.rgb, LUMA) ? follow * 0.25 : follow;
        cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, rate) : now, 1.0);
    }
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef SKY_MISS
RWTexture2D<float3> reflected : register(u0);
groupshared float4 sh_miss[64];
// Sample the sky cube-map radiance that `CS_RayMiss` wrote into `reflected`
// before `bound_light`/`reflect_light` overwrites it (used outdoors when
// `LARP_AMBIENT_SKY` is enabled).
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void sky_miss(uint3 tid3 : SV_GroupThreadID, uint tid : SV_GroupIndex) {
    uint w, h;
    reflected.GetDimensions(w, h);
    float3 c = 0.0;
    float valid = 0.0;
    if (w > 0 && h > 0) {
        uint2 p = min(uint2((float2(tid3.xy) + 0.5) * float2(w, h) / 8.0), uint2(w - 1, h - 1));
        float3 s = reflected[p];
        bool ok = !(any(isnan(s)) || any(isinf(s)));
        s = ok ? max(s, 0.0) : 0.0;
        float l = dot(s, LUMA);
        if (ok && l > 1e-5) {
            // Soft-cap direct sun-disc spikes and indoor-exposed cube-map values
            // so diffuse sky-dome colour dominates.
            c = s / max(1.0, l / 6.0);
            valid = 1.0;
        }
    }
    sh_miss[tid] = float4(c, valid);
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) sh_miss[tid] += sh_miss[tid + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0 && sh_miss[0].a >= 4.0) {
        float3 now = sh_miss[0].rgb / sh_miss[0].a;
        float4 was = cells[SKY_MISS_SLOT];
#if EVERY > 1
        float miss_rate = 1.0 - pow(1.0 - 0.25, float(EVERY));
#else
        float miss_rate = 0.25;
#endif
        cells[SKY_MISS_SLOT] = float4(was.a > 0.0 ? lerp(was.rgb, now, miss_rate) : now, 1.0);
    }
}
#endif

#ifdef SKY_EVAL
groupshared float4 sh_sky_a[64];
groupshared float4 sh_sky_b[64];
// Smooth Reinhard-like compression keeps daytime sky irradiance in a safe
// ~0.5-1.1 range (below the ~2.0 blowout point) while staying linear for
// dark night skies.
float3 compress_sky(float3 raw) {
    float rl = dot(raw, LUMA);
    float comp_l = rl / (1.0 + rl * 0.65);
    float3 comp = raw * (comp_l / max(rl, 1e-6));
    if (comp_l > 1e-4) {
        float3 chroma = clamp(comp / comp_l, 0.55, 1.45);
        comp = lerp(float3(1.0, 1.0, 1.0), chroma, 0.65) * comp_l;
    }
    return comp;
}
// Estimate outdoorness, sky-dome irradiance (combining visible sky cells in
// `CS_CacheScreenSpaceRadiance` and the `CS_RayMiss` sky-cube fallback), and
// bright-surface RMS luminance across the 64x36 cell grid.
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void sky_eval(uint tid : SV_GroupIndex) {
    float3 sky_sum = 0.0;
    float sky_lit_n = 0.0;
    float sky_n = 0.0;
    float upper_far = 0.0;
    float surf_l2 = 0.0;
    float surf_n = 0.0;
    for (uint i = tid; i < CELLS; i += 64) {
        float3 rad = cells[i].rgb;
        bool ok = !(any(isnan(rad)) || any(isinf(rad)));
        rad = ok ? max(rad, 0.0) : 0.0;
        float l = dot(rad, LUMA);
        float z = cells[CELLS + 1 + i].z;
        if ((i / CX) < (CY / 2) && z >= 25.0) {
            upper_far += 1.0;
        }
        if (z >= 999.0) {
            sky_n += 1.0;
            if (l > 1e-5) {
                // Soft-cap direct sun glare so the sky dome colour dominates.
                sky_sum += rad / max(1.0, l / 4.0);
                sky_lit_n += 1.0;
            }
        } else {
            float cl = min(l, 2.0);
            surf_l2 += cl * cl;
            surf_n += 1.0;
        }
    }
    sh_sky_a[tid] = float4(sky_sum, sky_lit_n);
    sh_sky_b[tid] = float4(sky_n, upper_far, surf_l2, surf_n);
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_sky_a[tid] += sh_sky_a[tid + stride];
            sh_sky_b[tid] += sh_sky_b[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0 && cells[CELLS].a != 0.0) {
        float3 tot_sky_sum = sh_sky_a[0].rgb;
        float tot_sky_lit = sh_sky_a[0].a;
        float tot_sky_n = sh_sky_b[0].x;
        float tot_upper_far = sh_sky_b[0].y;
        float tot_surf_l2 = sh_sky_b[0].z;
        float tot_surf_n = sh_sky_b[0].w;

        float sky_frac = tot_sky_n / float(CELLS);
        float upper_far_frac = tot_upper_far / float(CELLS / 2);
        float bright_rms_now = sqrt(tot_surf_l2 / max(tot_surf_n, 1.0));

        // Require actual sky pixels (`z >= 999m`) to raise `outdoor` so large
        // closed interiors (warehouses/halls with far walls under a roof) stay
        // at 0. Once outdoors, hold slowly while the upper half still sees
        // open outdoor distances (`>= 25m`), and decay gradually when looking
        // down at shadowed ground or walking indoors.
        float sky_now = smoothstep(0.012, 0.08, sky_frac);
        float4 was_sky = cells[SKY_STATE_SLOT];
        float4 was_meta = cells[SKY_META_SLOT];
        float decay_rate = upper_far_frac > 0.10 ? 0.004 : 0.015;
        float out_rate = sky_now > was_sky.a ? 0.20 : decay_rate;
        float rms_rate = 0.06;
#if EVERY > 1
        // Match the single-frame temporal time constant when updating every N frames.
        out_rate = 1.0 - pow(1.0 - out_rate, float(EVERY));
        rms_rate = 1.0 - pow(1.0 - rms_rate, float(EVERY));
#endif
        float outdoor = (was_meta.w > 0.0) ? lerp(was_sky.a, sky_now, out_rate) : sky_now;
        float bright_rms = (was_meta.w > 0.0) ? lerp(was_meta.x, bright_rms_now, rms_rate) : bright_rms_now;

        // Visible sky cells only count when at least half of sky-depth cells
        // carry non-zero radiance (guards against silhouette bleed if the
        // radiance buffer leaves sky pixels black).
        bool has_vis = (sky_frac > 0.012) && (tot_sky_lit >= max(8.0, tot_sky_n * 0.5));
        float3 vis_sky = has_vis ? compress_sky(tot_sky_sum / max(tot_sky_lit, 1.0)) : 0.0;

        // `CS_RayMiss` carries the sky cube map even indoors (at boosted indoor
        // auto-exposure), so only ingest it while actual sky pixels confirm an
        // outdoor view. Compress each source before blending so a scale
        // difference between `CS_RayMiss` and screen radiance cannot skew it.
        float4 miss_cell = cells[SKY_MISS_SLOT];
        bool has_miss = (sky_frac > 0.012) && (miss_cell.a > 0.0);
        float3 miss_sky = has_miss ? compress_sky(max(miss_cell.rgb, 0.0)) : 0.0;

        float3 comp_sky = 0.0;
        bool have_sky = false;
        if (has_vis && has_miss) {
            comp_sky = lerp(vis_sky, miss_sky, 0.5);
            have_sky = true;
        } else if (has_vis) {
            comp_sky = vis_sky;
            have_sky = true;
        } else if (has_miss) {
            comp_sky = miss_sky;
            have_sky = true;
        }

        float3 sky_rgb = was_sky.rgb;
        float sky_valid = was_meta.z;
        if (have_sky) {
            // Snap immediately when first stepping outdoors so stale daytime
            // sky colour cannot flash when leaving an interior at night.
            float sky_rate = (sky_valid < 0.5 || was_sky.a < 0.05) ? 1.0 : 0.08;
#if EVERY > 1
            if (sky_rate < 1.0) sky_rate = 1.0 - pow(1.0 - sky_rate, float(EVERY));
#endif
            sky_rgb = lerp(sky_rgb, comp_sky, sky_rate);
            sky_valid = 1.0;
        }

        cells[SKY_STATE_SLOT] = float4(sky_rgb, outdoor);
        cells[SKY_META_SLOT] = float4(bright_rms, sky_frac, sky_valid, 1.0);
    }
}
#endif

#ifdef GATHER
groupshared float4 sh_cpos[128];
groupshared float3 sh_clight[128];
[RootSignature(RS)]
[numthreads(16, 8, 1)]
void gather(uint3 at : SV_DispatchThreadID, uint tid : SV_GroupIndex) {
    // The CPU can record a keep ahead of a gather that executes first.
    bool valid = (cells[CELLS].a != 0.0) && (at.x < PX && at.y < PY);
    float2 size = float2(width, height);
    float3 p = valid ? seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size) : float3(0, 0, 1);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint tile = 0; tile < CELLS; tile += 128) {
        uint idx = tile + tid;
        sh_cpos[tid] = cells[CELLS + 1 + idx];
        sh_clight[tid] = cells[idx].rgb;
        GroupMemoryBarrierWithGroupSync();
        if (valid) {
            for (uint k = 0; k < 128; k++) {
                float4 c = sh_cpos[k];
                float3 L = sh_clight[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w * rcp(dd + r2);
                float3 dir = d * rsqrt(dd + 0.25 * r2);
                float3 wdir = w * dir;
                whole += w;
                toward += wdir;
                light += w * L;
                red += L.r * wdir;
                green += L.g * wdir;
                blue += L.b * wdir;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!valid) return;
    whole = max(whole, 1e-6);
    float inv_whole = rcp(whole);
    light *= inv_whole;
    toward *= inv_whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red * inv_whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green * inv_whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue * inv_whole - light.b * toward, light.b);
    // The UAV barrier after this dispatch makes the points and flag visible together.
    if (at0 == 0) points[POINTS_READY] = float4(1, 0, 0, 0);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is). With AIR_ROOM
// (`LARP_AMBIENT_AIR_ROOM=1`, [`air_room_asked`]) the near air is held to the
// lesser of the room's light and the surface's in that direction, so a room
// mean raised by a menu, a lamp or the outdoors before cannot fill a dark
// interior with a milky veil (old GitHub #1395).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float4 room = cells[CELLS];
    if (room.a == 0.0) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = room.rgb;
    if (points[POINTS_READY].x > 0.0) {
        seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    }
    float far = float(at.z) / float(d);
#ifdef AIR_ROOM
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float room_luma = min(max(dot(room.rgb, LUMA), 0.0), seen_luma);
    float cap = air * lerp(room_luma, seen_luma, far);
#else
    float cap = air * lerp(dot(room.rgb, LUMA), dot(seen_there, LUMA), far);
#endif
    float3 c = scattered[at];
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
// Each texel of the reflections' image (half the picture's size): the light
// the points around send along the reflected direction, as `raise` takes it
// along the normal; `level` is the share, `constant` the share of the
// title's sky kept, made no brighter than that.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    if (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0) return;
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    // Radiance from the first moments: three times the direction's share
    // for an even spread of directions, a little less for a smooth image.
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, MEAN_SHARE) * level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef BOUND
RWTexture2D<float3> reflected : register(u0);
// The same image where the scene's depth was not among the program's tables
// (no point, no normal, so no reflected direction): each texel takes the
// light the points around the surface seen there hold, whatever its
// direction, and the room's slow mean before any point was gathered.
// `level` and `constant` as above.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void bound_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 room = cells[CELLS];
    if (room.a == 0.0) return;
    float3 found = room.rgb;
    if (points[POINTS_READY].x > 0.0) {
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        found = lerp(seen_there, found, 0.2);
    }
    found *= level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#if defined(RAISE) || defined(RAISE_COARSE) || defined(RAISE_UPSAMPLE)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
#endif

#if defined(RAISE) || defined(RAISE_COARSE)
float3 eval_ambient(int2 p, float2 size, float noise, out float3 c_out, out bool ready) {
    float3 c = seen(p, size);
    c_out = c;
    ready = true;
    float3 n = float3(0.0, 0.0, -1.0);
#if AO_SAMPLES > 0
    bool need_normal = true;
#else
    bool need_normal = (constant <= 0.0);
#endif
    if (need_normal) {
        float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
        float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
        float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
        float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
        n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
        if (dot(n, c) > 0.0) n = -n;
    }
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
#if AO_SAMPLES > 0
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = AO_SAMPLES;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = max(saturate(1.0 - strength * 2.0 * sum / N), 0.55);
    }
#endif
    if (constant > 0.0) {
        return float3(1.0, 0.98, 0.94) * constant * open;
    }
    // Preserve the title's light until a keep and gather have executed.
    if (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0) {
        ready = false;
        return 0.0;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    float3 found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, MEAN_SHARE) * level * open;
    // Indoor dark-scene safety floor: when no direct light/sun is visible on screen
    // (e.g., interior cutscene close-ups), screen-space radiance decays toward 0.
    // Keep a gentle room-tinted GI floor (modulated by depth AO `open`) so faces
    // and rooms never collapse to pitch black, while bright outdoors (found >> 1.0)
    // stays completely untouched.
    float3 floor_tint = float3(1.0, 0.96, 0.92);
    float room_luma = dot(cells[CELLS].rgb, LUMA);
    if (room_luma > 1e-4) {
        float3 room_chroma = clamp(cells[CELLS].rgb / room_luma, 0.65, 1.45);
        floor_tint = lerp(floor_tint, room_chroma, 0.35);
    }
    // Minimal non-RT dark-cutscene safety floor: scales proportionally with
    // `room_luma` (capped at `FLOOR`, default 0.15) with a tiny 0.02 minimum so
    // pitch-black non-RT interior cutscenes never collapse to 0.0, while daytime,
    // indoor, and night lighting stay faithful to the original game's auto-exposure.
    float adaptive_floor = (FLOOR > 0.0)
        ? min(FLOOR, max(min(FLOOR, 0.02), room_luma * 0.25))
        : 0.0;
    float3 floor_light = floor_tint * (adaptive_floor * open);
#if SKY_ON
    // Outdoor sky hemisphere floor (`LARP_AMBIENT_SKY=<strength>`):
    // Without RT, shadowed outdoor ground and foliage lose sky-dome light
    // because nearby shadowed cells dominate `gather` and `adaptive_floor` is
    // capped for dark interiors. Lift the floor by the smoothed outdoor sky
    // estimate weighted by depth AO (`open`) and hemisphere orientation
    // (`0.5 + 0.5 * n.y`), leaving interiors (`outdoor == 0`) and night
    // (`sky_col ~ 0`) untouched.
    float4 sky_state = cells[SKY_STATE_SLOT];
    float outdoor = saturate(sky_state.a);
    if (outdoor > 1e-3) {
        float3 sky_col = max(sky_state.rgb, 0.0);
        // Exact Lambertian uniform-hemisphere factor (1.0 upward, 0.5 vertical),
        // with a 0.22 minimum so thin foliage blades with noisy depth normals do
        // not speckle black while overhangs still stay shaded.
        float hemi = lerp(0.22, 1.0, saturate(0.5 + 0.5 * n.y));
        // Scene-luminance relative fallback when neither visible sky nor
        // `CS_RayMiss` has produced a sky measurement yet (`sky_valid == 0`).
        float4 sky_meta = cells[SKY_META_SLOT];
        float3 sky_base = sky_col;
        if (sky_meta.z < 0.5) {
            float rel_luma = min(max(room_luma, sky_meta.x * 0.65) * 0.65, 0.85);
            sky_base = floor_tint * rel_luma;
        }
        float3 sky_floor = sky_base * (SKY * outdoor * hemi * open);
        floor_light = max(floor_light, sky_floor);
    }
#endif
    return (isnan(found) || isinf(found)) ? floor_light : max(found, floor_light);
}
#endif

#if defined(RAISE) || defined(RAISE_UPSAMPLE)
void apply_ambient(int2 p, float2 size, float3 found) {
    if (constant > 0.0) {
        light[p] = pack(found);
        return;
    }
    float3 was = unpack(light[p]);
    was = (isnan(was) || isinf(was)) ? 0.0 : max(was, 0.0);
    // Magenta/violet garbage the probes' memory held (green far under red and
    // blue): dropped, as VIctory-Belobug-AMD does (ambient.rs, "Filter magenta
    // garbage probes"). Seen on an RTX 5080 as a purple-blue glow on a lit
    // sheet of paper in the prison cell; not an AMD-only fault.
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    // And the bluer kind of it (blue over 2.5x green and over red): left as
    // a faint violet by the line above. The sky's light keeps green above
    // 0.4x blue, sunsets keep blue low, so neither is touched.
    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    if (chroma_scrub != 0) {
        // Opt-in chromatic probe-garbage scrub (`LARP_AMBIENT_CHROMA_SCRUB=1`):
        // acid-green (> 2.5x max(r, b)) and electric-cyan (r < 0.35 * min(g, b))
        // spikes left by unbuilt/stale screen probes on thin foliage edges.
        // Daylight, blue sky, coastal/deep water tones, warm sunset/lamp light,
        // and natural foliage bounce stay within these channel ratios.
        if (was.g > 2.5 * max(was.r, was.b) && was.g > 0.02) was = 0.0;
        if (was.r < 0.35 * min(was.g, was.b) && max(was.g, was.b) > 0.02) was = 0.0;
    }
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    float top = max(dot(found, LUMA) * most, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    // Never under `least` times the estimate (1 without rays; the band's with them).
    float3 now = max(was, found * least);
    light[p] = pack(now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own.
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif

#ifdef RAISE
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    float2 size = float2(width, height);
    int2 p = int2(at.xy);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    float3 c;
    bool ready;
    float3 found = eval_ambient(p, size, noise, c, ready);
    if (!ready) return;
    apply_ambient(p, size, found);
}
#endif

#ifdef RAISE_COARSE
RWStructuredBuffer<float4> coarse : register(u3);
// Coarse-resolution evaluation (`LARP_AMBIENT_SCALE=2|4`): runs normals, depth AO,
// 4-point bilateral GI lookup, and outdoor sky floor at `1/SCALE` resolution and
// stores `(found.rgb, linear_depth)` for `raise_upsample`.
[RootSignature(RS_COARSE)]
[numthreads(8, 8, 1)]
void raise_coarse(uint3 at : SV_DispatchThreadID) {
    uint sw = (width + SCALE - 1) / SCALE;
    uint sh = (height + SCALE - 1) / SCALE;
    if (at.x >= sw || at.y >= sh) return;
    float2 size = float2(width, height);
    int2 p = min(int2(at.xy * SCALE + (SCALE / 2)), int2(width - 1, height - 1));
    // Hash coarse coordinates directly so interleaved gradient noise stays uniform
    // without strided aliasing across adjacent coarse texels.
    float noise = frac(52.9829189 * frac(dot(float2(at.xy), float2(0.06711056, 0.00583715))));
    float3 c;
    bool ready;
    float3 found = eval_ambient(p, size, noise, c, ready);
    coarse[at.y * sw + at.x] = float4(ready ? found : 0.0, c.z);
}
#endif

#ifdef RAISE_UPSAMPLE
RWStructuredBuffer<float4> coarse : register(u3);
// Full-resolution depth-bilateral upsample (`LARP_AMBIENT_SCALE=2|4`): reads only
// 1 full-res depth texel + 4 L1-cached coarse samples, preserving sharp depth
// silhouettes without halos before blending into `light`.
[RootSignature(RS_COARSE)]
[numthreads(8, 8, 1)]
void raise_upsample(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    if (constant <= 0.0 && (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0)) return;
    uint sw = (width + SCALE - 1) / SCALE;
    uint sh = (height + SCALE - 1) / SCALE;
    float2 size = float2(width, height);
    int2 p = int2(at.xy);
    float d = depth.Load(int3(p, 0));
    float cz = min(near / max(d, 1e-7), 1000.0);
    // Align exact sample centres with `raise_coarse` (`q * SCALE + SCALE / 2`).
    float2 g = (float2(p) - float(SCALE / 2)) / float(SCALE);
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float3 acc = 0.0;
    float wsum = 0.0;
    [unroll]
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(sw) - 1, int(sh) - 1));
        float4 s = coarse[q.y * sw + q.x];
        float2 b = float2((k & 1) ? f.x : 1.0 - f.x, (k >> 1) ? f.y : 1.0 - f.y);
        // Symmetric relative depth difference rejects halos in both directions.
        float dz = abs(s.w - cz) / max(min(s.w, cz), 0.01);
        float w = (b.x * b.y + 1e-3) / (0.02 + dz);
        acc += w * s.rgb;
        wsum += w;
    }
    float3 found = acc / max(wsum, 1e-6);
    apply_ambient(p, size, found);
}
#endif
"#;

/// The passes' root constants (the `Set` cbuffer of [`SOURCE`]), and the
/// places in them of the band's top and floor (`most`, `least`).
const WORDS: usize = 14;
const MOST: usize = 9;
const LEAST: usize = 13;

/// Bytes of the cells' buffer.
const CELLS: u64 = 64 * 36;
// Includes 4 trailing float4 slots for outdoor sky-light state (`SKY_*_SLOT`).
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS + 4) * 16;

/// Bytes of the points buffer for a `(px, py)` gather grid, including the
/// trailing readiness element at `POINTS_READY`.
fn point_bytes_for(px: u32, py: u32) -> u64 {
    (u64::from(px) * u64::from(py) * 3 + 1) * 16
}

/// `LARP_AMBIENT_AIR_ROOM=1` (off by default; read once, when the passes are made): the air
/// pass (`clear_air`, after the title's local-light inscattering volume) holds the air near the
/// camera to the lesser of the room's light and the light of the surface seen in that direction,
/// instead of the room's light alone. Without it, in a dark interior whose room mean is raised by a
/// menu's white text, a lamp or the outdoors of the last seconds, the near air may glow up to that
/// mean: a milky green veil over garages, bedrooms at night and the wardrobe and mod-shop menus with
/// ray tracing off (old GitHub issue #1395). Towards a bright window the cap still rises with the
/// distance to the window's light, so daylight haze and sunbeams outdoors stay. Port of
/// dheerajc8073's fork commit 23e8243c3, where it was unconditional.
/// Minimum indirect GI floor for non-RT dark cutscenes (`LARP_AMBIENT_FLOOR`;
/// defaults to 0.15 when ray tracing is off, scaled by scene luminance so
/// daytime/night lighting and auto-exposure stay faithful to stock).
fn floor_level() -> f32 {
    static FLOOR: OnceLock<f32> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_AMBIENT_FLOOR") {
            return v.trim().parse::<f32>().ok().filter(|x| x.is_finite() && *x >= 0.0).unwrap_or(0.0);
        }
        if !crate::rt::on() { 0.15 } else { 0.0 }
    })
}

/// Outdoor sky-light floor strength (`LARP_AMBIENT_SKY=<strength>`; off by
/// default, capped at 4.0). Opt-in knob for A/B testing non-RT daytime outdoor
/// shadows; planned to either promote a validated default for `!crate::rt::on()`
/// or be removed after hardware verification.
fn parse_sky(value: &str) -> f32 {
    value
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.min(4.0))
}

fn sky_level() -> f32 {
    static SKY: OnceLock<f32> = OnceLock::new();
    *SKY.get_or_init(|| {
        let level = std::env::var("LARP_AMBIENT_SKY").ok().map_or(0.0, |v| parse_sky(&v));
        if level > 0.0 {
            tracing::info!(level, "outdoor sky-light floor enabled for indirect stand-in (LARP_AMBIENT_SKY)");
        }
        level
    })
}

fn air_room_asked() -> bool {
    match std::env::var_os("LARP_AMBIENT_AIR_ROOM") {
        Some(v) => v == "1",
        None => !crate::rt::on(),
    }
}

/// Resolution divisor for `raise` and the `gather` point grid
/// (`LARP_AMBIENT_SCALE=<1|2|4>`; default `1`: unchanged full resolution).
/// Opt-in performance knob for low-end GPUs (A/B testing; planned to either
/// inform an auto-tier preset or be removed after hardware verification).
fn parse_scale(value: &str) -> u32 {
    match value.trim() {
        "2" => 2,
        "4" => 4,
        _ => 1,
    }
}

fn scale() -> u32 {
    static SCALE: OnceLock<u32> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let s = match std::env::var("LARP_AMBIENT_SCALE") {
            Ok(v) => {
                let parsed = parse_scale(&v);
                let t = v.trim();
                if !t.is_empty() && !matches!(t, "1" | "2" | "4") {
                    tracing::warn!(set = %v, "LARP_AMBIENT_SCALE must be 1, 2, or 4: using 1");
                }
                parsed
            }
            Err(_) => 1,
        };
        if s > 1 {
            let (px, py) = point_grid(s);
            tracing::info!(
                scale = s,
                points_x = px,
                points_y = py,
                "ambient stand-in running at reduced resolution with bilateral upsample (LARP_AMBIENT_SCALE)"
            );
        }
        s
    })
}

/// `gather` point grid dimensions for a given `LARP_AMBIENT_SCALE`: shrinking
/// `PX x PY` alongside `raise` cuts the O(points * cells) `gather` work and
/// keeps `points` inside small L2 caches (e.g. 1 MB on Pascal GP107).
fn point_grid(scale: u32) -> (u32, u32) {
    match scale {
        2 => (80, 45),
        4 => (64, 36),
        _ => (160, 90),
    }
}

/// Depth-AO sample count in `raise` (`LARP_AMBIENT_AO_SAMPLES=<n>`; default `12`,
/// `0`/`off` disables the AO loop, capped at `16`).
fn parse_ao_samples(value: &str) -> u32 {
    let t = value.trim();
    if t.eq_ignore_ascii_case("off") {
        return 0;
    }
    match t.parse::<u32>() {
        Ok(n) => n.min(16),
        Err(_) => 12,
    }
}

fn ao_samples() -> u32 {
    static SAMPLES: OnceLock<u32> = OnceLock::new();
    *SAMPLES.get_or_init(|| {
        let n = match std::env::var("LARP_AMBIENT_AO_SAMPLES") {
            Ok(v) => {
                let t = v.trim();
                let parsed = parse_ao_samples(t);
                if !t.is_empty() && !t.eq_ignore_ascii_case("off") && t.parse::<u32>().is_err() {
                    tracing::warn!(set = %v, "LARP_AMBIENT_AO_SAMPLES is not a non-negative integer: using 12");
                }
                parsed
            }
            Err(_) => 12,
        };
        if n != 12 {
            tracing::info!(samples = n, "ambient depth AO sample count overridden (LARP_AMBIENT_AO_SAMPLES)");
        }
        n
    })
}

/// Frame cadence for updating the slow-changing indirect estimate
/// (`LARP_AMBIENT_EVERY=<n>`; default `1`: every frame, capped at `16`).
fn parse_every(value: &str) -> u32 {
    value
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|&n| n >= 1)
        .map_or(1, |n| n.min(16))
}

fn every() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let n = match std::env::var("LARP_AMBIENT_EVERY") {
            Ok(v) => {
                let t = v.trim();
                let parsed = parse_every(t);
                if !t.is_empty() && t.parse::<u32>().ok().is_none_or(|x| x == 0) {
                    tracing::warn!(set = %v, "LARP_AMBIENT_EVERY must be a positive integer: using 1");
                }
                parsed
            }
            Err(_) => 1,
        };
        if n > 1 {
            tracing::info!(every = n, "ambient estimate cadence throttled (LARP_AMBIENT_EVERY)");
        }
        n
    })
}

/// Temporal smoothing rate for `mean` adjusted for `LARP_AMBIENT_EVERY` so the
/// slow room mean adapts at the same wall-clock speed as `0.04` per frame.
fn follow_rate(every: u32) -> f32 {
    if every <= 1 {
        0.04
    } else {
        1.0 - (1.0 - 0.04f32).powi(every as i32)
    }
}

/// Per-role frame cadence tracker for `LARP_AMBIENT_EVERY > 1`.
struct Cadence {
    radiance_ran: AtomicBool,
    resolved_after_radiance: AtomicBool,
    last_radiance: AtomicU64,
    last_resolve: AtomicU64,
    last_miss_sky: AtomicU64,
    last_miss_gather: AtomicU64,
}

impl Cadence {
    const fn new() -> Self {
        Self {
            radiance_ran: AtomicBool::new(false),
            resolved_after_radiance: AtomicBool::new(false),
            last_radiance: AtomicU64::new(u64::MAX),
            last_resolve: AtomicU64::new(u64::MAX),
            last_miss_sky: AtomicU64::new(u64::MAX),
            last_miss_gather: AtomicU64::new(u64::MAX),
        }
    }

    fn due(frame: u64, last: &AtomicU64, every: u32) -> bool {
        if every <= 1 {
            return true;
        }
        let prev = last.load(AtomicOrdering::Relaxed);
        if prev == u64::MAX {
            return last
                .compare_exchange(prev, frame, AtomicOrdering::Relaxed, AtomicOrdering::Relaxed)
                .is_ok();
        }
        if frame <= prev {
            return false;
        }
        let step = u64::from(every);
        if (frame % step != 0) && (frame - prev < step) {
            return false;
        }
        last.compare_exchange(prev, frame, AtomicOrdering::Relaxed, AtomicOrdering::Relaxed)
            .is_ok()
    }

    fn run_radiance(&self, frame: u64, every: u32) -> bool {
        if every <= 1 {
            return true;
        }
        if Self::due(frame, &self.last_radiance, every) {
            self.radiance_ran.store(true, AtomicOrdering::Release);
            true
        } else {
            false
        }
    }

    fn run_resolve(&self, frame: u64, every: u32) -> bool {
        if every <= 1 {
            return true;
        }
        // Never throttle before the first `keep`+`mean` has populated `cells[CELLS]`,
        // and guarantee the first `Resolve` after that populates `points` immediately.
        if !self.radiance_ran.load(AtomicOrdering::Acquire) {
            return true;
        }
        if !self.resolved_after_radiance.swap(true, AtomicOrdering::AcqRel) {
            self.last_resolve.store(frame, AtomicOrdering::Relaxed);
            return true;
        }
        Self::due(frame, &self.last_resolve, every)
    }

    fn run_miss_sky(&self, frame: u64, every: u32) -> bool {
        Self::due(frame, &self.last_miss_sky, every)
    }

    fn run_miss_gather(&self, frame: u64, every: u32) -> bool {
        Self::due(frame, &self.last_miss_gather, every)
    }
}

static CADENCE: Cadence = Cadence::new();

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    /// Separate root signature (with `UAV(u3)`) and pipelines for
    /// `LARP_AMBIENT_SCALE > 1` (`None` at default `scale == 1`).
    coarse_root: Option<ID3D12RootSignature>,
    raise_coarse: Option<ID3D12PipelineState>,
    raise_upsample: Option<ID3D12PipelineState>,
    air: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    /// `None`: it did not compile (the others stand all the same).
    bound: Option<ID3D12PipelineState>,
    /// `None` when `LARP_AMBIENT_SKY` is off (or failed to compile).
    sky_eval: Option<ID3D12PipelineState>,
    sky_miss: Option<ID3D12PipelineState>,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    /// Lazily allocated scratch buffer for `raise_coarse` -> `raise_upsample`:
    /// `(capacity_in_float4_elements, resource)`.
    coarse_buf: Mutex<Option<(u64, ID3D12Resource)>>,
    scale: u32,
    px: u32,
    py: u32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

impl Pass {
    /// Returns a UAV buffer holding at least `ceil(width / scale) * ceil(height / scale)`
    /// `float4` entries, growing lazily if the render resolution increases (e.g. DRS).
    fn coarse_buffer(&self, width: u32, height: u32) -> Option<ID3D12Resource> {
        if self.scale <= 1 || width == 0 || height == 0 {
            return None;
        }
        let sw = width.div_ceil(self.scale);
        let sh = height.div_ceil(self.scale);
        let needed = u64::from(sw).checked_mul(u64::from(sh))?;
        let mut guard = self.coarse_buf.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cap, buf)) = guard.as_ref()
            && *cap >= needed
        {
            return Some(buf.clone());
        }
        let bytes = needed.checked_mul(16)?;
        let buf = host()?.uav_buffer_now(bytes)?;
        *guard = Some((needed, buf.clone()));
        Some(buf)
    }
}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let scale = scale();
    let (px, py) = point_grid(scale);
    let ao_samples = ao_samples();
    let every = every();
    let sky = sky_level();
    let sky_on = u32::from(sky > 0.0);
    let defines = format!(
        "#define PX {px}\n#define PY {py}\n#define SCALE {scale}\n#define AO_SAMPLES {ao_samples}\n#define EVERY {every}\n#define HOLD {:?}\n#define FLOOR {:?}\n#define SKY {:?}\n#define SKY_ON {sky_on}\n",
        hold(),
        floor_level(),
        sky
    );
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(
            &format!("#define {part}\n{defines}{SOURCE}"),
            entry,
            s!("cs_5_1"),
        )?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline(if air_room_asked() { "AIR\n#define AIR_ROOM" } else { "AIR" }, s!("clear_air"))?;
    let reflect = pipeline("REFLECT", s!("reflect_light"))?;
    let bound = pipeline("BOUND", s!("bound_light"))
        .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for reflections without the scene's depth"))
        .ok();
    let sky_eval = (sky > 0.0)
        .then(|| {
            pipeline("SKY_EVAL", s!("sky_eval"))
                .inspect_err(|e| tracing::warn!(error = %e, "no outdoor sky evaluator pass"))
                .ok()
        })
        .flatten();
    let sky_miss = (sky > 0.0)
        .then(|| {
            pipeline("SKY_MISS", s!("sky_miss"))
                .inspect_err(|e| tracing::warn!(error = %e, "no outdoor sky miss sampler pass"))
                .ok()
        })
        .flatten();
    let (coarse_root, raise_coarse, raise_upsample) = if scale > 1 {
        let mut croot: Option<ID3D12RootSignature> = None;
        let mut make_coarse = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
            let code = crate::host::compile(
                &format!("#define {part}\n{defines}{SOURCE}"),
                entry,
                s!("cs_5_1"),
            )?;
            // SAFETY: the root signature is embedded in the compiled shader; plain D3D12 creations.
            unsafe {
                if croot.is_none() {
                    croot = Some(device.CreateRootSignature(0, &code)?);
                }
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&croot),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                };
                device.CreateComputePipelineState(&desc)
            }
        };
        let rc = make_coarse("RAISE_COARSE", s!("raise_coarse"))
            .inspect_err(|e| tracing::warn!(error = %e, "no coarse ambient raise pass; falling back to full-res"))
            .ok();
        let ru = make_coarse("RAISE_UPSAMPLE", s!("raise_upsample"))
            .inspect_err(|e| tracing::warn!(error = %e, "no bilateral ambient upsample pass; falling back to full-res"))
            .ok();
        (croot, rc, ru)
    } else {
        (None, None, None)
    };
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        coarse_root,
        raise_coarse,
        raise_upsample,
        air,
        reflect,
        bound,
        sky_eval,
        sky_miss,
        cells: made(CELL_BYTES)?,
        points: made(point_bytes_for(px, py))?,
        coarse_buf: Mutex::new(None),
        scale,
        px,
        py,
    })
}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn build() -> Option<Pass> {
    let host = host()?;
    // Readiness starts at zero in fresh committed buffers.
    make(&host.device, |bytes| host.uav_buffer_now(bytes))
        .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
        .ok()
}

/// Whether the passes are made by a thread of ours and left out until they
/// are (`LARP_AMBIENT_ASIDE=1`). Made by the list thread that first wants
/// them, the seven creations took the driver as long as the title's own
/// pipelines in a run with an empty cache, tens of seconds; the list threads
/// behind it waited too, the submission they were translating stood at the
/// head of the line, and the present behind it with the title's thread in it
/// past the title's 30 s watchdog.
fn aside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_AMBIENT_ASIDE") {
        Ok(v) => v.trim() != "0",
        Err(_) => true,
    })
}

fn pass() -> Option<&'static Pass> {
    if !aside() {
        return PASS.get_or_init(build).as_ref();
    }
    static ASKED: std::sync::Once = std::sync::Once::new();
    ASKED.call_once(|| {
        let made = std::thread::Builder::new()
            .name("darner-ambient".into())
            .spawn(|| {
                let began = std::time::Instant::now();
                PASS.get_or_init(build);
                tracing::info!(
                    ms = began.elapsed().as_millis() as u64,
                    "the passes of the stand-in for the indirect light are made"
                );
            });
        if let Err(e) = made {
            tracing::warn!(error = %e, "no thread to make the stand-in for the indirect light");
            let _ = PASS.set(None);
        }
    });
    PASS.get()?.as_ref()
}

/// For the light of a mirror's view ([`crate::mirror`]): what the resolve's
/// stand-in gives a room, to be given to the mirror's view too. The cells
/// (their last one the slow mean of the light the picture sends out) and the
/// points (each colour's light at a place of the picture, in `w`), both
/// buffers in the unordered access state; the share of the estimate and the
/// constant. `None` while the stand-in is off or its passes are unavailable.
pub(crate) fn around() -> Option<(&'static ID3D12Resource, &'static ID3D12Resource, f32, f32)> {
    let (level, constant) = match set() {
        Set::Off => return None,
        Set::Estimate(level) => (level, 0.0),
        Set::Constant(level) => (0.0, level),
    };
    let pass = pass()?;
    Some((&pass.cells, &pass.points, level, constant))
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn parse_neutral(value: &str) -> Option<f32> {
    value.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).map(|v| v.min(2.0))
}

pub(crate) fn neutral_level() -> Option<f32> {
    static LEVEL: OnceLock<Option<f32>> = OnceLock::new();
    *LEVEL.get_or_init(|| parse_neutral(&std::env::var("LARP_PROBE_NEUTRAL").unwrap_or_default()))
}

fn neutral_image(role: Role, desc: &D3D12_RESOURCE_DESC) -> bool {
    role == Role::Resolve
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT
        && desc.SampleDesc.Count == 1
        && desc.DepthOrArraySize == 1
        && desc.Width > 0 && desc.Width <= u64::from(u32::MAX) && desc.Height > 0
}

/// A default UAV uses mip zero; explicit views must name a 2D R32_UINT
/// mip-zero colour plane so full-resource dispatch bounds are valid.
pub(crate) fn neutral_uav(words: Option<&[u32; 10]>) -> bool {
    words.is_none_or(|d| crate::resource::pc_format(d[0]) == 42 && d[1] == 4 && d[4] == 0 && d[5] == 0)
}

const NEUTRAL_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), DescriptorTable(UAV(u0))"
cbuffer Params : register(b0) { float level; uint width; uint height; };
RWTexture2D<uint> light : register(u0);
uint pack(float3 c) {
    float peak = max(c.r, max(c.g, c.b));
    int exponent = max(-16, int(floor(log2(max(peak, 1e-9))))) + 1;
    float scale = exp2(float(exponent - 9));
    uint3 m = uint3(floor(c / scale + 0.5));
    if (max(m.r, max(m.g, m.b)) > 511) {
        exponent++; scale *= 2; m = uint3(floor(c / scale + 0.5));
    }
    return (uint(exponent + 15) << 27) | m.r | (m.g << 9) | (m.b << 18);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void neutral(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    light[at.xy] = pack(float3(1.0, 0.98, 0.94) * level);
}
"#;

struct NeutralPass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

fn make_neutral(device: &ID3D12Device) -> windows::core::Result<NeutralPass> {
    let code = crate::host::compile(NEUTRAL_SOURCE, s!("neutral"), s!("cs_5_1"))?;
    // SAFETY: the shader contains its root signature; the code lives through creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        Ok(NeutralPass { root, pipeline: device.CreateComputePipelineState(&desc)? })
    }
}

/// Replaces only the diffuse probe UAV, before materials and the UI are composed.
/// Called after a direct nonempty dispatch, even when no matching depth exists.
pub(crate) fn neutral_after(list: &HostList, role: Role, desc: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE) -> bool {
    let Some(level) = neutral_level().filter(|_| neutral_image(role, desc)) else { return false };
    // With rays (here only with `LARP_AMBIENT_RT`'s band, [`on`]) the
    // band's keep and raise run instead: the traced light is kept, not replaced.
    if crate::rt::on() {
        return false;
    }
    static PASS: OnceLock<Option<NeutralPass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        make_neutral(&host()?.device)
            .inspect_err(|error| tracing::warn!(%error, "neutral probe replacement unavailable"))
            .ok()
    }) else { return false };
    let words = [level.to_bits(), desc.Width as u32, desc.Height];
    let l = &list.list;
    // SAFETY: the title just wrote this UAV; its heap remains set and its
    // lifetime is held by the title's dispatch. No depth descriptor is bound.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 3, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, image);
        l.SetPipelineState(&pass.pipeline);
        l.Dispatch((desc.Width as u32).div_ceil(8), desc.Height.div_ceil(8), 1);
        uav_barrier(l);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!(level, "neutral probe replacement recorded (LARP_PROBE_NEUTRAL)"));
    true
}

/// `LARP_AMBIENT_SPECULAR_BOUND=1` (off by default): a dispatch of the miss
/// program whose tables hold the rays' image and no depth of the picture is
/// followed all the same, by [`without_depth`].
///
/// Why: in the title's first minutes (the office of the opening, sessions
/// 2026-11-28 00:37 and 00:45) the place of the depth held a 1x1 texture and
/// no table entry was a depth of twice the image's size, so the stand-in ran
/// in no frame for about three minutes: 241 to 570 dispatches every ten
/// seconds left with the sky's light, in a room a hundred times darker. Skin,
/// glasses and eyes mirrored the sky.
fn bound_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_AMBIENT_SPECULAR_BOUND").is_some_and(|v| v == "1"))
}

/// `LARP_AMBIENT_SPECULAR_FILL=1` (off by default; with the reflection stand-in on): every
/// dispatch of the miss program for opaque and transparent surfaces is followed by
/// [`without_depth`], which gives every texel of the rays' image the light around, in place of the
/// estimate along the reflected direction and of the bound; and the opaque layer's program, left
/// out otherwise, runs (`draw.rs`, `sky_miss_left_out`).
///
/// Why: the rays' image is written in tiles, and only the miss program writes the tiles of rays
/// that found nothing. Left out (for the white grain of its sky light on floors), those tiles kept
/// bytes of earlier frames: pieces of the picture from other views and black blocks, read by every
/// glossy surface as a shimmer that moves with the camera (a blue bucket, blinds, a counter; a
/// fork's frame capture, 2026-11-28). The estimate along the reflected direction makes its normals
/// from the depth and is the grain itself on a floor seen at a grazing angle. The light around has
/// no direction and no texel of its own: nothing to be ragged. Port of the fill in advxrsary's
/// fork commit dd8979582 (fork PR #4347), where it was on by default.
pub(crate) fn fill_asked() -> bool {
    if specular().is_none() {
        return false;
    }
    match std::env::var_os("LARP_AMBIENT_SPECULAR_FILL") {
        Some(v) => v == "1",
        None => !crate::rt::on(),
    }
}

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    /// Dispatches of the miss program with a pass recorded, frames they were
    /// in, and those left alone because of their layer or missing views.
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    /// Those followed without a depth ([`without_depth`]).
    bound: AtomicU64,
    last_frame: AtomicU64,
    /// Bit 0 opaque surfaces, 1 alpha, 2 water, 3 others.
    layers: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    bound: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    Ran(u32),
    Water,
    NotReady,
    /// Followed without a depth ([`without_depth`]).
    Bound,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    if specular().is_none() {
        return;
    }
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
        MissNote::Bound => {
            s.bound.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    let Specular { share, sky } = specular().unwrap_or(Specular { share: 0.0, sky: 0.0 });
    tracing::info!(
        "a stand-in for reflections (LARP_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} directional passes recorded after CS_RayMiss (surfaces: {}); {} of water or the alpha layer \
         and {} without usable views left as the title had them; {} depth-free passes recorded \
         (LARP_AMBIENT_SPECULAR_BOUND=1: now {})",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Relaxed),
        s.ran.swap(0, Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water.swap(0, Relaxed),
        s.not_ready.swap(0, Relaxed),
        s.bound.swap(0, Relaxed),
        if bound_asked() { "on" } else { "off" },
    );
}

/// After a dispatch of the miss program whose tables hold the rays' image
/// (`views.image`) and no depth of the picture, in `list` with the program's
/// view heap set ([`bound_asked`]). No point and no normal can be had, so no
/// reflected direction: every texel takes the light the points gathered
/// around the surface seen there (last frame's, by its place on screen), and
/// the room's slow mean before any were gathered. The screen-space resolve
/// that comes next still writes what it found over it, as after [`after`].
/// Replaces the list's compute root signature and pipeline; false if it
/// recorded nothing. The pass leaves the image alone until the GPU has kept
/// a room mean.
pub(crate) fn without_depth(list: &HostList, views: &Views) -> bool {
    let Some(Specular { share, sky }) = specular() else {
        return false;
    };
    if !(bound_asked() || fill_asked()) {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let Some(bound) = &pass.bound else {
        return false;
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            size = ?views.size,
            share,
            sky,
            "a stand-in for reflections without the scene's depth (LARP_AMBIENT_SPECULAR_BOUND=1)"
        );
    });
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip([share, sky]) {
        *to = v.to_bits();
    }
    let every = every();
    let run_sky_miss = pass.sky_miss.is_some()
        && (every <= 1 || CADENCE.run_miss_sky(crate::frame::current(), every));
    let l = &list.list;
    // SAFETY: an open list with the heap of the view set; the title's
    // program has just used the image through this view, so its texture is in the
    // state the view needs; the pass reads no depth (the table is given the
    // image's view, as the keep is: `draw.rs`); buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.image);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        if run_sky_miss
            && let Some(sky_miss) = &pass.sky_miss
        {
            l.SetPipelineState(sky_miss);
            l.Dispatch(1, 1, 1);
            uav_barrier(l);
        }
        l.SetPipelineState(bound);
        l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
        uav_barrier(l);
    }
    true
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    let Some(pass) = pass() else {
        return false;
    };
    // The share of the estimate, and the constant (for reflections: the
    // share of the title's sky kept); the keep runs for either stand-in.
    let (level, constant) = match (role, set(), specular()) {
        (Role::Miss, _, Some(s)) => (s.share, s.sky),
        (Role::Miss, _, None) => return false,
        (Role::Radiance, Set::Off, Some(_)) => (0.0, 0.0),
        (_, Set::Off, _) => return false,
        (_, Set::Estimate(level), _) => (level, 0.0f32),
        (_, Set::Constant(level), _) => (0.0, level),
    };
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return false;
    }
    if role == Role::Alpha && (constant > 0.0 || alpha() == 0.0) {
        return false;
    }
    let every = every();
    let frame = if every > 1 { crate::frame::current() } else { 0 };
    if role == Role::Radiance && !CADENCE.run_radiance(frame, every) {
        return false;
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 5 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    let (least, most) = bounds();
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = follow_rate(every).to_bits();
    words[MOST] = most.to_bits();
    words[10] = if role == Role::Alpha { alpha() } else { air() }.to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = u32::from(chroma_scrub());
    words[LEAST] = least.to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
            }
            Role::Air | Role::Alpha => {
                run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2))
            }
            Role::Resolve => {
                if constant == 0.0 && CADENCE.run_resolve(frame, every) {
                    run(&pass.place, 8, 9, 1);
                    if let Some(sky_eval) = &pass.sky_eval {
                        run(sky_eval, 1, 1, 1);
                    }
                    run(&pass.gather, pass.px.div_ceil(16), pass.py.div_ceil(8), 1);
                }
                let scaled_ran = if pass.scale > 1
                    && let (Some(coarse_root), Some(raise_coarse), Some(raise_upsample)) =
                        (&pass.coarse_root, &pass.raise_coarse, &pass.raise_upsample)
                    && let Some(coarse_buf) = pass.coarse_buffer(views.depth_size[0], views.depth_size[1])
                {
                    // Hold the scratch buffer on the command list so a later DRS grow
                    // cannot release it while this submission is still in flight.
                    list.keep(&coarse_buf);
                    let sw = views.depth_size[0].div_ceil(pass.scale);
                    let sh = views.depth_size[1].div_ceil(pass.scale);
                    l.SetComputeRootSignature(coarse_root);
                    l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
                    l.SetComputeRootDescriptorTable(1, views.depth);
                    l.SetComputeRootDescriptorTable(2, views.image);
                    l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                    l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                    l.SetComputeRootUnorderedAccessView(5, coarse_buf.GetGPUVirtualAddress());
                    run(raise_coarse, sw.div_ceil(8), sh.div_ceil(8), 1);
                    run(raise_upsample, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                    true
                } else {
                    false
                };
                if !scaled_ran {
                    run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                }
            }
            Role::Miss => {
                if let Some(sky_miss) = &pass.sky_miss
                    && (every <= 1 || CADENCE.run_miss_sky(frame, every))
                {
                    run(sky_miss, 1, 1, 1);
                }
                if every <= 1 || CADENCE.run_miss_gather(frame, every) {
                    // The points afresh, from this frame's depth: the diffuse
                    // stand-in makes them later in the frame.
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, pass.px.div_ceil(16), pass.py.div_ceil(8), 1);
                }
                run(&pass.reflect, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pass compiles: one that did not would take the stand-in away
    /// at the first frame (and the one without a depth, itself alone).
    #[test]
    fn the_passes_compile() {
        let passes = [
            ("KEEP", s!("keep")),
            ("KEEP", s!("mean")),
            ("PLACE", s!("place")),
            ("GATHER", s!("gather")),
            ("GATHER\n#define PX 80\n#define PY 45", s!("gather")),
            ("GATHER\n#define PX 64\n#define PY 36", s!("gather")),
            ("RAISE", s!("raise")),
            ("RAISE\n#define AO_SAMPLES 0", s!("raise")),
            ("RAISE\n#define AO_SAMPLES 4\n#define SKY 1.0\n#define SKY_ON 1", s!("raise")),
            ("RAISE_COARSE\n#define SCALE 2\n#define PX 80\n#define PY 45\n#define AO_SAMPLES 4\n#define SKY 1.0\n#define SKY_ON 1", s!("raise_coarse")),
            ("RAISE_COARSE\n#define SCALE 4\n#define PX 64\n#define PY 36\n#define AO_SAMPLES 0\n#define SKY 1.0\n#define SKY_ON 1", s!("raise_coarse")),
            ("RAISE_UPSAMPLE\n#define SCALE 2\n#define PX 80\n#define PY 45", s!("raise_upsample")),
            ("RAISE_UPSAMPLE\n#define SCALE 4\n#define PX 64\n#define PY 36", s!("raise_upsample")),
            ("SKY_EVAL\n#define SKY 1.0\n#define SKY_ON 1", s!("sky_eval")),
            ("SKY_EVAL\n#define SKY 1.0\n#define SKY_ON 1\n#define EVERY 4", s!("sky_eval")),
            ("SKY_MISS\n#define SKY 1.0\n#define SKY_ON 1", s!("sky_miss")),
            ("SKY_MISS\n#define SKY 1.0\n#define SKY_ON 1\n#define EVERY 4", s!("sky_miss")),
            ("AIR", s!("clear_air")),
            ("AIR\n#define AIR_ROOM", s!("clear_air")),
            ("REFLECT", s!("reflect_light")),
            ("BOUND", s!("bound_light")),
        ];
        for (part, entry) in passes {
            let code = crate::host::compile(&format!("#define {part}\n#define FLOOR 0.55\n{SOURCE}"), entry, s!("cs_5_1"));
            assert!(code.is_ok(), "{part}: {:?}", code.err());
        }
    }

    /// In dark interiors or menus, the near air cap must not exceed the local
    /// surface light seen in that direction, avoiding milky haze (#1395): the
    /// sum `clear_air` makes with AIR_ROOM, on numbers. (dheerajc8073's test.)
    #[test]
    fn clear_air_cap_bounds_dark_interiors() {
        let luma = [0.2126f32, 0.7152, 0.0722];
        let dot_luma = |rgb: [f32; 3]| rgb[0] * luma[0] + rgb[1] * luma[1] + rgb[2] * luma[2];

        // A screen mean raised by a white menu or a distant lamp, the camera
        // on a dark interior wall.
        let cells_luma = dot_luma([0.8, 0.8, 0.8]);
        let seen_luma = dot_luma([0.01, 0.01, 0.01]);
        let room = cells_luma.min(seen_luma);
        let air = 1.5f32;

        // Near slices (far = 0): bounded by the wall, not the menu.
        let cap_near = air * (room + (seen_luma - room) * 0.0);
        let cap_far = air * (room + (seen_luma - room) * 1.0);
        assert!((cap_near - air * seen_luma).abs() < 1e-6);
        assert!((cap_far - air * seen_luma).abs() < 1e-6);
        assert!(cap_near < 0.02, "cap_near {cap_near} should not blow out to menu level");

        // A dark room, looking towards a bright window.
        let r_luma = dot_luma([0.03, 0.03, 0.03]);
        let w_luma = dot_luma([2.0, 2.0, 2.0]);
        let room_win = r_luma.min(w_luma);
        let cap_room_near = air * (room_win + (w_luma - room_win) * 0.0);
        let cap_room_far = air * (room_win + (w_luma - room_win) * 1.0);
        assert!((cap_room_near - air * r_luma).abs() < 1e-6);
        assert!((cap_room_far - air * w_luma).abs() < 1e-6);
        assert!(cap_room_near < cap_room_far);
    }

    #[test]
    fn neutral_probe_settings_and_image_scope() {
        for value in ["", "0", "off", "-1", "nan", "inf", "constant:0.3"] {
            assert_eq!(parse_neutral(value), None, "{value}");
        }
        assert_eq!(parse_neutral(" 0.3 "), Some(0.3));
        assert_eq!(parse_neutral("100"), Some(2.0));
        assert!(neutral_uav(None));
        let mut view = [0u32; 10];
        view[0] = 42;
        view[1] = 4;
        assert!(neutral_uav(Some(&view)));
        for (word, value) in [(0, 26), (1, 5), (4, 1), (5, 1)] {
            let mut invalid = view;
            invalid[word] = value;
            assert!(!neutral_uav(Some(&invalid)));
        }
        let image = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
            Width: 1280, Height: 720, DepthOrArraySize: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(neutral_image(Role::Resolve, &image));
        for role in [Role::Radiance, Role::Air, Role::Miss] {
            assert!(!neutral_image(role, &image));
        }
        for bad in [
            D3D12_RESOURCE_DESC { Width: 0, ..image },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..image },
            D3D12_RESOURCE_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT, ..image },
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..image },
        ] {
            assert!(!neutral_image(Role::Resolve, &bad));
        }
    }


    #[test]
    fn parse_sky_settings() {
        for value in ["", "0", "off", "-1", "nan", "inf", "abc"] {
            assert_eq!(parse_sky(value), 0.0, "{value}");
        }
        assert_eq!(parse_sky(" 0.8 "), 0.8);
        assert_eq!(parse_sky("1.0"), 1.0);
        assert_eq!(parse_sky("10.0"), 4.0);
    }

    /// Outdoor sky-light floor math (`sky_eval` + `raise`): lifts daytime
    /// shadowed outdoor ground weighted by upward normal and AO, while keeping
    /// dark interiors, large closed halls, and night scenes with streetlights
    /// untouched.
    #[test]
    fn sky_floor_daytime_indoor_night_behavior() {
        let luma = [0.2126f32, 0.7152, 0.0722];
        let dot_luma = |rgb: [f32; 3]| rgb[0] * luma[0] + rgb[1] * luma[1] + rgb[2] * luma[2];
        let smoothstep = |e0: f32, e1: f32, x: f32| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let compress_sky = |raw: [f32; 3]| {
            let rl = dot_luma(raw);
            let comp_l = rl / (1.0 + rl * 0.65);
            let scale = comp_l / rl.max(1e-6);
            let mut comp = [raw[0] * scale, raw[1] * scale, raw[2] * scale];
            if comp_l > 1e-4 {
                for ch in &mut comp {
                    let chroma = (*ch / comp_l).clamp(0.55, 1.45);
                    *ch = (1.0 + (chroma - 1.0) * 0.65) * comp_l;
                }
            }
            comp
        };
        let eval_sky_floor = |sky_strength: f32,
                              sky_frac: f32,
                              vis_sky: Option<[f32; 3]>,
                              miss_sky: Option<[f32; 3]>,
                              room_luma: f32,
                              bright_rms: f32,
                              ny: f32,
                              open: f32| {
            if sky_strength <= 0.0 {
                return [0.0; 3];
            }
            let outdoor = smoothstep(0.012, 0.08, sky_frac);
            if outdoor <= 1e-3 {
                return [0.0; 3];
            }
            let sky_base = match (vis_sky.map(compress_sky), miss_sky.map(compress_sky)) {
                (Some(v), Some(m)) => [0.5 * (v[0] + m[0]), 0.5 * (v[1] + m[1]), 0.5 * (v[2] + m[2])],
                (Some(v), None) => v,
                (None, Some(m)) => m,
                (None, None) => {
                    let rel_luma = (room_luma.max(bright_rms * 0.65) * 0.65).min(0.85);
                    [1.0 * rel_luma, 0.96 * rel_luma, 0.92 * rel_luma]
                }
            };
            let hemi = 0.22 + (1.0 - 0.22) * (0.5 + 0.5 * ny).clamp(0.0, 1.0);
            let s = sky_strength * outdoor * hemi * open;
            [sky_base[0] * s, sky_base[1] * s, sky_base[2] * s]
        };

        // Default off: exact zero contribution everywhere.
        let off = eval_sky_floor(0.0, 0.25, Some([0.8, 1.1, 1.5]), None, 0.6, 1.0, 1.0, 1.0);
        assert_eq!(off, [0.0; 3]);

        // Daytime outdoors: shadowed upward ground gets plausible sky irradiance (~0.4-0.9),
        // stronger than vertical walls and much stronger than undersides.
        let day_vis = [0.6, 0.95, 1.4];
        let day_miss = [1.0, 1.4, 2.0];
        let ground = dot_luma(eval_sky_floor(1.0, 0.20, Some(day_vis), Some(day_miss), 0.7, 1.1, 0.95, 1.0));
        let plants = dot_luma(eval_sky_floor(1.0, 0.20, Some(day_vis), Some(day_miss), 0.7, 1.1, 0.5, 0.65));
        let wall = dot_luma(eval_sky_floor(1.0, 0.20, Some(day_vis), Some(day_miss), 0.7, 1.1, 0.0, 0.9));
        let under = dot_luma(eval_sky_floor(1.0, 0.20, Some(day_vis), Some(day_miss), 0.7, 1.1, -0.95, 0.6));
        assert!((0.45..=0.85).contains(&ground), "ground sky floor {ground} out of daytime range");
        assert!(plants > 0.22 && plants < ground, "plants {plants} vs ground {ground}");
        assert!(wall < ground && under < wall, "expected ground {ground} > wall {wall} > under {under}");

        // Under tree canopy (3% visible sky) still lifts shadowed ground meaningfully.
        let canopy = dot_luma(eval_sky_floor(1.0, 0.03, Some(day_vis), Some(day_miss), 0.4, 0.9, 0.95, 0.85));
        assert!(canopy > 0.08 && canopy < ground, "canopy sky floor {canopy} should be gentle and non-zero");

        // Relative scene-luminance fallback when neither visible sky nor CS_RayMiss is available.
        let fallback_day = dot_luma(eval_sky_floor(1.0, 0.20, None, None, 0.65, 1.1, 0.95, 1.0));
        assert!((0.35..=0.60).contains(&fallback_day), "daytime relative fallback {fallback_day} out of range");

        // Daytime indoor room (and closed warehouse): no sky pixels -> zero sky floor even if
        // CS_RayMiss reads boosted indoor-exposed sky [15, 20, 30].
        let indoor = dot_luma(eval_sky_floor(1.0, 0.0, None, Some([15.0, 20.0, 30.0]), 0.05, 0.1, 1.0, 1.0));
        assert_eq!(indoor, 0.0);
        let small_window = dot_luma(eval_sky_floor(1.0, 0.01, None, Some([15.0, 20.0, 30.0]), 0.05, 0.1, 1.0, 1.0));
        assert_eq!(small_window, 0.0);

        // Outdoors at night: sky dome is dark even if streetlights are on screen.
        let night = dot_luma(eval_sky_floor(
            1.0,
            0.25,
            Some([0.01, 0.015, 0.03]),
            Some([0.02, 0.03, 0.05]),
            0.20,
            0.35,
            1.0,
            1.0,
        ));
        assert!(night < 0.04, "night sky floor {night} should stay dark");

        // Extreme near-sun glare stays compressed below blowout (~2.0).
        let glare = dot_luma(eval_sky_floor(1.0, 0.30, Some([12.0, 12.0, 12.0]), Some([12.0, 12.0, 12.0]), 1.2, 1.8, 1.0, 1.0));
        assert!(glare < 1.55, "compressed sky glare {glare} must stay below blowout");
    }

    #[test]
    fn cheap_mode_knob_parsers() {
        // LARP_AMBIENT_SCALE: only 1, 2, 4 accepted; invalid defaults to 1.
        for v in ["", "0", "1", "3", "8", "-2", "abc"] {
            assert_eq!(parse_scale(v), 1, "{v}");
        }
        assert_eq!(parse_scale(" 2 "), 2);
        assert_eq!(parse_scale("4"), 4);
        assert_eq!(point_grid(1), (160, 90));
        assert_eq!(point_grid(2), (80, 45));
        assert_eq!(point_grid(4), (64, 36));
        assert_eq!(point_bytes_for(160, 90), (160 * 90 * 3 + 1) * 16);
        assert!(point_bytes_for(80, 45) < point_bytes_for(160, 90));

        // LARP_AMBIENT_AO_SAMPLES: 0/off disables AO, capped at 16, invalid defaults to 12.
        assert_eq!(parse_ao_samples("0"), 0);
        assert_eq!(parse_ao_samples(" OFF "), 0);
        assert_eq!(parse_ao_samples("4"), 4);
        assert_eq!(parse_ao_samples("12"), 12);
        assert_eq!(parse_ao_samples("99"), 16);
        for v in ["", "-1", "abc", "1.5"] {
            assert_eq!(parse_ao_samples(v), 12, "{v}");
        }

        // LARP_AMBIENT_EVERY: positive integer capped at 16, invalid/0 defaults to 1.
        for v in ["", "0", "-3", "off", "abc"] {
            assert_eq!(parse_every(v), 1, "{v}");
        }
        assert_eq!(parse_every("1"), 1);
        assert_eq!(parse_every(" 4 "), 4);
        assert_eq!(parse_every("100"), 16);

        // Temporal smoothing adjustment matches single-frame exponential decay.
        assert!((follow_rate(1) - 0.04).abs() < 1e-6);
        let r4 = follow_rate(4);
        assert!(((1.0 - r4) - 0.96f32.powi(4)).abs() < 1e-6);
    }

    #[test]
    fn cadence_throttling_and_warmup_ordering() {
        // Default every=1 always updates every call, including repeated same-frame calls.
        let c1 = Cadence::new();
        for f in [0, 0, 1, 1, 2] {
            assert!(c1.run_radiance(f, 1));
            assert!(c1.run_resolve(f, 1));
            assert!(c1.run_miss_sky(f, 1));
            assert!(c1.run_miss_gather(f, 1));
        }

        // Resolve arriving before first Radiance: never throttled until Radiance has run,
        // then first Resolve after Radiance runs immediately on frame 2, then aligns to every=4.
        let c4 = Cadence::new();
        assert!(c4.run_resolve(1, 4), "pre-radiance resolve must not throttle");
        assert!(c4.run_radiance(1, 4), "first radiance must run");
        assert!(!c4.run_radiance(1, 4), "duplicate same-frame radiance skipped");
        assert!(c4.run_resolve(2, 4), "first resolve after radiance must populate points immediately");
        assert!(!c4.run_radiance(2, 4));
        assert!(!c4.run_radiance(3, 4));
        assert!(!c4.run_resolve(3, 4));
        assert!(c4.run_radiance(4, 4), "aligned frame 4 updates");
        assert!(c4.run_resolve(4, 4), "aligned frame 4 updates");
        assert!(!c4.run_resolve(5, 4));
        // Skipped frame 8 -> frame 9 still triggers because (9 - 4 >= 4).
        assert!(c4.run_resolve(9, 4));
        assert!(c4.run_resolve(12, 4), "re-aligns to multiple of 4");

        // Multiple CS_RayMiss dispatches in the same frame only run sky_miss once.
        assert!(c4.run_miss_sky(1, 4));
        assert!(!c4.run_miss_sky(1, 4));
        assert!(!c4.run_miss_sky(2, 4));
        assert!(!c4.run_miss_sky(3, 4));
        assert!(c4.run_miss_sky(4, 4));
        assert!(!c4.run_miss_sky(4, 4));
    }

    #[test]
    fn bilateral_upsample_alignment_and_edge_rejection() {
        // Mirror `raise_upsample` math on a 1D slice across a sharp depth edge:
        // coarse[0] at p=1 has foreground depth 5m (val=0.8), coarse[1] at p=3 has sky 1000m (val=0.0).
        let upsample_1d = |p: i32, cz: f32, scale: i32, samples: &[(f32, f32)]| -> f32 {
            let g = (p as f32 - (scale / 2) as f32) / scale as f32;
            let g0 = g.floor() as i32;
            let f = g - g0 as f32;
            let mut acc = 0.0f32;
            let mut wsum = 0.0f32;
            for k in 0..2 {
                let q = (g0 + k).clamp(0, samples.len() as i32 - 1) as usize;
                let (val, sz) = samples[q];
                let b = if k == 1 { f } else { 1.0 - f };
                let dz = (sz - cz).abs() / sz.min(cz).max(0.01);
                let w = (b + 1e-3) / (0.02 + dz);
                acc += w * val;
                wsum += w;
            }
            acc / wsum.max(1e-6)
        };

        // Flat surface at scale=2: exact value at coarse centres, exact 50/50 midpoint.
        let flat = [(0.2, 10.0), (0.6, 10.0)];
        assert!((upsample_1d(1, 10.0, 2, &flat) - 0.2).abs() < 1e-3);
        assert!((upsample_1d(2, 10.0, 2, &flat) - 0.4).abs() < 1e-3);
        assert!((upsample_1d(3, 10.0, 2, &flat) - 0.6).abs() < 1e-3);

        // Sharp depth silhouette (5m foreground vs 1000m sky): midpoint p=2 rejects wrong depth in both directions.
        let edge = [(0.8, 5.0), (0.0, 1000.0)];
        let fg_mid = upsample_1d(2, 5.0, 2, &edge);
        let bg_mid = upsample_1d(2, 1000.0, 2, &edge);
        assert!(fg_mid > 0.79, "foreground pixel leaked sky: {fg_mid}");
        assert!(bg_mid < 0.01, "sky pixel leaked foreground halo: {bg_mid}");

        // Scale=4 alignment: coarse[0] at p=2, coarse[1] at p=6, midpoint at p=4.
        assert!((upsample_1d(2, 10.0, 4, &flat) - 0.2).abs() < 1e-3);
        assert!((upsample_1d(4, 10.0, 4, &flat) - 0.4).abs() < 1e-3);
        assert!((upsample_1d(6, 10.0, 4, &flat) - 0.6).abs() < 1e-3);
    }

    #[test]
    fn v100_ambient_pipeline_test() {
        assert!(build().is_some(), "ambient fallback full Pass must compile on host GPU");
        assert_eq!(role(b"xxxxCS_ScreenProbes_TemporalResolve.pdb"), Some(Role::Resolve));
        assert_eq!(role(b"xxxxCS_CacheScreenSpaceRadiance.pdb"), Some(Role::Radiance));
        assert_eq!(role(b"xxxxCS_AccumulateLocalLightInscatteringVolume.pdb"), Some(Role::Air));
    }
}
