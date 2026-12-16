//! Sampler mip LOD bias adjustment (`LARP_MIP_BIAS`, off by default).
//!
//! When upscaling renders at a fraction of the output resolution, textures
//! sampled with the title's default `MipLODBias` select coarser mips than the
//! display pixel density warrants. Setting `LARP_MIP_BIAS` shifts eligible
//! linear/anisotropic samplers' `MipLODBias` so mip selection matches the
//! target resolution (or applies an explicit offset), leaving comparison,
//! reduction, flat-LOD, and point samplers untouched.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPARISON_FUNC_NEVER, D3D12_MIP_LOD_BIAS_MAX, D3D12_MIP_LOD_BIAS_MIN, D3D12_SAMPLER_DESC,
};

pub(crate) const SWITCH: &str = "LARP_MIP_BIAS";

const SUMMARY_SAMPLE_LIMIT: u64 = 256;
const SUMMARY_TIME_LIMIT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Mode {
    Off,
    Auto,
    AutoSoft,
    Offset(f32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Changed,
    Comparison,
    Reduction,
    FlatLod,
    Point,
    Same,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct BiasHistogram {
    lt_neg1: u64,
    neg: u64,
    zero: u64,
    pos: u64,
    gt_pos1: u64,
    non_finite: u64,
}

impl BiasHistogram {
    fn record(&mut self, bias: f32) {
        if !bias.is_finite() {
            self.non_finite += 1;
        } else if bias < -1.0 {
            self.lt_neg1 += 1;
        } else if bias < 0.0 {
            self.neg += 1;
        } else if bias == 0.0 {
            self.zero += 1;
        } else if bias <= 1.0 {
            self.pos += 1;
        } else {
            self.gt_pos1 += 1;
        }
    }
}

struct Stats {
    started: Instant,
    total: u64,
    changed: u64,
    comparison: u64,
    reduction: u64,
    flat_lod: u64,
    point: u64,
    same: u64,
    histogram: BiasHistogram,
}

impl Stats {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            total: 0,
            changed: 0,
            comparison: 0,
            reduction: 0,
            flat_lod: 0,
            point: 0,
            same: 0,
            histogram: BiasHistogram::default(),
        }
    }

    fn record(&mut self, original_bias: f32, verdict: Verdict) {
        self.total += 1;
        self.histogram.record(original_bias);
        match verdict {
            Verdict::Changed => self.changed += 1,
            Verdict::Comparison => self.comparison += 1,
            Verdict::Reduction => self.reduction += 1,
            Verdict::FlatLod => self.flat_lod += 1,
            Verdict::Point => self.point += 1,
            Verdict::Same => self.same += 1,
        }
    }
}

static RENDER_RATIO: AtomicU32 = AtomicU32::new(0);
static SUMMARISED: AtomicBool = AtomicBool::new(false);
static STATS: Mutex<Option<Stats>> = Mutex::new(None);

fn parse(value: &str) -> Mode {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Mode::Off;
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Mode::Auto;
    }
    if trimmed.eq_ignore_ascii_case("auto-soft") {
        return Mode::AutoSoft;
    }
    match trimmed.parse::<f32>() {
        Ok(v) if v.is_finite() => Mode::Offset(v.clamp(-16.0, 16.0)),
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let Ok(raw) = std::env::var(SWITCH) else {
            return Mode::Off;
        };
        let parsed = parse(&raw);
        if parsed == Mode::Off && !raw.trim().is_empty() && !raw.trim().eq_ignore_ascii_case("off") && raw.trim() != "0" {
            tracing::warn!(value = raw.trim(), "{SWITCH}: unrecognized value; staying off");
        }
        parsed
    })
}

/// Records the active render-to-output width ratio (`None` when upscaling is off).
pub(crate) fn set_scale(ratio: Option<f32>) {
    let bits = match ratio {
        Some(r) if r.is_finite() && r > 0.0 => r.to_bits(),
        _ => 0,
    };
    RENDER_RATIO.store(bits, Relaxed);
}

fn render_ratio() -> Option<f32> {
    let bits = RENDER_RATIO.load(Relaxed);
    if bits == 0 {
        return None;
    }
    let ratio = f32::from_bits(bits);
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

pub(crate) fn offset(mode: Mode, ratio: Option<f32>) -> f32 {
    let valid_ratio = ratio.filter(|r| r.is_finite() && *r > 0.0);
    let raw = match mode {
        Mode::Off => return 0.0,
        Mode::Auto => valid_ratio.map_or(0.0, |r| r.log2() - 1.0),
        Mode::AutoSoft => valid_ratio.map_or(0.0, f32::log2),
        Mode::Offset(v) => v,
    };
    if raw.is_finite() { raw.clamp(-16.0, 16.0) } else { 0.0 }
}

fn apply(mut desc: D3D12_SAMPLER_DESC, offset: f32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let filter = desc.Filter.0 as u32;
    let reduction = (filter >> 7) & 3;
    if reduction == 1 || desc.ComparisonFunc != D3D12_COMPARISON_FUNC_NEVER {
        return (desc, Verdict::Comparison);
    }
    if reduction != 0 {
        return (desc, Verdict::Reduction);
    }
    if desc.MinLOD >= desc.MaxLOD {
        return (desc, Verdict::FlatLod);
    }
    if filter & 0x40 == 0 && filter & 0x14 == 0 {
        return (desc, Verdict::Point);
    }
    if offset == 0.0 || !offset.is_finite() {
        return (desc, Verdict::Same);
    }
    let bias = if desc.MipLODBias.is_nan() { 0.0 } else { desc.MipLODBias };
    let next = (bias + offset).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
    if next == desc.MipLODBias {
        return (desc, Verdict::Same);
    }
    desc.MipLODBias = next;
    (desc, Verdict::Changed)
}

fn record_stats(mode: Mode, ratio: Option<f32>, off: f32, original_bias: f32, verdict: Verdict) {
    static ENABLED_LOGGED: AtomicBool = AtomicBool::new(false);
    if !ENABLED_LOGGED.swap(true, Relaxed) {
        tracing::info!(
            ?mode,
            ?ratio,
            offset = off,
            "{SWITCH}: enabled; adjusting eligible sampler mip LOD bias"
        );
    }
    let mut guard = STATS.lock().unwrap_or_else(|e| e.into_inner());
    if SUMMARISED.load(Relaxed) {
        return;
    }
    let stats = guard.get_or_insert_with(Stats::new);
    stats.record(original_bias, verdict);
    if stats.total >= SUMMARY_SAMPLE_LIMIT || stats.started.elapsed() >= SUMMARY_TIME_LIMIT {
        SUMMARISED.store(true, Relaxed);
        let h = stats.histogram;
        tracing::info!(
            total = stats.total,
            changed = stats.changed,
            comparison = stats.comparison,
            reduction = stats.reduction,
            flat_lod = stats.flat_lod,
            point = stats.point,
            same = stats.same,
            bias_lt_neg1 = h.lt_neg1,
            bias_neg = h.neg,
            bias_zero = h.zero,
            bias_pos = h.pos,
            bias_gt_pos1 = h.gt_pos1,
            bias_non_finite = h.non_finite,
            "{SWITCH}: sampler summary (steady-state logging stopped)"
        );
        *guard = None;
    }
}

pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    let active_mode = mode();
    if active_mode == Mode::Off {
        return desc;
    }
    let ratio = render_ratio();
    let off = offset(active_mode, ratio);
    let original_bias = desc.MipLODBias;
    let (adjusted, verdict) = apply(desc, off);
    if !SUMMARISED.load(Relaxed) {
        record_stats(active_mode, ratio, off, original_bias, verdict);
    }
    adjusted
}

pub(crate) fn adjust_console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    adjust(crate::sampler::console(words))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPARISON_FUNC_LESS_EQUAL, D3D12_FILTER, D3D12_FILTER_ANISOTROPIC,
        D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR, D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_LINEAR,
        D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR, D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    };

    fn base_sampler(filter: D3D12_FILTER) -> D3D12_SAMPLER_DESC {
        D3D12_SAMPLER_DESC {
            Filter: filter,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MipLODBias: 0.0,
            MaxAnisotropy: 16,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            BorderColor: [0.0; 4],
            MinLOD: 0.0,
            MaxLOD: 16.0,
        }
    }

    #[test]
    fn parse_recognizes_modes_and_rejects_invalid() {
        assert_eq!(parse(""), Mode::Off);
        assert_eq!(parse("   "), Mode::Off);
        assert_eq!(parse("off"), Mode::Off);
        assert_eq!(parse("bad"), Mode::Off);
        assert_eq!(parse("NaN"), Mode::Off);
        assert_eq!(parse("inf"), Mode::Off);
        assert_eq!(parse("auto"), Mode::Auto);
        assert_eq!(parse(" AUTO "), Mode::Auto);
        assert_eq!(parse("auto-soft"), Mode::AutoSoft);
        assert_eq!(parse(" Auto-Soft "), Mode::AutoSoft);
        assert_eq!(parse("-1.5"), Mode::Offset(-1.5));
        assert_eq!(parse(" 2.25 "), Mode::Offset(2.25));
        assert_eq!(parse("-32.0"), Mode::Offset(-16.0));
        assert_eq!(parse("32.0"), Mode::Offset(16.0));
    }

    #[test]
    fn offset_computes_auto_autosoft_and_clamps() {
        assert_eq!(offset(Mode::Off, Some(0.5)), 0.0);
        assert_eq!(offset(Mode::Auto, None), 0.0);
        assert_eq!(offset(Mode::Auto, Some(0.0)), 0.0);
        assert_eq!(offset(Mode::Auto, Some(-0.5)), 0.0);
        assert_eq!(offset(Mode::Auto, Some(f32::NAN)), 0.0);
        assert_eq!(offset(Mode::Auto, Some(f32::INFINITY)), 0.0);
        assert_eq!(offset(Mode::Auto, Some(0.5)), -2.0);
        assert_eq!(offset(Mode::Auto, Some(1.0)), -1.0);
        assert_eq!(offset(Mode::AutoSoft, None), 0.0);
        assert_eq!(offset(Mode::AutoSoft, Some(0.5)), -1.0);
        assert_eq!(offset(Mode::AutoSoft, Some(1.0)), 0.0);
        assert_eq!(offset(Mode::Offset(-20.0), None), -16.0);
        assert_eq!(offset(Mode::Offset(20.0), None), 16.0);
        assert_eq!(offset(Mode::Offset(f32::NAN), None), 0.0);
    }

    #[test]
    fn apply_skips_ineligible_samplers_and_clamps_bias() {
        let comp_filter = apply(base_sampler(D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR), -1.0);
        assert_eq!(comp_filter.1, Verdict::Comparison);
        assert_eq!(comp_filter.0.MipLODBias, 0.0);

        let mut comp_func_desc = base_sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        comp_func_desc.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        assert_eq!(apply(comp_func_desc, -1.0).1, Verdict::Comparison);

        assert_eq!(apply(base_sampler(D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR), -1.0).1, Verdict::Reduction);
        assert_eq!(apply(base_sampler(D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_LINEAR), -1.0).1, Verdict::Reduction);

        let mut flat = base_sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        flat.MinLOD = 3.0;
        flat.MaxLOD = 3.0;
        assert_eq!(apply(flat, -1.0).1, Verdict::FlatLod);

        assert_eq!(apply(base_sampler(D3D12_FILTER_MIN_MAG_MIP_POINT), -1.0).1, Verdict::Point);
        assert_eq!(apply(base_sampler(D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR), -1.0).1, Verdict::Point);

        let linear = base_sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        assert_eq!(apply(linear, 0.0).1, Verdict::Same);

        let (changed, verdict) = apply(linear, -1.5);
        assert_eq!(verdict, Verdict::Changed);
        assert_eq!(changed.MipLODBias, -1.5);

        let (aniso, verdict) = apply(base_sampler(D3D12_FILTER_ANISOTROPIC), -2.0);
        assert_eq!(verdict, Verdict::Changed);
        assert_eq!(aniso.MipLODBias, -2.0);

        let mut min_clamped = linear;
        min_clamped.MipLODBias = -15.0;
        let (clamped, verdict) = apply(min_clamped, -5.0);
        assert_eq!(verdict, Verdict::Changed);
        assert_eq!(clamped.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(apply(clamped, -1.0).1, Verdict::Same);

        let mut max_clamped = linear;
        max_clamped.MipLODBias = 15.0;
        let (clamped, verdict) = apply(max_clamped, 5.0);
        assert_eq!(verdict, Verdict::Changed);
        assert_eq!(clamped.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);

        let mut nan_bias = linear;
        nan_bias.MipLODBias = f32::NAN;
        let (fixed, verdict) = apply(nan_bias, -1.0);
        assert_eq!(verdict, Verdict::Changed);
        assert_eq!(fixed.MipLODBias, -1.0);
    }

    #[test]
    fn unset_leaves_the_descriptor_alone() {
        let mut desc = base_sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        desc.MipLODBias = 1.25;
        let (res, verdict) = apply(desc, offset(parse(""), Some(0.5)));
        assert_eq!(verdict, Verdict::Same);
        assert_eq!(res.MipLODBias, 1.25);
        if std::env::var_os(SWITCH).is_none() {
            assert_eq!(adjust(desc).MipLODBias, 1.25);
        }
    }

    #[test]
    fn the_histogram_buckets_the_titles_biases() {
        let mut h = BiasHistogram::default();
        for b in [-2.5, -1.0, -0.25, 0.0, -0.0, 0.5, 1.0, 1.5, f32::NAN, f32::INFINITY] {
            h.record(b);
        }
        assert_eq!(
            h,
            BiasHistogram {
                lt_neg1: 1,
                neg: 2,
                zero: 2,
                pos: 2,
                gt_pos1: 1,
                non_finite: 2,
            }
        );
    }

    #[test]
    fn set_scale_updates_and_clears_render_ratio() {
        set_scale(Some(0.5));
        assert_eq!(render_ratio(), Some(0.5));
        set_scale(Some(0.75));
        assert_eq!(render_ratio(), Some(0.75));
        set_scale(None);
        assert_eq!(render_ratio(), None);
        set_scale(Some(0.0));
        assert_eq!(render_ratio(), None);
        set_scale(Some(-1.0));
        assert_eq!(render_ratio(), None);
        set_scale(Some(f32::NAN));
        assert_eq!(render_ratio(), None);
        set_scale(Some(f32::INFINITY));
        assert_eq!(render_ratio(), None);
    }
}
