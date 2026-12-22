//! 2048-point real-to-complex and complex-to-real transforms built on a
//! 1024-point radix-2 decimation-in-time complex FFT over split SoA arrays,
//! with an opt-in (`LARP_DSP_SIMD=1`) runtime-detected x86_64 AVX2+FMA path.

use std::sync::OnceLock;

fn parse_dsp_simd(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim() == "1")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DspKernels {
    #[cfg(target_arch = "x86_64")]
    pub(super) avx2_fma: bool,
}

impl DspKernels {
    pub(super) fn configured() -> Self {
        static KERNELS: OnceLock<DspKernels> = OnceLock::new();
        *KERNELS.get_or_init(|| {
            let k = Self::select(std::env::var("LARP_DSP_SIMD").ok().as_deref());
            if k.uses_avx2_fma() {
                tracing::info!(
                    "audio DSP: AVX2+FMA FFT and partitioned convolution enabled (LARP_DSP_SIMD=1)"
                );
            }
            k
        })
    }

    pub(super) fn select(_setting: Option<&str>) -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            avx2_fma: parse_dsp_simd(_setting)
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma"),
        }
    }

    #[inline(always)]
    pub(super) fn uses_avx2_fma(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.avx2_fma
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
}

pub(super) const FFT_SIZE: usize = 2048;
pub(super) const HALF_BINS: usize = FFT_SIZE / 2;
pub(super) const CFFT_SIZE: usize = FFT_SIZE / 2;
pub(super) const CFFT_HALF: usize = CFFT_SIZE / 2;
pub(super) const CFFT_LOG2: u32 = CFFT_SIZE.trailing_zeros();
pub(super) const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

const SWAP_PAIR_COUNT: usize = (CFFT_SIZE - (1 << (CFFT_LOG2 / 2))) / 2;

const _: () = assert!(FFT_SIZE.is_power_of_two() && CFFT_SIZE >= 8);
const _: () = assert!(HALF_BINS == CFFT_SIZE);
const _: () = assert!(super::BLOCK_SIZE == CFFT_SIZE);

/// SoA spectrum of `HALF_BINS` complex frequency bins (`0..HALF_BINS`),
/// also used as the 1024-point complex FFT working buffer (`CFFT_SIZE == HALF_BINS`).
#[repr(C, align(32))]
#[derive(Clone)]
pub(super) struct Spectrum {
    pub(super) re: [f32; HALF_BINS],
    pub(super) im: [f32; HALF_BINS],
}

impl Spectrum {
    pub(super) const ZERO: Self = Self {
        re: [0.0; HALF_BINS],
        im: [0.0; HALF_BINS],
    };
}

pub(super) struct FftPlan {
    bit_rev_9: [u16; CFFT_HALF],
    swap_pairs: [(u16, u16); SWAP_PAIR_COUNT],
    /// Entries `half..2 * half` hold `W_{2 * half}^k` for `stage in 2..CFFT_LOG2`.
    fwd_twiddles: Spectrum,
    inv_twiddles: Spectrum,
    /// Unpack/pack twiddle `T_k = -i * W_{FFT_SIZE}^k` for `k in 0..CFFT_HALF`.
    r2c_re: [f32; CFFT_HALF],
    r2c_im: [f32; CFFT_HALF],
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

pub(super) fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev_9 = [0u16; CFFT_HALF];
        let shift9 = u16::BITS - (CFFT_LOG2 - 1);
        for (q, slot) in bit_rev_9.iter_mut().enumerate() {
            *slot = (q as u16).reverse_bits() >> shift9;
        }

        let mut swap_pairs = [(0u16, 0u16); SWAP_PAIR_COUNT];
        let mut pair_idx = 0usize;
        let shift10 = u16::BITS - CFFT_LOG2;
        for i in 0..CFFT_SIZE {
            let j = ((i as u16).reverse_bits() >> shift10) as usize;
            if i < j {
                swap_pairs[pair_idx] = (i as u16, j as u16);
                pair_idx += 1;
            }
        }
        assert_eq!(pair_idx, SWAP_PAIR_COUNT);

        let mut fwd_twiddles = Spectrum::ZERO;
        let mut inv_twiddles = Spectrum::ZERO;
        for stage in 2..CFFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_twiddles.re[half + k] = c;
                fwd_twiddles.im[half + k] = -s;
                inv_twiddles.re[half + k] = c;
                inv_twiddles.im[half + k] = s;
            }
        }

        let mut r2c_re = [0.0f32; CFFT_HALF];
        let mut r2c_im = [0.0f32; CFFT_HALF];
        for k in 0..CFFT_HALF {
            let angle = std::f64::consts::PI * (k as f64) / (CFFT_SIZE as f64);
            let (sin, cos) = angle.sin_cos();
            r2c_re[k] = (-sin) as f32;
            r2c_im[k] = (-cos) as f32;
        }

        FftPlan {
            bit_rev_9,
            swap_pairs,
            fwd_twiddles,
            inv_twiddles,
            r2c_re,
            r2c_im,
        }
    })
}

/// Packs `BLOCK_SIZE` real samples (followed by `BLOCK_SIZE` implicit zeros)
/// into `z[j] = x[2j] + i * x[2j + 1]` in 10-bit bit-reversed order, with
/// stage-0 (`half = 1`) butterflies pre-applied by duplicating each sample into
/// its paired odd slot (`z[j + CFFT_HALF] == 0`).
#[inline]
pub(super) fn pack_zero_padded_input(
    input: &[f32; super::BLOCK_SIZE],
    dst: &mut Spectrum,
    plan: &FftPlan,
) {
    for q in 0..CFFT_HALF {
        let j = plan.bit_rev_9[q] as usize;
        let even = input[2 * j];
        let odd = input[2 * j + 1];
        dst.re[2 * q] = even;
        dst.re[2 * q + 1] = even;
        dst.im[2 * q] = odd;
        dst.im[2 * q + 1] = odd;
    }
}

#[inline]
pub(super) fn bit_reverse_swap(buf: &mut Spectrum, plan: &FftPlan) {
    for &(i, j) in &plan.swap_pairs {
        buf.re.swap(i as usize, j as usize);
        buf.im.swap(i as usize, j as usize);
    }
}

#[inline(always)]
fn butterfly_block(
    ur: &mut [f32],
    ui: &mut [f32],
    vr: &mut [f32],
    vi: &mut [f32],
    wr: &[f32],
    wi: &[f32],
) {
    let len = ur
        .len()
        .min(ui.len())
        .min(vr.len())
        .min(vi.len())
        .min(wr.len())
        .min(wi.len());
    let ur = &mut ur[..len];
    let ui = &mut ui[..len];
    let vr = &mut vr[..len];
    let vi = &mut vi[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (ur[k], ui[k]);
        let (br, bi) = (vr[k], vi[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let tr = br * cr - bi * ci;
        let ti = br * ci + bi * cr;
        ur[k] = ar + tr;
        ui[k] = ai + ti;
        vr[k] = ar - tr;
        vi[k] = ai - ti;
    }
}

/// In-place 1024-point radix-2 DIT FFT on bit-reversed SoA buffers (unnormalized).
/// When `SKIP_STAGE0` is true, the caller already folded stage 0 during zero-padded
/// input packing.
pub(super) fn fft1024<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    if !SKIP_STAGE0 {
        for (rc, ic) in buf.re.chunks_exact_mut(2).zip(buf.im.chunks_exact_mut(2)) {
            let (ur, tr) = (rc[0], rc[1]);
            let (ui, ti) = (ic[0], ic[1]);
            rc[0] = ur + tr;
            ic[0] = ui + ti;
            rc[1] = ur - tr;
            ic[1] = ui - ti;
        }
    }

    // Stage 1: half = 2, twiddles = [1, ∓i].
    for (rc, ic) in buf.re.chunks_exact_mut(4).zip(buf.im.chunks_exact_mut(4)) {
        let (u0r, u0i) = (rc[0], ic[0]);
        let (t0r, t0i) = (rc[2], ic[2]);
        rc[0] = u0r + t0r;
        ic[0] = u0i + t0i;
        rc[2] = u0r - t0r;
        ic[2] = u0i - t0i;

        let (u1r, u1i) = (rc[1], ic[1]);
        let (v1r, v1i) = (rc[3], ic[3]);
        let (t1r, t1i) = if INVERSE { (-v1i, v1r) } else { (v1i, -v1r) };
        rc[1] = u1r + t1r;
        ic[1] = u1i + t1i;
        rc[3] = u1r - t1r;
        ic[3] = u1i - t1i;
    }

    let tw = if INVERSE {
        &plan.inv_twiddles
    } else {
        &plan.fwd_twiddles
    };
    for stage in 2..CFFT_LOG2 {
        let half = 1usize << stage;
        let step = half << 1;
        let wr = &tw.re[half..step];
        let wi = &tw.im[half..step];
        for (rc, ic) in buf
            .re
            .chunks_exact_mut(step)
            .zip(buf.im.chunks_exact_mut(step))
        {
            let (ur, vr) = rc.split_at_mut(half);
            let (ui, vi) = ic.split_at_mut(half);
            butterfly_block(ur, ui, vr, vi, wr, wi);
        }
    }
}

/// Unpacks a 1024-point complex DFT of `z[n] = x[2n] + i * x[2n + 1]` into bins
/// `0..HALF_BINS` of the 2048-point real DFT (Nyquist is omitted, matching the
/// title's IR partition format).
pub(super) fn r2c_unpack(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    dst.re[0] = src.re[0] + src.im[0];
    dst.im[0] = 0.0;
    dst.re[CFFT_HALF] = src.re[CFFT_HALF];
    dst.im[CFFT_HALF] = -src.im[CFFT_HALF];
    for k in 1..CFFT_HALF {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (src.re[k], src.im[k]);
        let (br, bi) = (src.re[nk], src.im[nk]);
        let er = 0.5 * (ar + br);
        let ei = 0.5 * (ai - bi);
        let dr = 0.5 * (ar - br);
        let di = 0.5 * (ai + bi);
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr - ti * di;
        let pi = tr * di + ti * dr;
        dst.re[k] = er + pr;
        dst.im[k] = ei + pi;
        dst.re[nk] = er - pr;
        dst.im[nk] = pi - ei;
    }
}

/// Packs conjugate-symmetric bins `0..HALF_BINS` (with Nyquist zeroed) in-place
/// into `2 * Z[k]` so an unnormalized 1024-point inverse FFT yields `2 * x[2n]`
/// in `re` and `2 * x[2n + 1]` in `im`, matching `IFFT_SCALE = 2.0 / FFT_SIZE`.
pub(super) fn c2r_pack(buf: &mut Spectrum, plan: &FftPlan) {
    buf.im[0] = buf.re[0];
    buf.re[CFFT_HALF] *= 2.0;
    buf.im[CFFT_HALF] *= -2.0;
    for k in 1..CFFT_HALF {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (buf.re[k], buf.im[k]);
        let (br, bi) = (buf.re[nk], buf.im[nk]);
        let er = ar + br;
        let ei = ai - bi;
        let dr = ar - br;
        let di = ai + bi;
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr + ti * di;
        let pi = tr * di - ti * dr;
        buf.re[k] = er + pr;
        buf.im[k] = ei + pi;
        buf.re[nk] = er - pr;
        buf.im[nk] = pi - ei;
    }
}

pub(super) fn fft1024_with<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
    kernels: DspKernels,
) {
    #[cfg(target_arch = "x86_64")]
    if kernels.avx2_fma {
        // SAFETY: `DspKernels::select` verified both AVX2 and FMA.
        return unsafe { simd::fft1024_avx2_fma::<INVERSE, SKIP_STAGE0>(buf, plan) };
    }
    let _ = kernels;
    fft1024::<INVERSE, SKIP_STAGE0>(buf, plan);
}

pub(super) fn r2c_unpack_with(
    src: &Spectrum,
    dst: &mut Spectrum,
    plan: &FftPlan,
    kernels: DspKernels,
) {
    #[cfg(target_arch = "x86_64")]
    if kernels.avx2_fma {
        // SAFETY: `DspKernels::select` verified both AVX2 and FMA.
        return unsafe { simd::r2c_unpack_avx2_fma(src, dst, plan) };
    }
    let _ = kernels;
    r2c_unpack(src, dst, plan);
}

pub(super) fn c2r_pack_with(buf: &mut Spectrum, plan: &FftPlan, kernels: DspKernels) {
    #[cfg(target_arch = "x86_64")]
    if kernels.avx2_fma {
        // SAFETY: `DspKernels::select` verified both AVX2 and FMA.
        return unsafe { simd::c2r_pack_avx2_fma(buf, plan) };
    }
    let _ = kernels;
    c2r_pack(buf, plan);
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    use super::{CFFT_HALF, CFFT_LOG2, CFFT_SIZE, FftPlan, Spectrum};

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fft1024_avx2_fma<const INVERSE: bool, const SKIP_STAGE0: bool>(
        buf: &mut Spectrum,
        plan: &FftPlan,
    ) {
        if !SKIP_STAGE0 {
            for (rc, ic) in buf.re.chunks_exact_mut(2).zip(buf.im.chunks_exact_mut(2)) {
                let (ur, tr) = (rc[0], rc[1]);
                let (ui, ti) = (ic[0], ic[1]);
                rc[0] = ur + tr;
                ic[0] = ui + ti;
                rc[1] = ur - tr;
                ic[1] = ui - ti;
            }
        }

        // Stage 1: half = 2, twiddles = [1, ∓i].
        for (rc, ic) in buf.re.chunks_exact_mut(4).zip(buf.im.chunks_exact_mut(4)) {
            let (u0r, u0i) = (rc[0], ic[0]);
            let (t0r, t0i) = (rc[2], ic[2]);
            rc[0] = u0r + t0r;
            ic[0] = u0i + t0i;
            rc[2] = u0r - t0r;
            ic[2] = u0i - t0i;

            let (u1r, u1i) = (rc[1], ic[1]);
            let (v1r, v1i) = (rc[3], ic[3]);
            let (t1r, t1i) = if INVERSE { (-v1i, v1r) } else { (v1i, -v1r) };
            rc[1] = u1r + t1r;
            ic[1] = u1i + t1i;
            rc[3] = u1r - t1r;
            ic[3] = u1i - t1i;
        }

        let tw = if INVERSE {
            &plan.inv_twiddles
        } else {
            &plan.fwd_twiddles
        };

        // Stage 2: half = 4, step = 8 (128-bit AVX+FMA, constant twiddle vector).
        {
            let wr = &tw.re[4..8];
            let wi = &tw.im[4..8];
            // SAFETY: `wr`/`wi` hold 4 floats and `start + 8 <= CFFT_SIZE`.
            unsafe {
                let cr = _mm_loadu_ps(wr.as_ptr());
                let ci = _mm_loadu_ps(wi.as_ptr());
                for start in (0..CFFT_SIZE).step_by(8) {
                    let a = start;
                    let b = start + 4;
                    let ar = _mm_loadu_ps(buf.re.as_ptr().add(a));
                    let ai = _mm_loadu_ps(buf.im.as_ptr().add(a));
                    let br = _mm_loadu_ps(buf.re.as_ptr().add(b));
                    let bi = _mm_loadu_ps(buf.im.as_ptr().add(b));
                    let tr = _mm_fmsub_ps(br, cr, _mm_mul_ps(bi, ci));
                    let ti = _mm_fmadd_ps(br, ci, _mm_mul_ps(bi, cr));
                    _mm_storeu_ps(buf.re.as_mut_ptr().add(a), _mm_add_ps(ar, tr));
                    _mm_storeu_ps(buf.im.as_mut_ptr().add(a), _mm_add_ps(ai, ti));
                    _mm_storeu_ps(buf.re.as_mut_ptr().add(b), _mm_sub_ps(ar, tr));
                    _mm_storeu_ps(buf.im.as_mut_ptr().add(b), _mm_sub_ps(ai, ti));
                }
            }
        }

        // Stages 3..CFFT_LOG2: `half` is a multiple of 8.
        for stage in 3..CFFT_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let wr = &tw.re[half..step];
            let wi = &tw.im[half..step];
            for start in (0..CFFT_SIZE).step_by(step) {
                for k in (0..half).step_by(8) {
                    let a = start + k;
                    let b = a + half;
                    // SAFETY: `half` is a multiple of 8, `step` divides
                    // `CFFT_SIZE`, and `wr`/`wi` hold `half` floats.
                    unsafe {
                        let ar = _mm256_loadu_ps(buf.re.as_ptr().add(a));
                        let ai = _mm256_loadu_ps(buf.im.as_ptr().add(a));
                        let br = _mm256_loadu_ps(buf.re.as_ptr().add(b));
                        let bi = _mm256_loadu_ps(buf.im.as_ptr().add(b));
                        let cr = _mm256_loadu_ps(wr.as_ptr().add(k));
                        let ci = _mm256_loadu_ps(wi.as_ptr().add(k));
                        let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                        let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
                        _mm256_storeu_ps(buf.re.as_mut_ptr().add(a), _mm256_add_ps(ar, tr));
                        _mm256_storeu_ps(buf.im.as_mut_ptr().add(a), _mm256_add_ps(ai, ti));
                        _mm256_storeu_ps(buf.re.as_mut_ptr().add(b), _mm256_sub_ps(ar, tr));
                        _mm256_storeu_ps(buf.im.as_mut_ptr().add(b), _mm256_sub_ps(ai, ti));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn r2c_unpack_avx2_fma(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
        dst.re[0] = src.re[0] + src.im[0];
        dst.im[0] = 0.0;
        dst.re[CFFT_HALF] = src.re[CFFT_HALF];
        dst.im[CFFT_HALF] = -src.im[CFFT_HALF];

        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let half = _mm256_set1_ps(0.5);
        let mut k = 1usize;
        while k + 8 <= CFFT_HALF {
            let nk_lo = CFFT_SIZE - k - 7;
            // SAFETY: `1 <= k <= CFFT_HALF - 8` implies `k + 8 <= 512` and
            // `513 <= nk_lo`, `nk_lo + 8 <= 1024 == CFFT_SIZE`.
            unsafe {
                let ar = _mm256_loadu_ps(src.re.as_ptr().add(k));
                let ai = _mm256_loadu_ps(src.im.as_ptr().add(k));
                let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(src.re.as_ptr().add(nk_lo)), rev);
                let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(src.im.as_ptr().add(nk_lo)), rev);
                let er = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
                let ei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
                let dr = _mm256_mul_ps(half, _mm256_sub_ps(ar, br));
                let di = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));
                let tr = _mm256_loadu_ps(plan.r2c_re.as_ptr().add(k));
                let ti = _mm256_loadu_ps(plan.r2c_im.as_ptr().add(k));
                let pr = _mm256_fmsub_ps(tr, dr, _mm256_mul_ps(ti, di));
                let pi = _mm256_fmadd_ps(tr, di, _mm256_mul_ps(ti, dr));
                _mm256_storeu_ps(dst.re.as_mut_ptr().add(k), _mm256_add_ps(er, pr));
                _mm256_storeu_ps(dst.im.as_mut_ptr().add(k), _mm256_add_ps(ei, pi));
                _mm256_storeu_ps(
                    dst.re.as_mut_ptr().add(nk_lo),
                    _mm256_permutevar8x32_ps(_mm256_sub_ps(er, pr), rev),
                );
                _mm256_storeu_ps(
                    dst.im.as_mut_ptr().add(nk_lo),
                    _mm256_permutevar8x32_ps(_mm256_sub_ps(pi, ei), rev),
                );
            }
            k += 8;
        }
        while k < CFFT_HALF {
            let nk = CFFT_SIZE - k;
            let (ar, ai) = (src.re[k], src.im[k]);
            let (br, bi) = (src.re[nk], src.im[nk]);
            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let dr = 0.5 * (ar - br);
            let di = 0.5 * (ai + bi);
            let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
            let pr = tr * dr - ti * di;
            let pi = tr * di + ti * dr;
            dst.re[k] = er + pr;
            dst.im[k] = ei + pi;
            dst.re[nk] = er - pr;
            dst.im[nk] = pi - ei;
            k += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn c2r_pack_avx2_fma(buf: &mut Spectrum, plan: &FftPlan) {
        buf.im[0] = buf.re[0];
        buf.re[CFFT_HALF] *= 2.0;
        buf.im[CFFT_HALF] *= -2.0;

        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let mut k = 1usize;
        while k + 8 <= CFFT_HALF {
            let nk_lo = CFFT_SIZE - k - 7;
            // SAFETY: `[k..k+8)` and `[nk_lo..nk_lo+8)` are disjoint and within `CFFT_SIZE`.
            unsafe {
                let ar = _mm256_loadu_ps(buf.re.as_ptr().add(k));
                let ai = _mm256_loadu_ps(buf.im.as_ptr().add(k));
                let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(buf.re.as_ptr().add(nk_lo)), rev);
                let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(buf.im.as_ptr().add(nk_lo)), rev);
                let er = _mm256_add_ps(ar, br);
                let ei = _mm256_sub_ps(ai, bi);
                let dr = _mm256_sub_ps(ar, br);
                let di = _mm256_add_ps(ai, bi);
                let tr = _mm256_loadu_ps(plan.r2c_re.as_ptr().add(k));
                let ti = _mm256_loadu_ps(plan.r2c_im.as_ptr().add(k));
                let pr = _mm256_fmadd_ps(tr, dr, _mm256_mul_ps(ti, di));
                let pi = _mm256_fmsub_ps(tr, di, _mm256_mul_ps(ti, dr));
                _mm256_storeu_ps(buf.re.as_mut_ptr().add(k), _mm256_add_ps(er, pr));
                _mm256_storeu_ps(buf.im.as_mut_ptr().add(k), _mm256_add_ps(ei, pi));
                _mm256_storeu_ps(
                    buf.re.as_mut_ptr().add(nk_lo),
                    _mm256_permutevar8x32_ps(_mm256_sub_ps(er, pr), rev),
                );
                _mm256_storeu_ps(
                    buf.im.as_mut_ptr().add(nk_lo),
                    _mm256_permutevar8x32_ps(_mm256_sub_ps(pi, ei), rev),
                );
            }
            k += 8;
        }
        while k < CFFT_HALF {
            let nk = CFFT_SIZE - k;
            let (ar, ai) = (buf.re[k], buf.im[k]);
            let (br, bi) = (buf.re[nk], buf.im[nk]);
            let er = ar + br;
            let ei = ai - bi;
            let dr = ar - br;
            let di = ai + bi;
            let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
            let pr = tr * dr + ti * di;
            let pi = tr * di - ti * dr;
            buf.re[k] = er + pr;
            buf.im[k] = ei + pi;
            buf.re[nk] = er - pr;
            buf.im[nk] = pi - ei;
            k += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft1024_roundtrip_and_skip_stage0_packing_match() {
        let plan = fft_plan();
        let orig_re: [f32; CFFT_SIZE] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let orig_im: [f32; CFFT_SIZE] =
            std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);
        let inv_cfft = 1.0 / (CFFT_SIZE as f32);

        let mut buf = Box::new(Spectrum {
            re: orig_re,
            im: orig_im,
        });
        bit_reverse_swap(&mut buf, plan);
        fft1024::<false, false>(&mut buf, plan);
        bit_reverse_swap(&mut buf, plan);
        fft1024::<true, false>(&mut buf, plan);
        for i in 0..CFFT_SIZE {
            let err_re = (buf.re[i] * inv_cfft - orig_re[i]).abs();
            let err_im = (buf.im[i] * inv_cfft - orig_im[i]).abs();
            assert!(
                err_re < 1e-4 && err_im < 1e-4,
                "fft1024 roundtrip mismatch at {i}: {err_re}, {err_im}"
            );
        }

        // Verify `pack_zero_padded_input` + `SKIP_STAGE0 = true` equals explicit zero-padded stage 0.
        let samples: [f32; super::super::BLOCK_SIZE] =
            std::array::from_fn(|i| ((i * 23) as f32 * 0.013).sin());
        let mut fast = Box::new(Spectrum::ZERO);
        pack_zero_padded_input(&samples, &mut fast, plan);
        fft1024::<false, true>(&mut fast, plan);

        let mut full = Box::new(Spectrum::ZERO);
        for j in 0..CFFT_HALF {
            full.re[j] = samples[2 * j];
            full.im[j] = samples[2 * j + 1];
        }
        bit_reverse_swap(&mut full, plan);
        fft1024::<false, false>(&mut full, plan);

        assert_eq!(fast.re, full.re);
        assert_eq!(fast.im, full.im);
    }

    #[test]
    fn dsp_simd_flag_is_strictly_opt_in() {
        for off in [None, Some(""), Some("0"), Some("true"), Some("on")] {
            assert!(!DspKernels::select(off).uses_avx2_fma(), "{off:?}");
        }
        #[cfg(target_arch = "x86_64")]
        {
            let expected = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            assert_eq!(DspKernels::select(Some("1")).uses_avx2_fma(), expected);
            assert_eq!(DspKernels::select(Some(" 1 ")).uses_avx2_fma(), expected);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fft1024_r2c_c2r_avx2_fma_matches_scalar() {
        let fast = DspKernels::select(Some("1"));
        if !fast.uses_avx2_fma() {
            return;
        }
        let scalar = DspKernels::select(Some("0"));
        let plan = fft_plan();

        let re: [f32; CFFT_SIZE] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let im: [f32; CFFT_SIZE] = std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);

        // Complex forward & inverse FFT (both SKIP_STAGE0 = false and true).
        let mut s_buf = Box::new(Spectrum { re, im });
        let mut f_buf = s_buf.clone();
        bit_reverse_swap(&mut s_buf, plan);
        bit_reverse_swap(&mut f_buf, plan);
        fft1024_with::<false, false>(&mut s_buf, plan, scalar);
        fft1024_with::<false, false>(&mut f_buf, plan, fast);
        for i in 0..CFFT_SIZE {
            assert!((s_buf.re[i] - f_buf.re[i]).abs() < 1e-4, "fwd re[{i}]");
            assert!((s_buf.im[i] - f_buf.im[i]).abs() < 1e-4, "fwd im[{i}]");
        }

        // r2c_unpack equivalence.
        let mut s_spec = Box::new(Spectrum::ZERO);
        let mut f_spec = Box::new(Spectrum::ZERO);
        r2c_unpack_with(&s_buf, &mut s_spec, plan, scalar);
        r2c_unpack_with(&f_buf, &mut f_spec, plan, fast);
        for i in 0..CFFT_SIZE {
            assert!((s_spec.re[i] - f_spec.re[i]).abs() < 1e-4, "r2c re[{i}]");
            assert!((s_spec.im[i] - f_spec.im[i]).abs() < 1e-4, "r2c im[{i}]");
        }

        // c2r_pack + inverse FFT equivalence.
        c2r_pack_with(&mut s_spec, plan, scalar);
        c2r_pack_with(&mut f_spec, plan, fast);
        for i in 0..CFFT_SIZE {
            assert!((s_spec.re[i] - f_spec.re[i]).abs() < 2e-4, "c2r re[{i}]");
            assert!((s_spec.im[i] - f_spec.im[i]).abs() < 2e-4, "c2r im[{i}]");
        }
        bit_reverse_swap(&mut s_spec, plan);
        bit_reverse_swap(&mut f_spec, plan);
        fft1024_with::<true, false>(&mut s_spec, plan, scalar);
        fft1024_with::<true, false>(&mut f_spec, plan, fast);
        for i in 0..CFFT_SIZE {
            assert!((s_spec.re[i] - f_spec.re[i]).abs() < 1e-2, "inv re[{i}]");
            assert!((s_spec.im[i] - f_spec.im[i]).abs() < 1e-2, "inv im[{i}]");
        }

        // Zero-padded real forward FFT (SKIP_STAGE0 = true).
        let samples: [f32; super::super::BLOCK_SIZE] =
            std::array::from_fn(|i| ((i * 23) as f32 * 0.013).sin());
        let mut s_real = Box::new(Spectrum::ZERO);
        let mut f_real = Box::new(Spectrum::ZERO);
        pack_zero_padded_input(&samples, &mut s_real, plan);
        pack_zero_padded_input(&samples, &mut f_real, plan);
        fft1024_with::<false, true>(&mut s_real, plan, scalar);
        fft1024_with::<false, true>(&mut f_real, plan, fast);
        for i in 0..CFFT_SIZE {
            assert!((s_real.re[i] - f_real.re[i]).abs() < 1e-4, "skip0 re[{i}]");
            assert!((s_real.im[i] - f_real.im[i]).abs() < 1e-4, "skip0 im[{i}]");
        }
    }
}
