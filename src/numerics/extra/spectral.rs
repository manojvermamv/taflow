//! Fourier and wavelet transforms over a trailing window (all causal).

use std::f64::consts::PI;
use std::fmt::Display;

use super::shared1::{check_int_range, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_range;

/// Checks that the window size is 32, 64 or 128.
fn check_window(window: usize) -> IndicatorResult<()> {
    if matches!(window, 32 | 64 | 128) {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name: "window", value: window as f64, reason: "must be 32, 64 or 128" })
    }
}

/// FFT dominant cycle (FFT): the strongest cycle length, in bars, in the last `window`
/// values.
///
/// The last `window` values (oldest first) are multiplied by a Hann window and put through
/// a radix-2 FFT. The bin with the largest power `re^2 + im^2` among bins
/// `max(1, window / max_period) ..= min(window / 2, window / min_period)` (integer division)
/// wins; its position is refined by a parabola through it and its neighbours (a missing
/// neighbour at the edge of the range counts as equal to the peak), and the output is
/// `window / refined_bin`, clamped to `min_period..=max_period`.
///
/// Warm-up: NaN for the first `window` values (the first value comes with value
/// `window + 1`).
///
/// Ported from mihakralj/pinescript (MIT), indicator `fft`.
///
/// Streaming: O(window log window) per update (a full transform each time); memory
/// O(window).
#[derive(Debug, Clone)]
pub struct FftDominantCycle {
    window: usize,
    min_period: usize,
    max_period: usize,
    min_bin: usize,
    max_bin: usize,
    buf: RingBuffer<f64>,
    hann: Vec<f64>,
    rev: Vec<usize>,
    twiddle: Vec<(Vec<f64>, Vec<f64>)>,
    re: Vec<f64>,
    im: Vec<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`FftDominantCycle`].
pub type FFT = FftDominantCycle;

impl FftDominantCycle {
    /// Default window size.
    pub const DEFAULT_WINDOW: usize = 64;
    /// Default shortest cycle searched.
    pub const DEFAULT_MIN_PERIOD: usize = 4;
    /// Default longest cycle searched.
    pub const DEFAULT_MAX_PERIOD: usize = 32;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `window` is not 32, 64 or 128; `min_period` is outside 2..=64; `max_period` is
    /// outside 4..=64 or above `window / 2`; or `min_period > max_period`.
    pub fn new_checked(window: usize, min_period: usize, max_period: usize) -> IndicatorResult<Self> {
        check_window(window)?;
        check_int_range("min_period", min_period, 2, 64, "must be in 2..=64")?;
        check_int_range("max_period", max_period, 4, 64, "must be in 4..=64")?;
        check_int_range("max_period", max_period, 4, window / 2, "must be <= window / 2")?;
        check_int_range("min_period", min_period, 2, max_period, "must be <= max_period")?;
        let n = window;
        let two_pi_over_n = (2.0 * PI) / n as f64;
        let hann = (0..n).map(|k| 0.5 - 0.5 * (two_pi_over_n * k as f64).cos()).collect();
        let bits = n.trailing_zeros();
        let rev = (0..n).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let mut twiddle = Vec::new();
        let mut size = 2;
        while size <= n {
            let half = size / 2;
            let step = (-2.0 * PI) / size as f64;
            let wr = (0..half).map(|k| (step * k as f64).cos()).collect();
            let wi = (0..half).map(|k| (step * k as f64).sin()).collect();
            twiddle.push((wr, wi));
            size *= 2;
        }
        Ok(Self {
            window,
            min_period,
            max_period,
            min_bin: (n / max_period).max(1),
            max_bin: (n / 2).min(n / min_period),
            buf: RingBuffer::new(n),
            hann,
            rev,
            twiddle,
            re: vec![0.0; n],
            im: vec![0.0; n],
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], window: usize, min_period: usize, max_period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(window, min_period, max_period)?, data))
    }

    fn power(&self, k: usize) -> f64 {
        self.re[k] * self.re[k] + self.im[k] * self.im[k]
    }

    fn step(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        // The transform starts once a full window exists before the current bar too.
        if self.count <= self.window {
            return f64::NAN;
        }
        let n = self.window;
        for (k, v) in self.buf.iter().enumerate() {
            self.re[self.rev[k]] = v * self.hann[k];
            self.im[self.rev[k]] = 0.0;
        }
        let mut size = 2;
        for (wr, wi) in &self.twiddle {
            let half = size / 2;
            let mut start = 0;
            while start < n {
                for k in 0..half {
                    let (i0, i1) = (start + k, start + k + half);
                    let (ur, ui, vr, vi) = (self.re[i0], self.im[i0], self.re[i1], self.im[i1]);
                    let tr = vr * wr[k] - vi * wi[k];
                    let ti = vr * wi[k] + vi * wr[k];
                    self.re[i0] = ur + tr;
                    self.im[i0] = ui + ti;
                    self.re[i1] = ur - tr;
                    self.im[i1] = ui - ti;
                }
                start += size;
            }
            size *= 2;
        }
        let mut best = f64::NAN;
        let mut best_k = self.min_bin;
        for k in self.min_bin..=self.max_bin {
            let mag = self.power(k);
            if !best.is_finite() || mag > best {
                best = mag;
                best_k = k;
            }
        }
        if !best.is_finite() {
            return f64::NAN;
        }
        let a = if best_k > self.min_bin { self.power(best_k - 1) } else { best };
        let c = if best_k < self.max_bin { self.power(best_k + 1) } else { best };
        let denom = a - 2.0 * best + c;
        let shift = if denom.abs() > 0.0 { (0.5 * (a - c)) / denom } else { 0.0 };
        let divisor = best_k as f64 + shift;
        if !divisor.is_finite() || divisor == 0.0 {
            return f64::NAN;
        }
        let period = n as f64 / divisor;
        if !period.is_finite() {
            return f64::NAN;
        }
        period.min(self.max_period as f64).max(self.min_period as f64)
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

impl Default for FftDominantCycle {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_WINDOW, Self::DEFAULT_MIN_PERIOD, Self::DEFAULT_MAX_PERIOD).expect("default parameters are valid")
    }
}

value_common!(FftDominantCycle, "FFT");

impl Display for FftDominantCycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FFT({}, {}, {})", self.window, self.min_period, self.max_period)
    }
}

/// Inverse-FFT low-pass (IFFT): the series rebuilt from only the lowest `harmonics`
/// frequencies of a Hann-windowed transform of the last `window` values.
///
/// The sources transform the window, keep the DC term and bins 1..=harmonics, and sum them
/// back at the current bar. That collapses to a fixed weighted sum of the last `window`
/// values: `sum_n x[t-n] * w(n) * (1 + 2 * sum_{k=1..=harmonics} cos(2 pi k n / window)) / window`,
/// where `w(n) = 0.5 - 0.5 cos(2 pi n / window)` and `n = 0` is the current value. Values
/// before the first input count as 0, so there is a value from the first input on; it is
/// only meaningful once `window` values exist.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ifft`.
///
/// Streaming: O(window) per update; memory O(window).
#[derive(Debug, Clone)]
pub struct InverseFftFilter {
    window: usize,
    harmonics: usize,
    coef: Vec<f64>,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`InverseFftFilter`].
pub type IFFT = InverseFftFilter;

impl InverseFftFilter {
    /// Default window size.
    pub const DEFAULT_WINDOW: usize = 64;
    /// Default number of harmonics kept.
    pub const DEFAULT_HARMONICS: usize = 5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `window` is not 32, 64 or 128, or `harmonics` is outside `1..=min(32, window / 2)`.
    pub fn new_checked(window: usize, harmonics: usize) -> IndicatorResult<Self> {
        check_window(window)?;
        check_int_range("harmonics", harmonics, 1, 32.min(window / 2), "must be in 1..=min(32, window / 2)")?;
        let n = window as f64;
        let two_pi_over_n = (2.0 * PI) / n;
        let coef = (0..window)
            .map(|i| {
                let i = i as f64;
                let w = 0.5 - 0.5 * (two_pi_over_n * i).cos();
                let mut gain = 1.0;
                for k in 1..=harmonics {
                    gain += 2.0 * (two_pi_over_n * k as f64 * i).cos();
                }
                (w * gain) / n
            })
            .collect();
        Ok(Self { window, harmonics, coef, buf: RingBuffer::new(window), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], window: usize, harmonics: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(window, harmonics)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        let mut sum = 0.0;
        for n in 0..self.buf.len() {
            sum += self.buf[n] * self.coef[n];
        }
        sum
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

impl Default for InverseFftFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_WINDOW, Self::DEFAULT_HARMONICS).expect("default parameters are valid")
    }
}

value_common!(InverseFftFilter, "IFFT");

impl Display for InverseFftFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IFFT({}, {})", self.window, self.harmonics)
    }
}

/// Continuous wavelet transform (CWT): the magnitude of the source convolved with a
/// Morlet wavelet at one scale.
///
/// With `h = max(1, round(3 * scale))`, the kernel has `2h + 1` taps,
/// `e^(-t^2 / 2) * (cos(omega t), sin(omega t))` with `t = k / scale` for `k = -h..=h`; tap
/// `k` multiplies the value `h - k` bars back, so the whole kernel lies over the last
/// `2h + 1` values (it is causal, centred `h` bars back). Output:
/// `sqrt(re^2 + im^2) / sqrt(scale)`. Values before the first input count as 0, so there
/// is a value from the first input on; it is only meaningful once `2h + 1` values exist.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cwt`.
///
/// Streaming: O(scale) per update (`2h + 1` taps); memory O(scale).
#[derive(Debug, Clone)]
pub struct ContinuousWaveletTransform {
    scale: f64,
    omega: f64,
    kernel_re: Vec<f64>,
    kernel_im: Vec<f64>,
    norm: f64,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`ContinuousWaveletTransform`].
pub type CWT = ContinuousWaveletTransform;

impl ContinuousWaveletTransform {
    /// Default wavelet scale.
    pub const DEFAULT_SCALE: f64 = 10.0;
    /// Default Morlet central frequency.
    pub const DEFAULT_OMEGA: f64 = 6.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `scale`
    /// is not in 0.5..=200 or `omega` is not in 1..=20 (or either is NaN).
    pub fn new_checked(scale: f64, omega: f64) -> IndicatorResult<Self> {
        check_range("scale", scale, 0.5, 200.0, "must be in 0.5..=200")?;
        check_range("omega", omega, 1.0, 20.0, "must be in 1..=20")?;
        let half = ((3.0 * scale).round() as usize).max(1);
        let taps = 2 * half + 1;
        let inv = 1.0 / scale;
        let (mut kernel_re, mut kernel_im) = (Vec::with_capacity(taps), Vec::with_capacity(taps));
        for j in 0..taps {
            let t = (j as f64 - half as f64) * inv;
            let gauss = (-0.5 * t * t).exp();
            let angle = omega * t;
            kernel_re.push(gauss * angle.cos());
            kernel_im.push(gauss * angle.sin());
        }
        Ok(Self { scale, omega, kernel_re, kernel_im, norm: 1.0 / scale.sqrt(), buf: RingBuffer::new(taps), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], scale: f64, omega: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(scale, omega)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        let taps = self.kernel_re.len();
        let (mut re, mut im) = (0.0, 0.0);
        // Tap j reads the value taps - 1 - j bars back; missing history counts as 0.
        for j in 0..taps {
            let back = taps - 1 - j;
            if back >= self.buf.len() {
                continue;
            }
            let v = self.buf[back];
            if v == 0.0 {
                continue;
            }
            re += v * self.kernel_re[j];
            im += v * self.kernel_im[j];
        }
        (re * re + im * im).sqrt() * self.norm
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

impl Default for ContinuousWaveletTransform {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_SCALE, Self::DEFAULT_OMEGA).expect("default parameters are valid")
    }
}

value_common!(ContinuousWaveletTransform, "CWT");

impl Display for ContinuousWaveletTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CWT({}, {})", self.scale, self.omega)
    }
}

/// Discrete wavelet transform (DWT): a trailing (a trous, stationary) Haar decomposition.
///
/// `c0` is the source. Level `k` (1..=levels) averages the previous level with itself
/// `2^(k-1)` bars back: `c_k = (c_{k-1} + c_{k-1}[2^(k-1)]) / 2`, using the current value
/// while that much history does not exist yet; its detail is `d_k = c_{k-1} - c_k`. Output:
/// the smooth trend `c_levels` when `output = 0`, else the detail `d_output`. There is a
/// value from the first input on; the lookback is `2^levels - 1` bars.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dwt`.
///
/// Streaming: O(levels) per update; memory O(2^levels).
#[derive(Debug, Clone)]
pub struct DiscreteWaveletTransform {
    levels: usize,
    output: usize,
    /// Entry `k - 1` holds the recent values of `c_{k-1}` (the input of level `k`).
    hist: Vec<RingBuffer<f64>>,
    count: usize,
    value: f64,
}

/// Short name for [`DiscreteWaveletTransform`].
pub type DWT = DiscreteWaveletTransform;

impl DiscreteWaveletTransform {
    /// Default number of decomposition levels.
    pub const DEFAULT_LEVELS: usize = 4;
    /// Default output component (0 = the smooth trend).
    pub const DEFAULT_OUTPUT: usize = 0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `levels` is outside 1..=8 or `output` is above `levels`.
    pub fn new_checked(levels: usize, output: usize) -> IndicatorResult<Self> {
        check_int_range("levels", levels, 1, 8, "must be in 1..=8")?;
        check_int_range("output", output, 0, levels, "must be <= levels")?;
        let hist = (1..=levels).map(|k| RingBuffer::new((1 << (k - 1)) + 1)).collect();
        Ok(Self { levels, output, hist, count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], levels: usize, output: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(levels, output)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let mut c = x;
        for (k, hist) in self.hist.iter_mut().enumerate() {
            hist.push(c);
            let back = if hist.is_full() { hist.oldest().unwrap_or(c) } else { c };
            let next = (c + back) * 0.5;
            if k + 1 == self.output {
                return c - next;
            }
            c = next;
        }
        c
    }

    fn clear(&mut self) {
        self.hist.iter_mut().for_each(RingBuffer::clear);
    }
}

impl Default for DiscreteWaveletTransform {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LEVELS, Self::DEFAULT_OUTPUT).expect("default parameters are valid")
    }
}

value_common!(DiscreteWaveletTransform, "DWT");

impl Display for DiscreteWaveletTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DWT({}, {})", self.levels, self.output)
    }
}
