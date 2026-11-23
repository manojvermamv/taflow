use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Bars between the features a prediction uses and the price it forecasts.
const OFFSET: usize = 5;
const NUM_INPUTS: usize = 6;
const LAYERS: [usize; 3] = [8, 4, 1];
const LEARNING_RATE: f64 = 0.0025;
const LEARNING_RATE_DECAY: f64 = 0.000015;
const MAX_GRADIENT: f64 = 5.0;
const ERROR_K: f64 = 0.7;
const SEED: f64 = 42.0;
const HUBER_DELTA: f64 = 0.7;

/// Rolling window that is NaN until it holds `n` values (all inputs are finite).
#[derive(Debug, Clone)]
struct Window {
    buf: RingBuffer<f64>,
}

impl Window {
    fn new(n: usize) -> Self {
        Self { buf: RingBuffer::new(n) }
    }

    fn push(&mut self, x: f64) {
        self.buf.push(x);
    }

    /// Mean of the window, summed oldest to newest.
    fn sma(&self) -> f64 {
        if !self.buf.is_full() {
            return f64::NAN;
        }
        self.buf.iter().fold(0.0, |a, v| a + v) / self.buf.len() as f64
    }

    /// Linear weights 1 (oldest) .. n (newest).
    fn wma(&self) -> f64 {
        if !self.buf.is_full() {
            return f64::NAN;
        }
        let (mut s, mut d) = (0.0, 0.0);
        for (k, v) in self.buf.iter().enumerate() {
            s += v * (k + 1) as f64;
            d += (k + 1) as f64;
        }
        s / d
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Exponential smoothing seeded with the mean of the first `n` values.
#[derive(Debug, Clone)]
struct SeededSmooth {
    n: usize,
    alpha: f64,
    seen: usize,
    seen_sum: f64,
    prev: f64,
}

impl SeededSmooth {
    fn new(n: usize, alpha: f64) -> Self {
        Self { n, alpha, seen: 0, seen_sum: 0.0, prev: f64::NAN }
    }

    fn update(&mut self, v: f64) -> f64 {
        if self.prev.is_finite() {
            self.prev = self.alpha * v + (1.0 - self.alpha) * self.prev;
            return self.prev;
        }
        self.seen += 1;
        self.seen_sum += v;
        if self.seen == self.n {
            self.prev = self.seen_sum / self.n as f64;
            return self.prev;
        }
        f64::NAN
    }

    fn reset(&mut self) {
        *self = Self::new(self.n, self.alpha);
    }
}

/// Maps a value into `[-1, 1]`: tanh (inputs) or a scaled sigmoid (network layers).
fn compress(x: f64, use_tanh: bool) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x >= 20.0 {
        return 1.0;
    }
    if x <= -20.0 {
        return -1.0;
    }
    if use_tanh {
        let ex = x.exp();
        let emx = (-x).exp();
        return (ex - emx) / (ex + emx);
    }
    let sigmoid = 1.0 / (1.0 + (-x).exp());
    2.0 * sigmoid - 1.0
}

/// Inverse of the tanh branch of [`compress`].
fn expand(y: f64) -> f64 {
    if !y.is_finite() {
        return f64::NAN;
    }
    let safe = y.clamp(-0.9999, 0.9999);
    0.5 * ((1.0 + safe) / (1.0 - safe)).ln()
}

/// Log return from `reference` to `price`.
fn transform(reference: f64, price: f64) -> f64 {
    if !price.is_finite() || !reference.is_finite() || reference <= 0.0 {
        return f64::NAN;
    }
    let ratio = price / reference;
    if ratio <= 0.0 { f64::NAN } else { ratio.ln() }
}

fn detransform(reference: f64, ret: f64) -> f64 {
    if !reference.is_finite() || !ret.is_finite() || reference <= 0.0 {
        return f64::NAN;
    }
    reference * ret.clamp(-5.0, 5.0).exp()
}

fn ratio(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() && b != 0.0 { a / b } else { f64::NAN }
}

fn clamp_grad(g: f64) -> f64 {
    (-MAX_GRADIENT).max(g.min(MAX_GRADIENT))
}

/// Weights `w[layer][row][col]` and biases `b[layer][col]` of the 6-8-4-1 network.
#[derive(Debug, Clone)]
struct Network {
    w: Vec<Vec<Vec<f64>>>,
    b: Vec<Vec<f64>>,
}

impl Network {
    /// Deterministic Xavier-style initialisation from the fixed seed.
    fn new() -> Self {
        let mut w = Vec::new();
        let mut b = Vec::new();
        for (i, &out) in LAYERS.iter().enumerate() {
            let inp = if i == 0 { NUM_INPUTS } else { LAYERS[i - 1] };
            let limit = (1.0 / (inp + out) as f64).sqrt();
            let mut lw = vec![vec![0.0; out]; inp];
            for (r, row) in lw.iter_mut().enumerate() {
                for (c, x) in row.iter_mut().enumerate() {
                    let scale = if c == out - 1 { 0.1 } else { 1.0 };
                    *x = scale * limit * ((r + 1) as f64 * 13.37 + (c + 1) as f64 * 42.42 + SEED).sin();
                }
            }
            let lb = (0..out)
                .map(|c| if c == out - 1 { 0.01 } else { limit * ((c + 1) as f64 * 42.42 + SEED).sin() })
                .collect();
            w.push(lw);
            b.push(lb);
        }
        Self { w, b }
    }

    /// Returns the activations of every layer, the inputs first.
    fn forward(&self, inputs: &[f64; NUM_INPUTS]) -> Vec<Vec<f64>> {
        let mut acts = vec![inputs.to_vec()];
        for (lw, lb) in self.w.iter().zip(&self.b) {
            let current = acts.last().expect("inputs are present");
            let next = (0..lb.len())
                .map(|c| {
                    let mut sum = 0.0;
                    for (r, a) in current.iter().enumerate() {
                        sum += a * lw[r][c];
                    }
                    compress(sum + lb[c], false)
                })
                .collect();
            acts.push(next);
        }
        acts
    }

    /// One gradient step with the smoothed output error `err`.
    fn train(&mut self, acts: &[Vec<f64>], err: f64, lr: f64) {
        let n = LAYERS.len();
        let mut deltas: Vec<Vec<f64>> = vec![Vec::new(); n];
        deltas[n - 1] = vec![err];
        for layer in (0..n - 1).rev() {
            let next_w = &self.w[layer + 1];
            let a = &acts[layer + 1];
            let delta_sum = deltas[layer + 1].iter().fold(0.0, |s, d| s + d);
            deltas[layer] = (0..next_w.len()).map(|i| next_w[i][0] * delta_sum * (1.0 - a[i] * a[i])).collect();
        }
        for layer in 0..n {
            let d = &deltas[layer];
            for (r, row) in self.w[layer].iter_mut().enumerate() {
                let a = acts[layer][r];
                for (c, x) in row.iter_mut().enumerate() {
                    let dv = d.get(c).copied().unwrap_or(0.0);
                    *x -= lr * clamp_grad(a * dv);
                }
            }
            for (j, x) in self.b[layer].iter_mut().enumerate() {
                let dv = d.get(j).copied().unwrap_or(0.0);
                *x -= lr * clamp_grad(dv);
            }
        }
    }
}

/// Multilayer Perceptron Predictor (MLP).
///
/// A small 6-8-4-1 neural network trained bar by bar. Its six inputs, each squashed by
/// `tanh`, are: `HMA(close, 20) / SMA(HMA, 100) - 1`, `RSI(14) / 100`,
/// `ATR(14) / SMA(ATR, 14)`, `close / SMA(close, 20)`, the 10-bar momentum divided by the
/// close, and `EMA(close, 5) / EMA(close, 20) - 1`. The hidden and output layers use a
/// scaled sigmoid (`2 / (1 + e^-x) - 1`). The weights start from a fixed deterministic
/// initialisation (no randomness), and each bar takes one gradient step (Huber loss with
/// delta 0.7, error smoothed with factor 0.7, gradients clipped to ±5, learning rate
/// `0.0025 / (1 + 0.000015 * (bar + 5))`). The training target is fixed: the squashed log
/// return from bar 1 to bar 6, as in the original.
///
/// Output on bar `t`: `close[t] * exp(r)`, where `r` is the network output mapped back
/// from `[-1, 1]` (the inverse of `tanh`, then clamped to ±5): the forecast of the price 5
/// bars later, made from the features of bar `t` only. (The original draws it on bar `t`
/// as well.) The HMA uses `WMA(2 * WMA(10) - WMA(20), 4)`; RSI and ATR use Wilder smoothing
/// seeded with a simple mean (ATR's first true range is `high - low`); the EMAs are seeded
/// with a simple mean.
///
/// Warm-up: NaN until every input exists (about 122 bars: the 100-bar SMA of the 20-bar
/// HMA). The target needs bar 6, which always arrives before the first input vector.
///
/// A bar whose high, low or close is not finite is skipped (state unchanged). The original
/// also writes a one-off label on the last bar (the same network run with weights from 5
/// bars earlier); that label is not ported.
///
/// Ported from mihakralj/pinescript (MIT), indicator `mlp`.
///
/// Streaming: O(1) per update apart from fixed window scans of up to 100 values; fixed
/// memory.
#[derive(Debug, Clone)]
pub struct MultilayerPerceptronPredictor {
    count: usize,
    prev_close: f64,
    close10: Window,
    close20: Window,
    close11: RingBuffer<f64>,
    raw4: Window,
    hma100: Window,
    gain: SeededSmooth,
    loss: SeededSmooth,
    atr: SeededSmooth,
    atr14: Window,
    ema5: SeededSmooth,
    ema20: SeededSmooth,
    first_close: f64,
    net: Option<Network>,
    acts: Vec<Vec<f64>>,
    predicted: f64,
    actual: f64,
    smooth_err: f64,
    value: f64,
}

/// Short name for [`MultilayerPerceptronPredictor`].
pub type MLP = MultilayerPerceptronPredictor;

impl Default for MultilayerPerceptronPredictor {
    fn default() -> Self {
        Self {
            count: 0,
            prev_close: f64::NAN,
            close10: Window::new(10),
            close20: Window::new(20),
            close11: RingBuffer::new(11),
            raw4: Window::new(4),
            hma100: Window::new(100),
            gain: SeededSmooth::new(14, 1.0 / 14.0),
            loss: SeededSmooth::new(14, 1.0 / 14.0),
            atr: SeededSmooth::new(14, 1.0 / 14.0),
            atr14: Window::new(14),
            ema5: SeededSmooth::new(5, 2.0 / 6.0),
            ema20: SeededSmooth::new(20, 2.0 / 21.0),
            first_close: f64::NAN,
            net: None,
            acts: Vec::new(),
            predicted: f64::NAN,
            actual: f64::NAN,
            smooth_err: 0.0,
            value: f64::NAN,
        }
    }
}

impl MultilayerPerceptronPredictor {
    /// Creates the indicator. It has no parameters (every setting is fixed), so this never
    /// fails; it exists for symmetry with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self::default())
    }

    /// Current forecast (NaN during warm-up).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar with a non-finite high, low or close gives
    /// NaN at that position and does not change the state.
    ///
    /// # Errors
    /// None (see [`Self::new_checked`]).
    pub fn compute_bars(bars: &[Bar]) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked()?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    ind.value
                } else {
                    f64::NAN
                }
            })
            .collect())
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }

    /// Updates every feature with one bar and returns the six squashed inputs.
    fn features(&mut self, bar: &Bar) -> [f64; NUM_INPUTS] {
        let close = bar.close;
        self.close10.push(close);
        self.close20.push(close);
        self.close11.push(close);

        // HMA(20) = WMA(2 * WMA(10) - WMA(20), 4), and its 100-bar SMA.
        let (fast, slow) = (self.close10.wma(), self.close20.wma());
        let mut hma = f64::NAN;
        if fast.is_finite() && slow.is_finite() {
            self.raw4.push(2.0 * fast - slow);
            hma = self.raw4.wma();
            if hma.is_finite() {
                self.hma100.push(hma);
            }
        }
        let hma_sma = self.hma100.sma();

        // RSI(14) and ATR(14) with seeded Wilder smoothing.
        let mut rsi = f64::NAN;
        let mut tr = bar.high - bar.low;
        if self.prev_close.is_finite() {
            let d = close - self.prev_close;
            let up = self.gain.update(d.max(0.0));
            let dn = self.loss.update((-d).max(0.0));
            rsi = if dn == 0.0 {
                100.0
            } else if up == 0.0 {
                0.0
            } else {
                100.0 - 100.0 / (1.0 + up / dn)
            };
            tr = tr.max((bar.high - self.prev_close).abs()).max((bar.low - self.prev_close).abs());
        }
        let atr = self.atr.update(tr);
        if atr.is_finite() {
            self.atr14.push(atr);
        }
        let atr_sma = self.atr14.sma();
        let sma20 = self.close20.sma();
        let ema5 = self.ema5.update(close);
        let ema20 = self.ema20.update(close);
        let momentum = if self.close11.is_full() { close - self.close11.oldest().unwrap_or(f64::NAN) } else { f64::NAN };
        self.prev_close = close;

        let less1 = |v: f64| if v.is_finite() { v - 1.0 } else { f64::NAN };
        [
            compress(less1(ratio(hma, hma_sma)), true),
            compress(ratio(rsi, 100.0), true),
            compress(ratio(atr, atr_sma), true),
            compress(ratio(close, sma20), true),
            compress(ratio(momentum, close), true),
            compress(less1(ratio(ema5, ema20)), true),
        ]
    }
}

impl Indicator for MultilayerPerceptronPredictor {
    fn name(&self) -> &str {
        "MLP"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.close10.clear();
        self.close20.clear();
        self.close11.clear();
        self.raw4.clear();
        self.hma100.clear();
        self.atr14.clear();
        for s in [&mut self.gain, &mut self.loss, &mut self.atr, &mut self.ema5, &mut self.ema20] {
            s.reset();
        }
        self.count = 0;
        self.prev_close = f64::NAN;
        self.first_close = f64::NAN;
        self.net = None;
        self.acts.clear();
        self.predicted = f64::NAN;
        self.actual = f64::NAN;
        self.smooth_err = 0.0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for MultilayerPerceptronPredictor {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let t = self.count;
        self.count += 1;
        let inputs = self.features(bar);
        if t == 1 {
            self.first_close = bar.close;
            let net = Network::new();
            self.acts = net.forward(&inputs);
            self.predicted = self.acts[LAYERS.len()][0];
            self.net = Some(net);
        }
        if t == 1 + OFFSET {
            self.actual = compress(transform(self.first_close, bar.close), true);
        }
        let Some(net) = self.net.as_mut() else {
            return;
        };
        if self.predicted.is_finite() && self.actual.is_finite() && !self.acts.is_empty() {
            let lr = LEARNING_RATE / (1.0 + LEARNING_RATE_DECAY * (t + OFFSET) as f64);
            let error = self.predicted - self.actual;
            let grad = if error.abs() <= HUBER_DELTA { error } else { HUBER_DELTA * error.signum() };
            self.smooth_err = ERROR_K * grad + (1.0 - ERROR_K) * self.smooth_err;
            net.train(&self.acts, self.smooth_err, lr);
        }
        self.acts = net.forward(&inputs);
        self.predicted = self.acts[LAYERS.len()][0];
        self.value = detransform(bar.close, expand(self.predicted));
    }
}

impl Display for MultilayerPerceptronPredictor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MLP")
    }
}
