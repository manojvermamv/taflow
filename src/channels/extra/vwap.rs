use std::fmt::Display;

use super::common::{check_min, columns};
use crate::core::calendar::{day_index, week_index, year_month, DAY_SECONDS};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult, PriceType};
use crate::core::validate::check_range;

/// When a session VWAP starts a new session. Session boundaries come from
/// [`Bar::ts`](crate::core::types::Bar::ts), read as UTC seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VwapSession {
    /// Every `n` minutes (1..=1440). How the minute buckets are placed differs between the
    /// two VWAP band types; see their docs.
    Minutes(u32),
    /// Every UTC day.
    #[default]
    Day,
    /// Every week, starting on Monday 00:00 UTC.
    Week,
    /// Every calendar month (UTC).
    Month,
    /// Every calendar quarter (UTC).
    Quarter,
    /// Every half year: January and July (UTC).
    HalfYear,
    /// Every calendar year (UTC).
    Year,
    /// Never: one session from the first bar on.
    Never,
}

impl VwapSession {
    fn validate(self) -> IndicatorResult<()> {
        match self {
            Self::Minutes(m) if !(1..=1440).contains(&m) => Err(IndicatorError::InvalidParameter {
                name: "session",
                value: f64::from(m),
                reason: "minutes must be in 1..=1440",
            }),
            _ => Ok(()),
        }
    }
}

impl Display for VwapSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Minutes(m) => write!(f, "{m}m"),
            Self::Day => f.write_str("1D"),
            Self::Week => f.write_str("1W"),
            Self::Month => f.write_str("1M"),
            Self::Quarter => f.write_str("3M"),
            Self::HalfYear => f.write_str("6M"),
            Self::Year => f.write_str("12M"),
            Self::Never => f.write_str("Never"),
        }
    }
}

/// Detects the first bar of each session from UTC seconds; weeks start on Monday 00:00 UTC.
/// Shared with the TWAP in `volume::extra`.
///
/// Every bar's time is seen, including bars the indicator then skips (non-finite price or
/// volume), so session boundaries and minute anchors follow the bar times exactly as in the
/// original. A boundary seen on a skipped bar is kept until the next used bar.
#[derive(Debug, Clone)]
pub(crate) struct SessionClock {
    session: VwapSession,
    /// Minute buckets counted from the first bar of each UTC day (true) or from midnight.
    anchored: bool,
    started: bool,
    prev_key: i64,
    prev_day: i64,
    anchor: i64,
    /// A session boundary was seen and not yet taken.
    pending: bool,
}

impl SessionClock {
    pub(crate) fn new(session: VwapSession, anchored: bool) -> Self {
        Self { session, anchored, started: false, prev_key: 0, prev_day: 0, anchor: 0, pending: false }
    }

    /// Records the time of every bar, used or skipped.
    pub(crate) fn observe(&mut self, ts: u64) {
        if self.is_new(ts) {
            self.pending = true;
        }
    }

    /// True if a session started since the last used bar; clears the flag.
    pub(crate) fn take_new_session(&mut self) -> bool {
        std::mem::take(&mut self.pending)
    }

    /// True when the bar at `ts` starts a new session (always true for the first bar).
    fn is_new(&mut self, ts: u64) -> bool {
        let t = ts as i64;
        let day = day_index(t);
        let new_day = !self.started || day != self.prev_day;
        let new = match self.session {
            VwapSession::Never => !self.started,
            VwapSession::Minutes(m) => {
                let secs = i64::from(m) * 60;
                if self.anchored {
                    if new_day {
                        self.anchor = t;
                    }
                    let bucket = (t - self.anchor).div_euclid(secs);
                    let new = new_day || bucket != self.prev_key;
                    self.prev_key = bucket;
                    new
                } else {
                    let key = day * 10_000 + t.rem_euclid(DAY_SECONDS) / 60 / i64::from(m);
                    let new = !self.started || key != self.prev_key;
                    self.prev_key = key;
                    new
                }
            }
            cal => {
                let (y, m) = year_month(day);
                let key = match cal {
                    VwapSession::Week => week_index(day),
                    VwapSession::Month => y * 12 + m,
                    VwapSession::Quarter => y * 4 + (m - 1) / 3,
                    VwapSession::HalfYear => y * 2 + i64::from(m > 6),
                    VwapSession::Year => y,
                    _ => day,
                };
                let new = !self.started || key != self.prev_key;
                self.prev_key = key;
                new
            }
        };
        self.prev_day = day;
        self.started = true;
        new
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new(self.session, self.anchored);
    }
}

/// Volume sums of one session.
#[derive(Debug, Clone, Default)]
struct VwapSums {
    pv: f64,
    vol: f64,
    pv2: f64,
    /// Bars with positive volume in the session.
    n: usize,
}

impl VwapSums {
    fn update(&mut self, new_session: bool, price: f64, vol: f64) {
        if new_session {
            *self = Self::default();
        }
        if vol > 0.0 {
            if new_session {
                self.pv = price * vol;
                self.vol = vol;
                self.pv2 = price * price * vol;
            } else {
                self.pv += price * vol;
                self.vol += vol;
                self.pv2 += price * price * vol;
            }
            self.n += 1;
        }
    }
}

/// Session VWAP with one and two standard deviation bands (VWAPBANDS).
///
/// The volume-weighted average price of the source (`hlc3` by default) since the session
/// start, with bands `k * multiplier` volume-weighted standard deviations away for `k` = 1
/// and 2: `sd = sqrt(max(0, sum(p^2 v) / sum(v) - vwap^2))`. The deviation is 0 until the
/// session has two bars with positive volume. Bars with zero volume do not enter the sums;
/// while the session has no volume the VWAP is the bar's own price.
///
/// Sessions follow [`VwapSession`] from [`Bar::ts`](crate::core::types::Bar::ts) in UTC
/// seconds. For [`VwapSession::Minutes`] the buckets are counted from the first bar of each
/// UTC day (so they start at the session open, not at midnight). There is no warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vwapbands`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct SessionVwapBands {
    session: VwapSession,
    multiplier: f64,
    source: PriceType,
    clock: SessionClock,
    sums: VwapSums,
    count: usize,
    vwap: f64,
    sd: f64,
}

/// Short name for [`SessionVwapBands`].
pub type VWAPBANDS = SessionVwapBands;

impl SessionVwapBands {
    /// Default standard deviation multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 1.0;

    /// Creates the indicator, validating every parameter. `source` is the averaged price
    /// (the source default is [`PriceType::Typical`], `hlc3`).
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `multiplier` is not finite or below 0.1, or a minute session is outside 1..=1440.
    pub fn new_checked(session: VwapSession, multiplier: f64, source: PriceType) -> IndicatorResult<Self> {
        session.validate()?;
        check_min("multiplier", multiplier, 0.1, "must be finite and >= 0.1")?;
        Ok(Self {
            session,
            multiplier,
            source,
            clock: SessionClock::new(session, true),
            sums: VwapSums::default(),
            count: 0,
            vwap: f64::NAN,
            sd: f64::NAN,
        })
    }

    /// Session VWAP (the main output).
    pub fn value(&self) -> f64 {
        self.vwap
    }

    /// Upper band at one multiplier.
    pub fn upper1(&self) -> f64 {
        self.vwap + self.multiplier * self.sd
    }

    /// Lower band at one multiplier.
    pub fn lower1(&self) -> f64 {
        self.vwap - self.multiplier * self.sd
    }

    /// Upper band at two multipliers.
    pub fn upper2(&self) -> f64 {
        self.vwap + 2.0 * self.multiplier * self.sd
    }

    /// Lower band at two multipliers.
    pub fn lower2(&self) -> f64 {
        self.vwap - 2.0 * self.multiplier * self.sd
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(vwap, upper1, lower1, upper2, lower2)`, one value per bar. A bar with a
    /// non-finite source price or volume gives NaN at that position and does not change the
    /// state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    #[allow(clippy::type_complexity)]
    pub fn compute_bars(
        bars: &[Bar],
        session: VwapSession,
        multiplier: f64,
        source: PriceType,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(session, multiplier, source)?;
        let [v, u1, l1, u2, l2] = columns(bars.iter().map(|b| {
            // Every bar goes to `update_bar`, so a skipped bar still reaches the session clock.
            ind.update_bar(b);
            if ind.usable(b) {
                [ind.vwap, ind.upper1(), ind.lower1(), ind.upper2(), ind.lower2()]
            } else {
                [f64::NAN; 5]
            }
        }));
        Ok((v, u1, l1, u2, l2))
    }

    fn usable(&self, bar: &Bar) -> bool {
        self.source.extract(bar).is_finite() && bar.volume.is_finite()
    }
}

impl Default for SessionVwapBands {
    fn default() -> Self {
        Self::new_checked(VwapSession::Day, Self::DEFAULT_MULTIPLIER, PriceType::Typical)
            .expect("default parameters are valid")
    }
}

impl Indicator for SessionVwapBands {
    fn name(&self) -> &str {
        "VWAPBANDS"
    }

    fn initialized(&self) -> bool {
        self.vwap.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.clock.reset();
        self.sums = VwapSums::default();
        self.count = 0;
        self.vwap = f64::NAN;
        self.sd = f64::NAN;
    }
}

impl BarIndicator for SessionVwapBands {
    fn update_bar(&mut self, bar: &Bar) {
        self.clock.observe(bar.ts);
        if !self.usable(bar) {
            return;
        }
        let price = self.source.extract(bar);
        let new_session = self.clock.take_new_session();
        self.sums.update(new_session, price, bar.volume);
        self.count += 1;
        let s = &self.sums;
        let vwap = if s.vol > 0.0 { s.pv / s.vol } else { price };
        let variance = if s.vol > 0.0 && s.n > 1 { (s.pv2 / s.vol - vwap * vwap).max(0.0) } else { 0.0 };
        if vwap.is_finite() {
            self.vwap = vwap;
            self.sd = variance.sqrt();
        } else {
            self.vwap = f64::NAN;
            self.sd = f64::NAN;
        }
    }
}

impl Display for SessionVwapBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VWAPBANDS({}, {})", self.session, self.multiplier)
    }
}

/// Session VWAP with standard deviation bands (VWAPSD).
///
/// The volume-weighted average price of the source (`hlc3` by default) since the session
/// start, with bands `num_devs` volume-weighted standard deviations away:
/// `sd = sqrt(max(0, sum(p^2 v) / sum(v) - vwap^2))`. Bars with zero volume do not enter the
/// sums; while the session has no volume the VWAP is the bar's own price and the bands
/// collapse onto it.
///
/// Sessions follow [`VwapSession`] from [`Bar::ts`](crate::core::types::Bar::ts) in UTC
/// seconds. For [`VwapSession::Minutes`] the buckets are counted from UTC midnight. There is
/// no warm-up. It differs from [`SessionVwapBands`] in three ways: one band pair, no
/// two-bar minimum for the deviation, and midnight-anchored minute buckets.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vwapsd`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct SessionVwapDeviationBands {
    session: VwapSession,
    num_devs: f64,
    source: PriceType,
    clock: SessionClock,
    sums: VwapSums,
    count: usize,
    vwap: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`SessionVwapDeviationBands`].
pub type VWAPSD = SessionVwapDeviationBands;

impl SessionVwapDeviationBands {
    /// Default number of standard deviations.
    pub const DEFAULT_NUM_DEVS: f64 = 2.0;

    /// Creates the indicator, validating every parameter. `source` is the averaged price
    /// (the source default is [`PriceType::Typical`], `hlc3`).
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `num_devs` is not finite or outside 0.1..=5, or a minute session is outside 1..=1440.
    pub fn new_checked(session: VwapSession, num_devs: f64, source: PriceType) -> IndicatorResult<Self> {
        session.validate()?;
        check_range("num_devs", num_devs, 0.1, 5.0, "must be finite and in 0.1..=5")?;
        Ok(Self {
            session,
            num_devs,
            source,
            clock: SessionClock::new(session, false),
            sums: VwapSums::default(),
            count: 0,
            vwap: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Session VWAP (the main output).
    pub fn value(&self) -> f64 {
        self.vwap
    }

    /// Upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(vwap, upper, lower)`, one value per bar. A bar with a non-finite source price
    /// or volume gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        session: VwapSession,
        num_devs: f64,
        source: PriceType,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(session, num_devs, source)?;
        let [v, u, l] = columns(bars.iter().map(|b| {
            // Every bar goes to `update_bar`, so a skipped bar still reaches the session clock.
            ind.update_bar(b);
            if ind.usable(b) {
                [ind.vwap, ind.upper, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((v, u, l))
    }

    fn usable(&self, bar: &Bar) -> bool {
        self.source.extract(bar).is_finite() && bar.volume.is_finite()
    }
}

impl Default for SessionVwapDeviationBands {
    fn default() -> Self {
        Self::new_checked(VwapSession::Day, Self::DEFAULT_NUM_DEVS, PriceType::Typical)
            .expect("default parameters are valid")
    }
}

impl Indicator for SessionVwapDeviationBands {
    fn name(&self) -> &str {
        "VWAPSD"
    }

    fn initialized(&self) -> bool {
        self.vwap.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.clock.reset();
        self.sums = VwapSums::default();
        self.count = 0;
        self.vwap = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for SessionVwapDeviationBands {
    fn update_bar(&mut self, bar: &Bar) {
        self.clock.observe(bar.ts);
        if !self.usable(bar) {
            return;
        }
        let price = self.source.extract(bar);
        let new_session = self.clock.take_new_session();
        self.sums.update(new_session, price, bar.volume);
        self.count += 1;
        let s = &self.sums;
        let vwap = if s.vol > 0.0 { s.pv / s.vol } else { price };
        let variance = if s.vol > 0.0 { s.pv2 / s.vol - vwap * vwap } else { 0.0 };
        let sd = variance.max(0.0).sqrt();
        if vwap.is_finite() {
            self.vwap = vwap;
            self.upper = vwap + self.num_devs * sd;
            self.lower = vwap - self.num_devs * sd;
        } else {
            self.vwap = f64::NAN;
            self.upper = f64::NAN;
            self.lower = f64::NAN;
        }
    }
}

impl Display for SessionVwapDeviationBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VWAPSD({}, {})", self.session, self.num_devs)
    }
}
