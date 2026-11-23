use std::fmt::Display;

use super::common::{check_session, run_bars, SessionClock};
use crate::channels::extra::VwapSession;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult, PriceType};

/// Session Time Weighted Average Price (TWAP).
///
/// The plain mean of the source price (`ohlc4` by default) over the bars of the current
/// session: every bar counts once, whatever its volume. The mean restarts on the first bar
/// of each session.
///
/// Sessions follow [`VwapSession`] from [`Bar::ts`](crate::core::types::Bar::ts), read as
/// UTC seconds. For [`VwapSession::Minutes`] the buckets are counted from the first bar of
/// each UTC day (the session open), not from midnight; weeks start on Monday 00:00 UTC.
/// There is no warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `twap`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct TimeWeightedAveragePrice {
    session: VwapSession,
    source: PriceType,
    clock: SessionClock,
    sum: f64,
    n: usize,
    value: f64,
    count: usize,
}

/// Short name for [`TimeWeightedAveragePrice`].
pub type TWAP = TimeWeightedAveragePrice;

impl TimeWeightedAveragePrice {
    /// Creates the indicator, validating every parameter. `source` is the averaged price
    /// (the source default is [`PriceType::Average`], `ohlc4`; the session default is
    /// [`VwapSession::Day`]).
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if a minute
    /// session is outside 1..=1440.
    pub fn new_checked(session: VwapSession, source: PriceType) -> IndicatorResult<Self> {
        check_session(session)?;
        Ok(Self { session, source, clock: SessionClock::new(session, true), sum: 0.0, n: 0, value: f64::NAN, count: 0 })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// One value per bar. A bar with a non-finite source price gives NaN at that position and
    /// does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], session: VwapSession, source: PriceType) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(session, source)?;
        // Every bar goes to `update_bar`, so a skipped bar still reaches the session clock.
        let [out] = run_bars(&mut ind, bars, |_, _| true, |x, b| {
            x.update_bar(b);
            [if x.source.extract(b).is_finite() { x.value } else { f64::NAN }]
        });
        Ok(out)
    }
}

impl Default for TimeWeightedAveragePrice {
    fn default() -> Self {
        Self::new_checked(VwapSession::Day, PriceType::Average).expect("default parameters are valid")
    }
}

impl Indicator for TimeWeightedAveragePrice {
    fn name(&self) -> &str {
        "TWAP"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.clock.reset();
        self.sum = 0.0;
        self.n = 0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for TimeWeightedAveragePrice {
    fn update_bar(&mut self, bar: &Bar) {
        self.clock.observe(bar.ts);
        let price = self.source.extract(bar);
        if !price.is_finite() {
            return;
        }
        if self.clock.take_new_session() {
            self.sum = 0.0;
            self.n = 0;
        }
        self.sum += price;
        self.n += 1;
        self.value = self.sum / self.n as f64;
        self.count += 1;
    }
}

impl Display for TimeWeightedAveragePrice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TWAP({})", self.session)
    }
}
