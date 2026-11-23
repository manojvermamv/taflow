//! UTC calendar arithmetic for session-based indicators. Times are seconds since
//! 1970-01-01 00:00 UTC, the meaning of [`Bar::ts`](crate::core::types::Bar::ts).

/// Seconds in one day.
pub(crate) const DAY_SECONDS: i64 = 86_400;

/// Day number (days since 1970-01-01) of a UTC timestamp in seconds.
pub(crate) fn day_index(ts: i64) -> i64 {
    ts.div_euclid(DAY_SECONDS)
}

/// Week number of a day number, with weeks starting on Monday (1970-01-01 was a Thursday).
pub(crate) fn week_index(day: i64) -> i64 {
    (day + 3).div_euclid(7)
}

/// `(year, month 1..=12)` of a day number counted from 1970-01-01 (proleptic Gregorian).
pub(crate) fn year_month(day: i64) -> (i64, i64) {
    let z = day + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_basics() {
        assert_eq!(year_month(0), (1970, 1));
        assert_eq!(year_month(day_index(1_700_000_000)), (2023, 11)); // 2023-11-14
        assert_eq!(year_month(day_index(951_782_400)), (2000, 2)); // 2000-02-29
        assert_eq!(year_month(day_index(-1)), (1969, 12));
        // 2023-11-13 was a Monday: a new week starts there, not on the Sunday before.
        let monday = day_index(1_699_833_600);
        assert_eq!(week_index(monday), week_index(monday + 6));
        assert_ne!(week_index(monday), week_index(monday - 1));
    }
}
