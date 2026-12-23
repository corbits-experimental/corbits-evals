//! Pure Sans-I/O ISO-8601 UTC/offset timestamp parsing and formatting (WASM-clean, zero OS clock).

use thiserror::Error;

/// Errors returned when parsing an ISO-8601 timestamp string.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TimeError {
    #[error("invalid ISO-8601 timestamp: {0}")]
    InvalidIso8601(String),
}

const MS_PER_SECOND: i64 = 1_000;
const SECONDS_PER_MINUTE: i64 = 60;
const SECONDS_PER_HOUR: i64 = 3_600;
const SECONDS_PER_DAY: i64 = 86_400;

/// Parses an ISO-8601 timestamp (e.g. `2026-06-15T12:30:00Z` or `2026-06-15T08:30:00-04:00`)
/// into Unix epoch milliseconds.
///
/// # Errors
/// Returns [`TimeError::InvalidIso8601`] if the format or calendar date is invalid.
pub fn parse_iso8601_ms(input: &str) -> Result<i64, TimeError> {
    let trimmed = input.trim();
    let (date_part, rest) = trimmed
        .split_once('T')
        .or_else(|| trimmed.split_once('t'))
        .or_else(|| trimmed.split_once(' '))
        .ok_or_else(|| TimeError::InvalidIso8601(input.to_owned()))?;

    let (year, month, day) = parse_date(date_part, input)?;
    let (time_core, offset_secs) = split_timezone(rest, input)?;
    let (hour, minute, second, millis) = parse_time(time_core, input)?;

    let days = days_from_civil(year, month, day);
    let local_secs = days
        .checked_mul(SECONDS_PER_DAY)
        .and_then(|s| s.checked_add(i64::from(hour) * SECONDS_PER_HOUR))
        .and_then(|s| s.checked_add(i64::from(minute) * SECONDS_PER_MINUTE))
        .and_then(|s| s.checked_add(i64::from(second)))
        .ok_or_else(|| TimeError::InvalidIso8601(input.to_owned()))?;
    let utc_secs = local_secs
        .checked_sub(offset_secs)
        .ok_or_else(|| TimeError::InvalidIso8601(input.to_owned()))?;
    utc_secs
        .checked_mul(MS_PER_SECOND)
        .and_then(|ms| ms.checked_add(i64::from(millis)))
        .ok_or_else(|| TimeError::InvalidIso8601(input.to_owned()))
}

/// Formats Unix epoch milliseconds as canonical UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
#[must_use]
pub fn format_iso8601_utc(unix_ms: i64) -> String {
    let total_secs = unix_ms.div_euclid(MS_PER_SECOND);
    let days = total_secs.div_euclid(SECONDS_PER_DAY);
    let sec_of_day = total_secs.rem_euclid(SECONDS_PER_DAY);
    let hour = sec_of_day / SECONDS_PER_HOUR;
    let minute = (sec_of_day % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE;
    let second = sec_of_day % SECONDS_PER_MINUTE;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn parse_date(date_part: &str, raw: &str) -> Result<(i64, u32, u32), TimeError> {
    let mut parts = date_part.split('-');
    let year: i64 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
    let month: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
    let day: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
    if parts.next().is_some() || !(1..=12).contains(&month) {
        return Err(TimeError::InvalidIso8601(raw.to_owned()));
    }
    let max_day = days_in_month(year, month);
    if day < 1 || day > max_day {
        return Err(TimeError::InvalidIso8601(raw.to_owned()));
    }
    Ok((year, month, day))
}

fn split_timezone<'a>(rest: &'a str, raw: &str) -> Result<(&'a str, i64), TimeError> {
    if let Some(core) = rest.strip_suffix('Z').or_else(|| rest.strip_suffix('z')) {
        return Ok((core, 0));
    }
    if let Some(pos) = rest.rfind(['+', '-']) {
        let core = rest
            .get(..pos)
            .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
        let tz = rest
            .get(pos..)
            .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
        let offset = parse_tz_offset(tz, raw)?;
        return Ok((core, offset));
    }
    Err(TimeError::InvalidIso8601(raw.to_owned()))
}

fn parse_tz_offset(tz: &str, raw: &str) -> Result<i64, TimeError> {
    let (sign, body) = if let Some(rest) = tz.strip_prefix('+') {
        (1_i64, rest)
    } else if let Some(rest) = tz.strip_prefix('-') {
        (-1_i64, rest)
    } else {
        return Err(TimeError::InvalidIso8601(raw.to_owned()));
    };
    let (h_str, m_str) = body
        .split_once(':')
        .or_else(|| {
            if body.len() == 4 {
                body.split_at_checked(2)
            } else {
                None
            }
        })
        .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
    let hours: i64 = h_str
        .parse()
        .map_err(|_| TimeError::InvalidIso8601(raw.to_owned()))?;
    let minutes: i64 = m_str
        .parse()
        .map_err(|_| TimeError::InvalidIso8601(raw.to_owned()))?;
    if !(0..=23).contains(&hours) || !(0..=59).contains(&minutes) {
        return Err(TimeError::InvalidIso8601(raw.to_owned()));
    }
    Ok(sign * (hours * SECONDS_PER_HOUR + minutes * SECONDS_PER_MINUTE))
}

fn parse_time(core: &str, raw: &str) -> Result<(u32, u32, u32, u32), TimeError> {
    let (hms, frac) = match core.split_once('.') {
        Some((left, right)) => (left, Some(right)),
        None => (core, None),
    };
    let mut parts = hms.split(':');
    let hour: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
    let minute: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
    let second: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| TimeError::InvalidIso8601(raw.to_owned()))?;
    if parts.next().is_some() || hour > 23 || minute > 59 || second > 59 {
        return Err(TimeError::InvalidIso8601(raw.to_owned()));
    }

    let millis = match frac {
        None => 0,
        Some(digits) if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) => {
            return Err(TimeError::InvalidIso8601(raw.to_owned()));
        }
        Some(digits) => {
            let mut scaled = String::with_capacity(3);
            for ch in digits.chars().take(3) {
                scaled.push(ch);
            }
            while scaled.len() < 3 {
                scaled.push('0');
            }
            scaled
                .parse::<u32>()
                .map_err(|_| TimeError::InvalidIso8601(raw.to_owned()))?
        }
    };
    Ok((hour, minute, second, millis))
}

const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
const fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let m = month as i64;
    let d = day as i64;
    let y = if m <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Howard Hinnant's days-to-civil algorithm (inverse of [`days_from_civil`]).
const fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = if m <= 2 { y + 1 } else { y };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    (year, m as u32, d as u32)
}
