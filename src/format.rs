//! Text rendering for entities.
//!
//! Real numbers are rendered the way C++'s default `std::ostream` renders a `double`, so the
//! output matches the original program byte for byte.

use std::f64::consts::PI;
use std::fmt;

use crate::entity::Entity;

/// Number of significant digits in a rendered real number.
const SIGNIFICANT_DIGITS: usize = 6;

/// Converts an angle from radians to degrees.
const RADIANS_TO_DEGREES: f64 = 180.0 / PI;

/// Renders a real number the way C++'s default `std::ostream` does: `printf("%g")` with six
/// significant digits.
///
/// Trailing zeros are removed. Scientific notation is used when the decimal exponent is below
/// -4 or at least 6, and its exponent has a sign and at least two digits. Infinities render as
/// `inf` and `-inf`, NaN as `nan` (or `-nan` when the sign bit is set), and negative zero as `-0`.
pub fn format_real(value: f64) -> String {
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value.is_nan() {
        return format!("{sign}nan");
    }
    if value.is_infinite() {
        return format!("{sign}inf");
    }
    if value == 0.0 {
        return format!("{sign}0");
    }

    let (digits, exponent) = significant_digits(value.abs());
    let body = if (-4..SIGNIFICANT_DIGITS as i32).contains(&exponent) {
        fixed(&digits, exponent)
    } else {
        scientific(&digits, exponent)
    };
    format!("{sign}{body}")
}

/// Rounds a positive, finite magnitude to [`SIGNIFICANT_DIGITS`] significant digits.
///
/// Returns the six digits and the decimal exponent after rounding, so `9999995.0` gives
/// `("100000", 7)` rather than the exponent from before rounding.
fn significant_digits(magnitude: f64) -> (String, i32) {
    // `{:e}` with five fractional digits is correctly rounded and reports the exponent after
    // rounding, e.g. `9.99999e-5` or `1.00000e6`.
    let text = format!("{:.*e}", SIGNIFICANT_DIGITS - 1, magnitude);
    let (mantissa, exponent) = text
        .split_once('e')
        .expect("`{:e}` output always contains an exponent");
    let digits = mantissa.chars().filter(char::is_ascii_digit).collect();
    let exponent = exponent
        .parse()
        .expect("`{:e}` exponent is always an integer");
    (digits, exponent)
}

/// Formats `d0.d1d2...d5 * 10^exponent` in fixed notation, for exponents from -4 to 5.
fn fixed(digits: &str, exponent: i32) -> String {
    let (integer, fraction) = if exponent >= 0 {
        let split = exponent as usize + 1;
        (&digits[..split], digits[split..].to_string())
    } else {
        let leading_zeros = "0".repeat((-exponent - 1) as usize);
        ("0", format!("{leading_zeros}{digits}"))
    };
    let fraction = fraction.trim_end_matches('0');
    if fraction.is_empty() {
        integer.to_string()
    } else {
        format!("{integer}.{fraction}")
    }
}

/// Formats `d0.d1d2...d5 * 10^exponent` in scientific notation, e.g. `1.5e-05` or `1e+100`.
fn scientific(digits: &str, exponent: i32) -> String {
    let (lead, rest) = digits.split_at(1);
    let fraction = rest.trim_end_matches('0');
    let mantissa = if fraction.is_empty() {
        lead.to_string()
    } else {
        format!("{lead}.{fraction}")
    };
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

/// Writes an entity as `p<x>,<y>, v<speed>∠<angle>`, with the angle in degrees measured
/// counter-clockwise from the x-axis.
impl fmt::Display for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let speed = (self.v_x * self.v_x + self.v_y * self.v_y).sqrt();
        let angle = self.v_y.atan2(self.v_x) * RADIANS_TO_DEGREES;
        write!(
            f,
            "p{},{}, v{}∠{}",
            format_real(self.x),
            format_real(self.y),
            format_real(speed),
            format_real(angle)
        )
    }
}

/// A list of entities, written in order and separated by two spaces.
pub struct EntityList<'a>(pub &'a [Entity]);

impl fmt::Display for EntityList<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, entity) in self.0.iter().enumerate() {
            if index > 0 {
                f.write_str("  ")?;
            }
            write!(f, "{entity}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn negative_nan() -> f64 {
        f64::from_bits(f64::NAN.to_bits() | (1 << 63))
    }

    #[test]
    fn zero_and_negative_zero() {
        assert_eq!(format_real(0.0), "0");
        assert_eq!(format_real(-0.0), "-0");
    }

    #[test]
    fn integers() {
        assert_eq!(format_real(1.0), "1");
        assert_eq!(format_real(-42.0), "-42");
        assert_eq!(format_real(123456.0), "123456");
        assert_eq!(format_real(-100000.0), "-100000");
        assert_eq!(format_real(1234567.0), "1.23457e+06");
    }

    #[test]
    fn trailing_zeros_are_stripped() {
        assert_eq!(format_real(2.0), "2");
        assert_eq!(format_real(10.0), "10");
        assert_eq!(format_real(1.5), "1.5");
        assert_eq!(format_real(0.5), "0.5");
        assert_eq!(format_real(0.10), "0.1");
        assert_eq!(format_real(100.5), "100.5");
        assert_eq!(format_real(1.5e-3), "0.0015");
        assert_eq!(format_real(1.2e-3), "0.0012");
    }

    #[test]
    fn rounding_to_six_significant_digits() {
        assert_eq!(format_real(1.23456789), "1.23457");
        assert_eq!(format_real(1.2345649), "1.23456");
        assert_eq!(format_real(-1.23456789), "-1.23457");
        assert_eq!(format_real(0.1 + 0.2), "0.3");
        assert_eq!(format_real(2.0 / 3.0), "0.666667");
        assert_eq!(format_real(1.0000004), "1");
        assert_eq!(format_real(99.9999999), "100");
    }

    #[test]
    fn fixed_and_scientific_boundaries() {
        assert_eq!(format_real(0.0001), "0.0001");
        assert_eq!(format_real(0.00001), "1e-05");
        assert_eq!(format_real(-0.00001), "-1e-05");
        assert_eq!(format_real(999999.0), "999999");
        assert_eq!(format_real(1000000.0), "1e+06");
        assert_eq!(format_real(999999.5), "1e+06");
        assert_eq!(format_real(0.000099999999), "0.0001");
    }

    #[test]
    fn three_digit_exponents() {
        assert_eq!(format_real(1e100), "1e+100");
        assert_eq!(format_real(1e-100), "1e-100");
        assert_eq!(format_real(1.5e-300), "1.5e-300");
        assert_eq!(format_real(f64::MAX), "1.79769e+308");
        assert_eq!(format_real(f64::MIN_POSITIVE), "2.22507e-308");
        assert_eq!(format_real(5e-324), "4.94066e-324");
    }

    #[test]
    fn two_digit_exponents_are_padded() {
        assert_eq!(format_real(1e-7), "1e-07");
        assert_eq!(format_real(1e10), "1e+10");
    }

    #[test]
    fn infinities_and_nan() {
        assert_eq!(format_real(f64::INFINITY), "inf");
        assert_eq!(format_real(f64::NEG_INFINITY), "-inf");
        assert_eq!(format_real(f64::NAN), "nan");
        assert_eq!(format_real(negative_nan()), "-nan");
    }

    #[test]
    fn entity_at_rest() {
        let entity = Entity::new(1.0, 1.0, 0.0);
        assert_eq!(entity.to_string(), "p1,0, v0∠0");
    }

    #[test]
    fn entity_moving() {
        let mut entity = Entity::new(1.0, 1.0, 2.0);
        entity.v_x = 3.0;
        entity.v_y = 4.0;
        // Speed is 5 and atan(4 / 3) is about 53.1301 degrees.
        assert_eq!(entity.to_string(), "p1,2, v5∠53.1301");
    }

    #[test]
    fn entity_moving_with_negative_angle() {
        let mut entity = Entity::new(1.0, 1.0, 2.0);
        entity.v_x = 3.0;
        entity.v_y = -4.0;
        assert_eq!(entity.to_string(), "p1,2, v5∠-53.1301");
    }

    #[test]
    fn entity_moving_straight_down() {
        let mut entity = Entity::new(1.0, 0.0, -0.5);
        entity.v_y = -2.0;
        assert_eq!(entity.to_string(), "p0,-0.5, v2∠-90");
    }

    #[test]
    fn entity_list_empty() {
        assert_eq!(EntityList(&[]).to_string(), "");
    }

    #[test]
    fn entity_list_one() {
        let entities = [Entity::new(1.0, 1.0, 0.0)];
        assert_eq!(EntityList(&entities).to_string(), "p1,0, v0∠0");
    }

    #[test]
    fn entity_list_several() {
        let entities = [
            Entity::new(1.0, -1.0, 0.0),
            Entity::new(1.0, 1.0, 0.0),
            Entity::new(2.0, 1.0, 1.0),
        ];
        assert_eq!(
            EntityList(&entities).to_string(),
            "p-1,0, v0∠0  p1,0, v0∠0  p1,1, v0∠0"
        );
    }
}
