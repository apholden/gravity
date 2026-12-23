//! Reading the initial bodies from a TOML scene file.
//!
//! A scene file has one `[[body]]` table per body, and every key is required:
//!
//! ```toml
//! [[body]]
//! mass = 1.0              # kilograms, above zero
//! position = [-0.5, 0.0]  # x and y in metres
//! color = "#E69F00"       # sRGB
//! ```
//!
//! This package has no dependencies, so the reader handles only the part of TOML that a scene
//! needs: comments, `[[body]]` headers, decimal numbers, strings without escapes and one-line
//! arrays of numbers. Anything else is an error, never silently ignored.

use std::fs;
use std::path::Path;

use crate::entity::Entity;

/// The scene file that the binaries read when none is given, relative to the working directory.
pub const DEFAULT_PATH: &str = "scene.toml";

/// A body as a scene file describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    /// The body's initial state, at rest.
    pub entity: Entity,
    /// The body's colour: red, green and blue in sRGB.
    pub color: [u8; 3],
}

/// Reads the bodies in the scene file at `path`, in file order.
///
/// Returns a message that names the file, and the line where there is one, when the file cannot
/// be read or is not a valid scene.
pub fn load(path: impl AsRef<Path>) -> Result<Vec<Body>, String> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)
        .map_err(|error| format!("could not read scene file '{}': {error}", path.display()))?;
    parse(&text).map_err(|message| format!("scene file '{}': {message}", path.display()))
}

/// Parses the text of a scene file into its bodies, in file order.
///
/// Returns a message describing the first problem found. A scene needs at least one body, and no
/// two bodies may share a position, because the force between them would be undefined.
pub fn parse(text: &str) -> Result<Vec<Body>, String> {
    let mut tables: Vec<Table> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        parse_line(line.trim(), number, &mut tables)
            .map_err(|message| format!("line {number}: {message}"))?;
    }
    if tables.is_empty() {
        return Err("there are no [[body]] tables".to_string());
    }

    let mut bodies: Vec<Body> = Vec::with_capacity(tables.len());
    for table in tables {
        let line = table.line;
        let body = table
            .into_body()
            .map_err(|message| format!("line {line}: {message}"))?;
        let (x, y) = (body.entity.x, body.entity.y);
        if bodies.iter().any(|b| b.entity.x == x && b.entity.y == y) {
            return Err(format!(
                "line {line}: another body is already at position [{x}, {y}]"
            ));
        }
        bodies.push(body);
    }
    Ok(bodies)
}

/// A `[[body]]` table whose keys have been read so far.
#[derive(Default)]
struct Table {
    /// The line of the `[[body]]` header.
    line: usize,
    mass: Option<f64>,
    position: Option<(f64, f64)>,
    color: Option<[u8; 3]>,
}

impl Table {
    /// Sets the key named `key`, which must be known and not already set.
    fn set(&mut self, key: &str, value: Value) -> Result<(), String> {
        let duplicate = match key {
            "mass" => self.mass.replace(mass(value)?).is_some(),
            "position" => self.position.replace(position(value)?).is_some(),
            "color" => self.color.replace(color(value)?).is_some(),
            _ => {
                return Err(format!(
                    "unknown key '{key}', expected mass, position or color"
                ))
            }
        };
        if duplicate {
            return Err(format!("{key} is set twice in the same body"));
        }
        Ok(())
    }

    /// Builds the body, which needs every key.
    fn into_body(self) -> Result<Body, String> {
        let missing = |key: &str| format!("this body has no {key}");
        let mass = self.mass.ok_or_else(|| missing("mass"))?;
        let (x, y) = self.position.ok_or_else(|| missing("position"))?;
        let color = self.color.ok_or_else(|| missing("color"))?;
        Ok(Body {
            entity: Entity::new(mass, x, y),
            color,
        })
    }
}

/// A value on the right of an `=`.
enum Value {
    Number(f64),
    Text(String),
    Numbers(Vec<f64>),
}

/// Checks a `mass` value.
fn mass(value: Value) -> Result<f64, String> {
    match value {
        Value::Number(mass) if mass > 0.0 => Ok(mass),
        _ => Err("mass must be a number above zero".to_string()),
    }
}

/// Checks a `position` value.
fn position(value: Value) -> Result<(f64, f64), String> {
    match value {
        Value::Numbers(numbers) => match numbers[..] {
            [x, y] => Some((x, y)),
            _ => None,
        },
        _ => None,
    }
    .ok_or_else(|| "position must be two numbers, such as [0.5, 1.0]".to_string())
}

/// Checks a `color` value.
fn color(value: Value) -> Result<[u8; 3], String> {
    match value {
        Value::Text(text) => parse_hex_color(&text),
        _ => None,
    }
    .ok_or_else(|| "color must be a string of the form \"#RRGGBB\"".to_string())
}

/// Parses `#RRGGBB`.
fn parse_hex_color(text: &str) -> Option<[u8; 3]> {
    let digits = text.strip_prefix('#')?;
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let [_, r, g, b] = u32::from_str_radix(digits, 16).ok()?.to_be_bytes();
    Some([r, g, b])
}

/// Parses one trimmed line: blank, a comment, a `[[body]]` header or a `key = value` pair.
fn parse_line(line: &str, number: usize, tables: &mut Vec<Table>) -> Result<(), String> {
    if is_blank_or_comment(line) {
        return Ok(());
    }
    if line.starts_with('[') {
        let header = line
            .strip_prefix("[[")
            .and_then(|rest| rest.split_once("]]"));
        return match header {
            Some((name, rest)) if name.trim() == "body" && is_blank_or_comment(rest) => {
                tables.push(Table {
                    line: number,
                    ..Table::default()
                });
                Ok(())
            }
            _ => Err("expected [[body]], the only table in a scene".to_string()),
        };
    }

    let (key, rest) = line
        .split_once('=')
        .ok_or_else(|| "expected [[body]] or key = value".to_string())?;
    let key = key.trim();
    let (value, rest) = parse_value(rest.trim_start())?;
    if !is_blank_or_comment(rest) {
        return Err(format!("unexpected text after the value of {key}"));
    }
    tables
        .last_mut()
        .ok_or_else(|| format!("{key} must come after a [[body]] header"))?
        .set(key, value)
}

/// Whether `text` holds nothing but white space and an optional comment.
fn is_blank_or_comment(text: &str) -> bool {
    let text = text.trim_start();
    text.is_empty() || text.starts_with('#')
}

/// Parses the value at the start of `text`, and returns it with the text that follows it.
fn parse_value(text: &str) -> Result<(Value, &str), String> {
    if let Some(quote) = text.chars().next().filter(|c| matches!(c, '"' | '\'')) {
        let (content, rest) = text[1..]
            .split_once(quote)
            .ok_or_else(|| "the string has no closing quote".to_string())?;
        // Only double-quoted strings have escapes, but no valid scene string has a backslash.
        if content.contains('\\') {
            return Err("backslashes are not supported in strings".to_string());
        }
        return Ok((Value::Text(content.to_string()), rest));
    }
    if let Some(items) = text.strip_prefix('[') {
        let (numbers, rest) = parse_numbers(items)?;
        return Ok((Value::Numbers(numbers), rest));
    }
    let (number, rest) = parse_number(text)?;
    Ok((Value::Number(number), rest))
}

/// Parses the rest of an array of numbers, after its `[`. A trailing comma is allowed.
fn parse_numbers(text: &str) -> Result<(Vec<f64>, &str), String> {
    let mut numbers = Vec::new();
    let mut rest = text.trim_start();
    loop {
        if let Some(rest) = rest.strip_prefix(']') {
            return Ok((numbers, rest));
        }
        if is_blank_or_comment(rest) {
            return Err("the array must be closed with ] on the same line".to_string());
        }
        let (number, after) = parse_number(rest)?;
        numbers.push(number);
        rest = after.trim_start();
        if let Some(after) = rest.strip_prefix(',') {
            rest = after.trim_start();
        } else if !rest.starts_with(']') && !is_blank_or_comment(rest) {
            return Err("expected , or ] after a number in the array".to_string());
        }
    }
}

/// Parses the number at the start of `text`, and returns it with the text that follows it.
fn parse_number(text: &str) -> Result<(f64, &str), String> {
    let end = text
        .find(|c: char| c.is_whitespace() || matches!(c, ',' | ']' | '#'))
        .unwrap_or(text.len());
    let (token, rest) = text.split_at(end);
    if !is_toml_decimal(token) {
        return Err(format!("expected a decimal number, not '{token}'"));
    }
    match token.replace('_', "").parse::<f64>() {
        Ok(number) if number.is_finite() => Ok((number, rest)),
        _ => Err(format!("the number '{token}' is out of range")),
    }
}

/// Whether `token` is a decimal integer or float as TOML writes them.
///
/// This is stricter than Rust's `f64` parser, which also takes `.5`, `1.`, `01` and `inf`.
fn is_toml_decimal(token: &str) -> bool {
    let unsigned = |text: &str| text.strip_prefix(['+', '-']).unwrap_or(text).to_string();
    // Underscores may only separate digits.
    let is_digits = |text: &str| {
        text.split('_')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    };

    let (mantissa, exponent) = match token.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, Some(exponent)),
        None => (token, None),
    };
    let mantissa = unsigned(mantissa);
    let (integer, fraction) = match mantissa.split_once('.') {
        Some((integer, fraction)) => (integer, Some(fraction)),
        None => (mantissa.as_str(), None),
    };
    is_digits(integer)
        && (integer == "0" || !integer.starts_with('0'))
        && fraction.is_none_or(is_digits)
        && exponent.is_none_or(|exponent| is_digits(&unsigned(exponent)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scene of one body with the given lines in its table.
    fn body_with(lines: &str) -> Result<Vec<Body>, String> {
        parse(&format!("[[body]]\n{lines}\n"))
    }

    /// Asserts that parsing `text` fails with a message containing `expected`.
    fn assert_error(text: &str, expected: &str) {
        let message = parse(text).expect_err(text);
        assert!(
            message.contains(expected),
            "{text:?} gave {message:?}, expected {expected:?}"
        );
    }

    #[test]
    fn default_scene_has_the_three_bodies() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_PATH);

        let bodies = load(path).expect("the default scene is valid");

        let body = |mass, x, y, color| Body {
            entity: Entity::new(mass, x, y),
            color,
        };
        assert_eq!(
            bodies,
            [
                body(1.0, -0.5, 0.0, [0xE6, 0x9F, 0x00]),
                body(1.0, 0.5, 0.0, [0x56, 0xB4, 0xE9]),
                body(2.0, 0.5, 1.0, [0x00, 0x9E, 0x73]),
            ]
        );
    }

    #[test]
    fn missing_file_error_names_the_file() {
        let message = load("no/such/scene.toml").expect_err("no file");
        assert!(message.contains("no/such/scene.toml"), "{message}");
    }

    #[test]
    fn accepts_toml_spacing_comments_and_key_order() {
        let text = "# scene\r\n\r\n  [[ body ]] # first\r\n\tcolor='#a0B1c2'# colour\r\n\
                    position = [ 1 , -2.5e-1, ] # metres\r\nmass=1_000";
        let bodies = parse(text).expect("valid");

        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0].entity, Entity::new(1000.0, 1.0, -0.25));
        assert_eq!(bodies[0].color, [0xA0, 0xB1, 0xC2]);
    }

    #[test]
    fn scene_needs_a_body() {
        assert_error("", "no [[body]]");
        assert_error("# nothing\n", "no [[body]]");
    }

    #[test]
    fn every_key_is_required() {
        let mass = "mass = 1";
        let position = "position = [0, 0]";
        let color = "color = \"#000000\"";
        for (a, b, missing) in [
            (position, color, "no mass"),
            (mass, color, "no position"),
            (mass, position, "no color"),
        ] {
            assert_error(&format!("\n[[body]]\n{a}\n{b}\n"), missing);
            assert_error(&format!("\n[[body]]\n{a}\n{b}\n"), "line 2");
        }
        assert!(body_with(&format!("{mass}\n{position}\n{color}")).is_ok());
    }

    #[test]
    fn unknown_duplicate_and_misplaced_keys_are_errors() {
        assert_error("[[body]]\nmas = 1", "line 2: unknown key 'mas'");
        assert_error("[[body]]\nmass = 1\nmass = 1", "line 3: mass is set twice");
        assert_error("mass = 1", "line 1: mass must come after");
        assert_error("[body]", "expected [[body]]");
        assert_error("[[planet]]", "expected [[body]]");
        assert_error("[[body]] mass = 1", "expected [[body]]");
        assert_error("[[body]]\nmass", "key = value");
    }

    #[test]
    fn mass_must_be_a_positive_number() {
        for value in ["0", "-1.0", "\"1\"", "[1]"] {
            assert_error(&format!("[[body]]\nmass = {value}"), "above zero");
        }
    }

    #[test]
    fn numbers_follow_the_toml_grammar() {
        for value in ["1", "+1.0", "1e0", "0.1E+1", "0.000_1e4", "10e-1"] {
            let (number, rest) = parse_number(value).expect(value);
            assert_eq!((number, rest), (1.0, ""), "{value}");
        }
        for value in [
            "", ".5", "1.", "01", "1_", "_1", "1__0", "1e", "1e1.5", "--1", "inf", "nan", "0x10",
            "1.2.3", "true", "1e999",
        ] {
            assert!(parse_number(value).is_err(), "{value}");
        }
    }

    #[test]
    fn position_must_be_two_numbers() {
        for value in ["[]", "[1]", "[1, 2, 3]", "1", "\"1, 2\""] {
            assert_error(&format!("[[body]]\nposition = {value}"), "two numbers");
        }
        assert_error("[[body]]\nposition = [1 2]", "expected , or ]");
        assert_error("[[body]]\nposition = [1, 2", "same line");
        assert_error("[[body]]\nposition = [,]", "decimal number");
        assert_error("[[body]]\nposition = [1, 2] 3", "unexpected text");
    }

    #[test]
    fn color_must_be_six_hex_digits() {
        for value in ["\"E69F00\"", "\"#FFF\"", "\"#GG0000\"", "\"#+12345\"", "1"] {
            assert_error(&format!("[[body]]\ncolor = {value}"), "#RRGGBB");
        }
        assert_error("[[body]]\ncolor = \"#000000", "closing quote");
        assert_error("[[body]]\ncolor = \"\\u0023000000\"", "backslashes");
    }

    #[test]
    fn bodies_may_not_share_a_position() {
        let body = "[[body]]\nmass = 1\nposition = [0.0, 1]\ncolor = \"#000000\"\n";
        let same = body.replace("0.0", "-0.0");
        assert_error(&format!("{body}{same}"), "line 5: another body");
    }
}
