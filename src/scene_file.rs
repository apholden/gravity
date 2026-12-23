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

use std::fs;
use std::path::Path;

use serde::de::{Deserializer, Error, Unexpected};
use serde::Deserialize;
use toml::Spanned;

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
/// Returns a message that names the file, and the line where the problem is in the text, when the file cannot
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
    let scene: SceneTable =
        toml::from_str(text).map_err(|error| error.to_string().trim_end().to_string())?;
    if scene.body.is_empty() {
        return Err("a scene needs at least one [[body]]".to_string());
    }

    let mut bodies: Vec<Body> = Vec::with_capacity(scene.body.len());
    for table in scene.body {
        let start = table.span().start;
        let BodyTable {
            mass,
            position: [x, y],
            color,
        } = table.into_inner();
        if bodies.iter().any(|b| b.entity.x == x && b.entity.y == y) {
            let line = text[..start].matches('\n').count() + 1;
            return Err(format!(
                "line {line}: another body is already at position [{x}, {y}]"
            ));
        }
        bodies.push(Body {
            entity: Entity::new(mass, x, y),
            color,
        });
    }
    Ok(bodies)
}

/// The whole scene file.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneTable {
    body: Vec<Spanned<BodyTable>>,
}

/// One `[[body]]` table.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyTable {
    #[serde(deserialize_with = "mass")]
    mass: f64,
    #[serde(deserialize_with = "position")]
    position: [f64; 2],
    #[serde(deserialize_with = "color")]
    color: [u8; 3],
}

/// Reads a mass, which must be finite and above zero because the physics divides by it.
fn mass<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let mass = f64::deserialize(deserializer)?;
    if mass.is_finite() && mass > 0.0 {
        Ok(mass)
    } else {
        Err(D::Error::invalid_value(
            Unexpected::Float(mass),
            &"a finite mass above zero",
        ))
    }
}

/// Reads a position, which must be two finite numbers: TOML also has `inf` and `nan`.
///
/// It reads a `Vec` first, because reading a `[f64; 2]` directly ignores any further numbers.
fn position<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 2], D::Error> {
    let numbers = Vec::<f64>::deserialize(deserializer)?;
    match numbers[..] {
        [x, y] if x.is_finite() && y.is_finite() => Ok([x, y]),
        _ => Err(D::Error::custom(
            "position must be two finite numbers, such as [0.5, 1.0]",
        )),
    }
}

/// Reads a `"#RRGGBB"` colour.
fn color<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 3], D::Error> {
    let text = String::deserialize(deserializer)?;
    parse_hex_color(&text).ok_or_else(|| {
        D::Error::invalid_value(Unexpected::Str(&text), &"a color of the form \"#RRGGBB\"")
    })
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

#[cfg(test)]
mod tests {
    use super::*;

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

    /// A one-body scene with `line` in place of the valid line for the same key.
    fn body_with(line: &str) -> String {
        let key = line.split_once(" =").expect("key = value").0;
        let mut text = "[[body]]\n".to_string();
        for valid in ["mass = 1", "position = [0, 0]", "color = \"#000000\""] {
            let same_key = valid.split_once(" =").is_some_and(|(k, _)| k == key);
            text += if same_key { line } else { valid };
            text += "\n";
        }
        text
    }

    #[test]
    fn integers_and_multi_line_arrays_are_accepted() {
        let text = body_with("position = [\n  1, # x\n  -2.5e-1,\n]");
        let bodies = parse(&text).expect("valid");

        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0].entity, Entity::new(1.0, 1.0, -0.25));
    }

    #[test]
    fn scene_needs_a_body() {
        assert_error("", "missing field `body`");
        assert_error("body = []", "at least one [[body]]");
    }

    #[test]
    fn every_key_is_required() {
        let text = body_with("mass = 1");
        for key in ["mass", "position", "color"] {
            let without: String = text
                .lines()
                .filter(|line| !line.starts_with(key))
                .map(|line| format!("{line}\n"))
                .collect();
            assert_error(&without, &format!("missing field `{key}`"));
        }
    }

    #[test]
    fn unknown_keys_are_errors_with_a_line_number() {
        let text = body_with("mass = 1") + "speed = 3\n";
        assert_error(&text, "unknown field `speed`");
        assert_error(&text, "line 5");
        assert_error("[[planet]]", "unknown field `planet`");
    }

    #[test]
    fn mass_must_be_finite_and_positive() {
        for value in ["0", "-1.0", "inf", "nan"] {
            let text = body_with(&format!("mass = {value}"));
            assert_error(&text, "a finite mass above zero");
            assert_error(&text, "line 2");
        }
        assert_error(&body_with("mass = \"1\""), "invalid type");
    }

    #[test]
    fn position_must_be_two_finite_numbers() {
        for value in ["[]", "[1]", "[1, 2, 3]", "[0, nan]", "[inf, 0]"] {
            let text = body_with(&format!("position = {value}"));
            assert_error(&text, "two finite numbers");
        }
        assert_error(&body_with("position = 1"), "invalid type");
    }

    #[test]
    fn color_is_six_hex_digits_in_either_case() {
        let bodies = parse(&body_with("color = \"#a0B1c2\"")).expect("valid");
        assert_eq!(bodies[0].color, [0xA0, 0xB1, 0xC2]);

        for value in ["E69F00", "#FFF", "#GG0000", "#+12345"] {
            assert_error(&body_with(&format!("color = \"{value}\"")), "#RRGGBB");
        }
    }

    #[test]
    fn bodies_may_not_share_a_position() {
        let body = "[[body]]\nmass = 1\nposition = [0.0, 1]\ncolor = \"#000000\"\n";
        let same = body.replace("0.0", "-0.0");
        assert_error(&format!("{body}{same}"), "line 5: another body");
    }
}
