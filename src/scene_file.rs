//! Reading a scene from a TOML scene file: the settings of each program, and the initial bodies.
//!
//! A scene file has one `[cli]` table for the `gravity` binary, one `[viewer]` table for the Vulkan
//! viewer, and one `[[body]]` table per body. Every key is required, and unknown keys are errors:
//!
//! ```toml
//! [cli]
//! total_steps = 100_000        # steps to simulate
//! steps_per_print = 1_000      # print once every this many steps
//! time_step = 0.1              # seconds of simulated time per step
//!
//! [viewer]
//! time_scale = 1_500.0         # simulated seconds per real second
//! # ... the other viewer keys are listed in ViewerSettings
//!
//! [[body]]
//! mass = 1.0              # kilograms, above zero
//! position = [-0.5, 0.0]  # x and y in metres
//! color = "#E69F00"       # sRGB
//! ```

use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;

use serde::de::{Deserializer, Error, Unexpected};
use serde::Deserialize;
use toml::Spanned;

use crate::entity::Entity;

/// The scene file that the binaries read when none is given, relative to the working directory.
pub const DEFAULT_PATH: &str = "scene.toml";

/// A whole scene file: the settings of each program, and the initial bodies.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// The settings of the `gravity` binary, from the `[cli]` table.
    pub cli: CliSettings,
    /// The settings of the Vulkan viewer, from the `[viewer]` table.
    pub viewer: ViewerSettings,
    /// The initial bodies, in file order.
    pub bodies: Vec<Body>,
}

/// The settings of the `gravity` binary, from the `[cli]` table.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CliSettings {
    /// The number of steps to simulate. A negative number is an error.
    pub total_steps: usize,
    /// The state is printed once every this many steps, plus the initial and final states.
    /// Above zero.
    pub steps_per_print: NonZeroUsize,
    /// Seconds of simulated time that each Runge-Kutta step advances. Above zero.
    #[serde(deserialize_with = "positive")]
    pub time_step: f64,
}

/// The settings of the Vulkan viewer, from the `[viewer]` table.
///
/// Every number here is finite and above zero, except where the field says otherwise.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewerSettings {
    /// Simulated seconds that pass per real second. Above zero.
    #[serde(deserialize_with = "positive")]
    pub time_scale: f64,
    /// The longest real gap between frames that is simulated, in seconds. A longer gap is a
    /// pause. Above zero.
    #[serde(deserialize_with = "positive")]
    pub max_frame_seconds: f64,
    /// The window's initial width and height, in logical pixels. Both above zero.
    #[serde(deserialize_with = "window_size")]
    pub window_size: [f64; 2],
    /// The colour the window is cleared to before the bodies are drawn, as sRGB red, green and
    /// blue.
    #[serde(deserialize_with = "color")]
    pub background: [u8; 3],
    /// Diameter of a body's dot, in millimetres. Above zero.
    #[serde(deserialize_with = "positive")]
    pub dot_diameter_mm: f64,
    /// Simulated seconds that a velocity arrow spans in length. Above zero.
    #[serde(deserialize_with = "positive")]
    pub arrow_seconds: f64,
    /// Width of an arrow's shaft, in millimetres. Above zero.
    #[serde(deserialize_with = "positive")]
    pub arrow_shaft_width_mm: f64,
    /// Length of an arrow's head, in millimetres. Above zero.
    #[serde(deserialize_with = "positive")]
    pub arrow_head_length_mm: f64,
    /// Width of an arrow's head, in millimetres. Above zero.
    #[serde(deserialize_with = "positive")]
    pub arrow_head_width_mm: f64,
}

/// A body as a scene file describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    /// The body's initial state, at rest.
    pub entity: Entity,
    /// The body's colour: red, green and blue in sRGB.
    pub color: [u8; 3],
}

/// Reads the scene in the file at `path`.
///
/// Returns a message that names the file, and the line where the problem is in the text, when the
/// file cannot be read or is not a valid scene.
pub fn load(path: impl AsRef<Path>) -> Result<Scene, String> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)
        .map_err(|error| format!("could not read scene file '{}': {error}", path.display()))?;
    parse(&text).map_err(|message| format!("scene file '{}': {message}", path.display()))
}

/// Parses the text of a scene file.
///
/// Returns a message describing the first problem found. A scene needs at least one body, and no
/// two bodies may share a position, because the force between them would be undefined.
pub fn parse(text: &str) -> Result<Scene, String> {
    let file: SceneTable =
        toml::from_str(text).map_err(|error| error.to_string().trim_end().to_string())?;
    if file.body.is_empty() {
        return Err("a scene needs at least one [[body]]".to_string());
    }

    let mut bodies: Vec<Body> = Vec::with_capacity(file.body.len());
    for table in file.body {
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
    Ok(Scene {
        cli: file.cli,
        viewer: file.viewer,
        bodies,
    })
}

/// The whole scene file, before the bodies are checked.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneTable {
    cli: CliSettings,
    viewer: ViewerSettings,
    body: Vec<Spanned<BodyTable>>,
}

/// One `[[body]]` table.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyTable {
    #[serde(deserialize_with = "positive")]
    mass: f64,
    #[serde(deserialize_with = "position")]
    position: [f64; 2],
    #[serde(deserialize_with = "color")]
    color: [u8; 3],
}

/// Reads a number that must be finite and above zero, such as a mass or a time step: the physics
/// divides by some of them, and a window or a dot of zero size cannot be drawn.
fn positive<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let number = f64::deserialize(deserializer)?;
    if number.is_finite() && number > 0.0 {
        Ok(number)
    } else {
        Err(D::Error::invalid_value(
            Unexpected::Float(number),
            &"a finite number above zero",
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

/// Reads a window size, which must be exactly two finite numbers above zero: width, then
/// height.
///
/// It reads a `Vec` first, for the same reason as [`position`].
fn window_size<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 2], D::Error> {
    let numbers = Vec::<f64>::deserialize(deserializer)?;
    match numbers[..] {
        [width, height]
            if width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0 =>
        {
            Ok([width, height])
        }
        _ => Err(D::Error::custom(
            "window_size must be two finite numbers above zero, such as [1280.0, 720.0]",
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

    /// A valid `[cli]` section, with every key.
    const CLI: &str = "[cli]\ntotal_steps = 100\nsteps_per_print = 10\ntime_step = 0.1\n";

    /// A valid `[viewer]` section, with every key.
    const VIEWER: &str = "[viewer]\n\
        time_scale = 1.0\n\
        max_frame_seconds = 1.0\n\
        window_size = [1280.0, 720.0]\n\
        background = \"#191921\"\n\
        dot_diameter_mm = 4.0\n\
        arrow_seconds = 20000.0\n\
        arrow_shaft_width_mm = 0.3\n\
        arrow_head_length_mm = 1.5\n\
        arrow_head_width_mm = 1.2\n";

    /// Non-positive and non-finite numbers, each of which must be rejected.
    const NOT_POSITIVE_OR_FINITE: [&str; 4] = ["0", "-1.0", "inf", "nan"];

    /// The keys of a section's text, in order.
    fn keys_of(section: &str) -> Vec<&str> {
        section.lines().filter_map(key_of).collect()
    }

    /// The key on a `key = value` line.
    fn key_of(line: &str) -> Option<&str> {
        line.split_once(" =").map(|(key, _)| key)
    }

    /// `section` with each line for `key` replaced by `new_line`, or removed when it is `None`.
    fn edit_key(section: &str, key: &str, new_line: Option<&str>) -> String {
        section
            .lines()
            .filter_map(|line| match (key_of(line) == Some(key), new_line) {
                (true, Some(new)) => Some(format!("{new}\n")),
                (true, None) => None,
                (false, _) => Some(format!("{line}\n")),
            })
            .collect()
    }

    /// A scene with the given body text and the valid `[cli]` and `[viewer]` sections after it.
    fn scene_with(body: &str) -> String {
        format!("{body}{CLI}{VIEWER}")
    }

    #[test]
    fn default_scene_has_the_settings_and_three_bodies() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_PATH);

        let scene = load(path).expect("the default scene is valid");

        assert_eq!(
            scene.cli,
            CliSettings {
                total_steps: 100_000,
                steps_per_print: NonZeroUsize::new(1_000).expect("above zero"),
                time_step: 0.1,
            }
        );
        assert_eq!(
            scene.viewer,
            ViewerSettings {
                time_scale: 1_500.0,
                max_frame_seconds: 1.0,
                window_size: [1280.0, 720.0],
                background: [0x19, 0x19, 0x21],
                dot_diameter_mm: 4.0,
                arrow_seconds: 20_000.0,
                arrow_shaft_width_mm: 0.3,
                arrow_head_length_mm: 1.5,
                arrow_head_width_mm: 1.2,
            }
        );

        let body = |mass, x, y, color| Body {
            entity: Entity::new(mass, x, y),
            color,
        };
        assert_eq!(
            scene.bodies,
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
        let text = scene_with(&body_with("position = [\n  1, # x\n  -2.5e-1,\n]"));
        let bodies = parse(&text).expect("valid").bodies;

        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0].entity, Entity::new(1.0, 1.0, -0.25));
    }

    #[test]
    fn scene_needs_a_body() {
        assert_error(&scene_with(""), "missing field `body`");
        assert_error(
            &format!("body = []\n{CLI}{VIEWER}"),
            "at least one [[body]]",
        );
    }

    #[test]
    fn every_section_is_required() {
        let body = body_with("mass = 1");
        assert_error(&format!("{body}{VIEWER}"), "missing field `cli`");
        assert_error(&format!("{body}{CLI}"), "missing field `viewer`");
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
            assert_error(&scene_with(&without), &format!("missing field `{key}`"));
        }
    }

    #[test]
    fn every_key_in_each_section_is_required() {
        let body = body_with("mass = 1");
        for key in keys_of(CLI) {
            let cli = edit_key(CLI, key, None);
            assert_error(
                &format!("{body}{cli}{VIEWER}"),
                &format!("missing field `{key}`"),
            );
        }
        for key in keys_of(VIEWER) {
            let viewer = edit_key(VIEWER, key, None);
            assert_error(
                &format!("{body}{CLI}{viewer}"),
                &format!("missing field `{key}`"),
            );
        }
    }

    #[test]
    fn unknown_keys_are_errors_with_a_line_number() {
        let text = scene_with(&(body_with("mass = 1") + "speed = 3\n"));
        assert_error(&text, "unknown field `speed`");
        assert_error(&text, "line 5");
        assert_error("[[planet]]", "unknown field `planet`");
    }

    #[test]
    fn unknown_keys_in_each_section_are_errors() {
        let body = body_with("mass = 1");
        assert_error(
            &format!("{body}{CLI}speed = 3\n{VIEWER}"),
            "unknown field `speed`",
        );
        assert_error(
            &format!("{body}{CLI}{VIEWER}speed = 3\n"),
            "unknown field `speed`",
        );
    }

    #[test]
    fn mass_must_be_finite_and_positive() {
        for value in NOT_POSITIVE_OR_FINITE {
            let text = scene_with(&body_with(&format!("mass = {value}")));
            assert_error(&text, "a finite number above zero");
            assert_error(&text, "line 2");
        }
        assert_error(&scene_with(&body_with("mass = \"1\"")), "invalid type");
    }

    #[test]
    fn f64_settings_must_be_finite_and_positive() {
        let body = body_with("mass = 1");
        for value in NOT_POSITIVE_OR_FINITE {
            let cli = edit_key(CLI, "time_step", Some(&format!("time_step = {value}")));
            assert_error(
                &format!("{body}{cli}{VIEWER}"),
                "a finite number above zero",
            );

            for key in [
                "time_scale",
                "max_frame_seconds",
                "dot_diameter_mm",
                "arrow_seconds",
                "arrow_shaft_width_mm",
                "arrow_head_length_mm",
                "arrow_head_width_mm",
            ] {
                let viewer = edit_key(VIEWER, key, Some(&format!("{key} = {value}")));
                assert_error(
                    &format!("{body}{CLI}{viewer}"),
                    "a finite number above zero",
                );
            }
        }
    }

    #[test]
    fn steps_per_print_must_be_above_zero() {
        let body = body_with("mass = 1");
        let cli = edit_key(CLI, "steps_per_print", Some("steps_per_print = 0"));
        assert_error(&format!("{body}{cli}{VIEWER}"), "nonzero");
    }

    #[test]
    fn total_steps_must_not_be_negative() {
        let body = body_with("mass = 1");
        let cli = edit_key(CLI, "total_steps", Some("total_steps = -1"));
        assert_error(&format!("{body}{cli}{VIEWER}"), "-1");
    }

    #[test]
    fn window_size_needs_exactly_two_positive_finite_numbers() {
        let body = body_with("mass = 1");
        for value in [
            "[]",
            "[1280.0]",
            "[1280.0, 720.0, 1.0]",
            "[0, 720.0]",
            "[-1.0, 720.0]",
            "[inf, 720.0]",
            "[1280.0, nan]",
        ] {
            let viewer = edit_key(
                VIEWER,
                "window_size",
                Some(&format!("window_size = {value}")),
            );
            assert_error(
                &format!("{body}{CLI}{viewer}"),
                "two finite numbers above zero",
            );
        }
        let viewer = edit_key(VIEWER, "window_size", Some("window_size = 1280"));
        assert_error(&format!("{body}{CLI}{viewer}"), "invalid type");
    }

    #[test]
    fn background_is_a_hex_color() {
        let body = body_with("mass = 1");
        let viewer = edit_key(VIEWER, "background", Some("background = \"#FFF\""));
        assert_error(&format!("{body}{CLI}{viewer}"), "#RRGGBB");
    }

    #[test]
    fn color_is_six_hex_digits_in_either_case() {
        let bodies = parse(&scene_with(&body_with("color = \"#a0B1c2\"")))
            .expect("valid")
            .bodies;
        assert_eq!(bodies[0].color, [0xA0, 0xB1, 0xC2]);

        for value in ["E69F00", "#FFF", "#GG0000", "#+12345"] {
            let text = scene_with(&body_with(&format!("color = \"{value}\"")));
            assert_error(&text, "#RRGGBB");
        }
    }

    #[test]
    fn bodies_may_not_share_a_position() {
        let body = "[[body]]\nmass = 1\nposition = [0.0, 1]\ncolor = \"#000000\"\n";
        let same = body.replace("0.0", "-0.0");
        assert_error(
            &scene_with(&format!("{body}{same}")),
            "line 5: another body",
        );
    }
}
