//! Reading a scene from a TOML scene file: the settings, and the initial bodies.
//!
//! A scene file has one `[physics]` table for both programs, one `[cli]` table for the `gravity`
//! binary, one `[viewer]` table for the Vulkan viewer, and one `[[body]]` table per body. Every key
//! is required except a body's `velocity` and the viewer's `viewport`, and unknown keys are errors:
//!
//! ```toml
//! [physics]
//! gravity = "newtonian"        # or "general-relativity"
//! softening_length = 0.0       # metres, zero for no softening
//!
//! [cli]
//! total_steps = 100_000        # steps to simulate
//! steps_per_print = 1_000      # print once every this many steps
//! time_step = 0.1              # seconds of simulated time per step
//!
//! [viewer]
//! time_scale = 1_500.0         # simulated seconds per real second
//! # ... the other viewer keys are listed in ViewerSettings
//! viewport = { min = [-1.0, -1.0], max = [1.0, 1.0] }  # optional: the region to show, in metres
//!
//! [[body]]
//! mass = 1.0                # kilograms, above zero
//! position = [-0.5, 0.0]    # x and y in metres
//! velocity = [0.0, 0.5]     # optional: x and y in metres per second, at rest when omitted
//! color = "#E69F00"         # sRGB
//! ```

use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::num::NonZeroUsize;
use std::path::Path;

use serde::de::{Deserializer, Error, Unexpected};
use serde::Deserialize;
use toml::Spanned;

use crate::entity::Entity;
use crate::physics::Gravity;

/// The scene file that the binaries read when none is given, relative to the working directory.
pub const DEFAULT_PATH: &str = "scene.toml";

/// The largest scene file that is read, in bytes. A longer file is an error, so that a huge file
/// cannot exhaust the memory.
pub const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// The largest number that the viewer sends to the GPU as an `f32`: a position or a viewport
/// corner must not be larger in magnitude than this.
const F32_MAX: f64 = f32::MAX as f64;

/// The smallest width or height of the window, in logical pixels.
const MIN_WINDOW_SIZE: f64 = 1.0;

/// The largest width or height of the window, in logical pixels.
const MAX_WINDOW_SIZE: f64 = 16384.0;

/// A whole scene file: the settings, and the initial bodies.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// The settings of the physics, from the `[physics]` table. Both programs use them.
    pub physics: PhysicsSettings,
    /// The settings of the `gravity` binary, from the `[cli]` table.
    pub cli: CliSettings,
    /// The settings of the Vulkan viewer, from the `[viewer]` table.
    pub viewer: ViewerSettings,
    /// The initial bodies, in file order.
    pub bodies: Vec<Body>,
}

/// The settings of the physics, from the `[physics]` table.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsSettings {
    /// The law of gravity that the bodies follow.
    pub gravity: Gravity,
    /// The distance below which gravity is softened, in metres: see
    /// [`accelerations`](crate::physics::accelerations). Zero, for no softening, or above.
    #[serde(deserialize_with = "zero_or_positive")]
    pub softening_length: f64,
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
    /// The window's initial width and height, in logical pixels. Both from 1.0 to 16384.0.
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
    /// Simulated seconds that a trail spans behind each body. Zero for no trails, or above.
    #[serde(deserialize_with = "zero_or_positive")]
    pub trail_seconds: f64,
    /// Width of a trail, in millimetres. Above zero.
    #[serde(deserialize_with = "positive")]
    pub trail_width_mm: f64,
    /// The region of the plane to show, from the optional `viewport` key. When it is absent, the
    /// viewer fits the view to the bodies' starting positions instead.
    #[serde(default, deserialize_with = "viewport")]
    pub viewport: Option<ViewportBounds>,
}

/// The region that the viewer shows, from the `viewport` key of `[viewer]`.
///
/// `min` is the lower left corner and `max` the upper right corner, in metres with y pointing up.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewportBounds {
    /// The x and y of the lower left corner, in metres. Each is finite and at most `f32::MAX` in
    /// magnitude, because the viewer sends it to the GPU as an `f32`.
    #[serde(deserialize_with = "viewport_min")]
    pub min: [f64; 2],
    /// The x and y of the upper right corner, in metres. Above `min` on both axes. Each is finite
    /// and at most `f32::MAX` in magnitude, like `min`.
    #[serde(deserialize_with = "viewport_max")]
    pub max: [f64; 2],
}

/// A body as a scene file describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    /// The body's initial state: its mass and position, and its velocity, which is zero when the
    /// scene file omits it.
    pub entity: Entity,
    /// The body's colour: red, green and blue in sRGB.
    pub color: [u8; 3],
}

/// Reads the scene in the file at `path`.
///
/// Returns a message that names the file, and the line where the problem is in the text, when the
/// file cannot be read, is larger than [`MAX_FILE_BYTES`] or is not valid UTF-8, or when it is not
/// a valid scene.
pub fn load(path: impl AsRef<Path>) -> Result<Scene, String> {
    let path = path.as_ref();
    let file = File::open(path)
        .map_err(|error| format!("could not read scene file '{}': {error}", path.display()))?;
    let text = read_text(file, MAX_FILE_BYTES)
        .map_err(|reason| format!("could not read scene file '{}': {reason}", path.display()))?;
    parse(&text).map_err(|message| format!("scene file '{}': {message}", path.display()))
}

/// Reads all of `reader` as UTF-8 text, of at most `limit` bytes.
///
/// The bytes are read first, and only then converted, so that a file cut at the limit is never
/// judged on a split character. Returns the reason why the text cannot be read otherwise.
fn read_text(reader: impl Read, limit: u64) -> Result<String, String> {
    let mut bytes = Vec::new();
    reader
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > limit {
        return Err(format!("it is larger than {} MiB", limit / (1024 * 1024)));
    }
    String::from_utf8(bytes).map_err(|_| "it is not valid UTF-8 text".to_string())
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
    // The positions seen so far, as bit patterns. Adding 0.0 turns -0.0 into 0.0, so that the two
    // zeros, which are equal, have the same bits.
    let mut positions = HashSet::with_capacity(file.body.len());
    for table in file.body {
        let start = table.span().start;
        let BodyTable {
            mass,
            position: [x, y],
            velocity: [v_x, v_y],
            color,
        } = table.into_inner();
        if !positions.insert(((x + 0.0).to_bits(), (y + 0.0).to_bits())) {
            let line = text[..start].matches('\n').count() + 1;
            return Err(format!(
                "line {line}: another body is already at position [{x}, {y}]"
            ));
        }
        let mut entity = Entity::new(mass, x, y);
        entity.v_x = v_x;
        entity.v_y = v_y;
        bodies.push(Body { entity, color });
    }
    Ok(Scene {
        physics: file.physics,
        cli: file.cli,
        viewer: file.viewer,
        bodies,
    })
}

/// The whole scene file, before the bodies are checked.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneTable {
    physics: PhysicsSettings,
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
    /// Optional: the body starts at rest when it is omitted.
    #[serde(default, deserialize_with = "velocity")]
    velocity: [f64; 2],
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

/// Reads a number that must be finite and not negative, such as a length that may be zero.
fn zero_or_positive<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let number = f64::deserialize(deserializer)?;
    if number.is_finite() && number >= 0.0 {
        Ok(number)
    } else {
        Err(D::Error::invalid_value(
            Unexpected::Float(number),
            &"a finite number, zero or above",
        ))
    }
}

/// Reads a position, which must be two finite numbers, each at most `f32::MAX` in magnitude: TOML
/// also has `inf` and `nan`, and the viewer sends positions to the GPU as `f32`.
fn position<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 2], D::Error> {
    two_gpu_numbers(
        deserializer,
        "position must be two finite numbers, each at most f32::MAX in magnitude, such as [0.5, 1.0]",
    )
}

/// Reads a velocity in metres per second, which must be two finite numbers, like a position.
fn velocity<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 2], D::Error> {
    two_finite_numbers(
        deserializer,
        "velocity must be two finite numbers, such as [0.5, 1.0]",
    )
}

/// Reads exactly two finite numbers, or fails with `message`.
///
/// It reads a `Vec` first, because reading a `[f64; 2]` directly ignores any further numbers.
fn two_finite_numbers<'de, D: Deserializer<'de>>(
    deserializer: D,
    message: &str,
) -> Result<[f64; 2], D::Error> {
    let numbers = Vec::<f64>::deserialize(deserializer)?;
    match numbers[..] {
        [x, y] if x.is_finite() && y.is_finite() => Ok([x, y]),
        _ => Err(D::Error::custom(message)),
    }
}

/// Reads exactly two numbers that are finite and at most `f32::MAX` in magnitude, or fails with
/// `message`. Infinity and NaN fail the second test, because neither is at most `F32_MAX`.
fn two_gpu_numbers<'de, D: Deserializer<'de>>(
    deserializer: D,
    message: &str,
) -> Result<[f64; 2], D::Error> {
    let numbers = Vec::<f64>::deserialize(deserializer)?;
    match numbers[..] {
        [x, y] if x.abs() <= F32_MAX && y.abs() <= F32_MAX => Ok([x, y]),
        _ => Err(D::Error::custom(message)),
    }
}

/// Reads the lower left corner of the viewport, which must be two numbers that the GPU can take.
fn viewport_min<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 2], D::Error> {
    two_gpu_numbers(
        deserializer,
        "min must be two finite numbers, each at most f32::MAX in magnitude, such as [0.5, 1.0]",
    )
}

/// Reads the upper right corner of the viewport, which must be two numbers that the GPU can take.
fn viewport_max<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 2], D::Error> {
    two_gpu_numbers(
        deserializer,
        "max must be two finite numbers, each at most f32::MAX in magnitude, such as [0.5, 1.0]",
    )
}

/// Reads the optional `viewport`. Its corners are read by [`viewport_min`] and [`viewport_max`];
/// here `max` must be above `min` on both axes. The corners are at most `f32::MAX` in magnitude,
/// so the span of each axis is finite.
fn viewport<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ViewportBounds>, D::Error> {
    let bounds = Option::<ViewportBounds>::deserialize(deserializer)?;
    if let Some(ViewportBounds { min, max }) = &bounds {
        if !(max[0] > min[0] && max[1] > min[1]) {
            return Err(D::Error::custom(
                "viewport max must be greater than min on both axes",
            ));
        }
    }
    Ok(bounds)
}

/// Reads a window size, which must be exactly two numbers from 1.0 to 16384.0: width, then
/// height. Infinity and NaN are outside that range too.
///
/// It reads a `Vec` first, for the same reason as [`position`].
fn window_size<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[f64; 2], D::Error> {
    let numbers = Vec::<f64>::deserialize(deserializer)?;
    match numbers[..] {
        [width, height]
            if (MIN_WINDOW_SIZE..=MAX_WINDOW_SIZE).contains(&width)
                && (MIN_WINDOW_SIZE..=MAX_WINDOW_SIZE).contains(&height) =>
        {
            Ok([width, height])
        }
        _ => Err(D::Error::custom(
            "window_size must be two numbers from 1.0 to 16384.0, such as [1280.0, 720.0]",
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

    /// A valid `[physics]` section, with every key.
    const PHYSICS: &str = "[physics]\ngravity = \"newtonian\"\nsoftening_length = 0.0\n";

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
        arrow_head_width_mm = 1.2\n\
        trail_seconds = 30000.0\n\
        trail_width_mm = 0.5\n";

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

    /// A scene with the given body text and the valid settings sections after it.
    fn scene_with(body: &str) -> String {
        format!("{body}{PHYSICS}{CLI}{VIEWER}")
    }

    #[test]
    fn default_scene_has_the_settings_and_three_bodies() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_PATH);

        let scene = load(path).expect("the default scene is valid");

        assert_eq!(
            scene.physics,
            PhysicsSettings {
                gravity: Gravity::Newtonian,
                softening_length: 0.001,
            }
        );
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
                trail_seconds: 30_000.0,
                trail_width_mm: 0.5,
                viewport: None,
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
    fn repository_scenes_load_and_precession_uses_general_relativity() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for name in [DEFAULT_PATH, "grid.toml", "precession.toml"] {
            load(root.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }

        let scene = load(root.join("precession.toml")).expect("the precession scene is valid");
        assert_eq!(scene.physics.gravity, Gravity::GeneralRelativity);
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
    fn velocity_is_read_with_integers_and_negatives() {
        let text = scene_with(&(body_with("mass = 1") + "velocity = [1, -2.5e-1]\n"));
        let entity = &parse(&text).expect("valid").bodies[0].entity;

        assert_eq!((entity.v_x, entity.v_y), (1.0, -0.25));
    }

    #[test]
    fn velocity_is_zero_when_omitted() {
        let text = scene_with(&body_with("mass = 1"));
        let entity = &parse(&text).expect("valid").bodies[0].entity;

        assert_eq!((entity.v_x, entity.v_y), (0.0, 0.0));
    }

    #[test]
    fn velocity_must_be_two_finite_numbers() {
        let body = body_with("mass = 1");
        for value in ["[]", "[1.0]", "[1.0, 2.0, 3.0]", "[inf, 0.0]", "[0.0, nan]"] {
            let text = scene_with(&format!("{body}velocity = {value}\n"));
            assert_error(
                &text,
                "velocity must be two finite numbers, such as [0.5, 1.0]",
            );
        }
    }

    /// A one-body scene whose `[viewer]` table has `viewport` appended after its keys.
    fn scene_with_viewport(viewport: &str) -> String {
        format!("{}{viewport}", scene_with(&body_with("mass = 1")))
    }

    #[test]
    fn viewport_is_none_when_missing() {
        let viewer = parse(&scene_with(&body_with("mass = 1")))
            .expect("valid")
            .viewer;

        assert_eq!(viewer.viewport, None);
    }

    #[test]
    fn viewport_is_read_inline_and_as_a_table() {
        let expected = Some(ViewportBounds {
            min: [-2.0, -1.5],
            max: [3.0, 0.5],
        });

        let inline = "viewport = { min = [-2.0, -1.5], max = [3.0, 0.5] }\n";
        let viewer = parse(&scene_with_viewport(inline)).expect("valid").viewer;
        assert_eq!(viewer.viewport, expected);

        let table = "[viewer.viewport]\nmin = [-2.0, -1.5]\nmax = [3.0, 0.5]\n";
        let viewer = parse(&scene_with_viewport(table)).expect("valid").viewer;
        assert_eq!(viewer.viewport, expected);
    }

    #[test]
    fn viewport_needs_both_corners() {
        assert_error(
            &scene_with_viewport("viewport = { max = [1.0, 1.0] }\n"),
            "missing field `min`",
        );
        assert_error(
            &scene_with_viewport("viewport = { min = [-1.0, -1.0] }\n"),
            "missing field `max`",
        );
    }

    #[test]
    fn viewport_rejects_unknown_keys() {
        assert_error(
            &scene_with_viewport("viewport = { min = [-1.0, -1.0], max = [1.0, 1.0], top = 2 }\n"),
            "unknown field `top`",
        );
    }

    #[test]
    fn viewport_corners_must_be_two_finite_numbers() {
        for value in ["[]", "[1.0]", "[1.0, 2.0, 3.0]", "[inf, 0.0]", "[0.0, nan]"] {
            let min = format!("viewport = {{ min = {value}, max = [5.0, 5.0] }}\n");
            assert_error(
                &scene_with_viewport(&min),
                "min must be two finite numbers, each at most f32::MAX in magnitude, such as [0.5, 1.0]",
            );
            let max = format!("viewport = {{ min = [-5.0, -5.0], max = {value} }}\n");
            assert_error(
                &scene_with_viewport(&max),
                "max must be two finite numbers, each at most f32::MAX in magnitude, such as [0.5, 1.0]",
            );
        }
    }

    #[test]
    fn viewport_max_must_be_above_min_on_both_axes() {
        for corners in [
            "min = [1.0, -1.0], max = [1.0, 1.0]",
            "min = [-1.0, 1.0], max = [1.0, 1.0]",
            "min = [2.0, -1.0], max = [1.0, 1.0]",
            "min = [-1.0, 2.0], max = [1.0, 1.0]",
        ] {
            assert_error(
                &scene_with_viewport(&format!("viewport = {{ {corners} }}\n")),
                "viewport max must be greater than min on both axes",
            );
        }
    }

    #[test]
    fn viewport_corners_must_fit_in_an_f32() {
        // Each corner is at most f32::MAX, so the span of each axis is finite as well.
        assert_error(
            &scene_with_viewport("viewport = { min = [-1e308, -1.0], max = [1e308, 1.0] }\n"),
            "each at most f32::MAX in magnitude",
        );
        assert_error(
            &scene_with_viewport("viewport = { min = [-1.0, -1.0], max = [1.0, 3.5e38] }\n"),
            "each at most f32::MAX in magnitude",
        );
        let largest = format!("{:e}", f32::MAX as f64);
        let text = scene_with_viewport(&format!(
            "viewport = {{ min = [-{largest}, -{largest}], max = [{largest}, {largest}] }}\n"
        ));
        let viewer = parse(&text).expect("valid").viewer;
        let bounds = viewer.viewport.expect("a viewport");
        assert_eq!(bounds.min, [-(f32::MAX as f64), -(f32::MAX as f64)]);
        assert_eq!(bounds.max, [f32::MAX as f64, f32::MAX as f64]);
    }

    #[test]
    fn positions_must_fit_in_an_f32() {
        let largest = format!("{:e}", f32::MAX as f64);
        let body = format!(
            "[[body]]\nmass = 1\nposition = [{largest}, -{largest}]\ncolor = \"#000000\"\n"
        );
        let bodies = parse(&scene_with(&body)).expect("valid").bodies;
        assert_eq!(bodies[0].entity.x, f32::MAX as f64);

        for value in ["[3.5e38, 0.0]", "[0.0, -1e39]", "[inf, 0.0]", "[nan, 0.0]"] {
            let text = scene_with(&body_with(&format!("position = {value}")));
            assert_error(&text, "each at most f32::MAX in magnitude");
        }
    }

    #[test]
    fn read_text_refuses_files_over_the_limit() {
        assert_eq!(read_text(&b"abc"[..], 3), Ok("abc".to_string()));
        let message = read_text(&b"abcd"[..], 3).expect_err("over the limit");
        assert!(message.contains("it is larger than 0 MiB"), "{message}");
    }

    #[test]
    fn read_text_counts_bytes_not_characters() {
        // "é" is two bytes: a limit that cuts it must still be reported as too large, not as
        // invalid UTF-8.
        let message = read_text("aé".as_bytes(), 2).expect_err("over the limit");
        assert!(message.contains("larger"), "{message}");
        assert_eq!(read_text("aé".as_bytes(), 3), Ok("aé".to_string()));
    }

    #[test]
    fn read_text_rejects_invalid_utf8() {
        let message = read_text(&[0xFF, 0xFE][..], 10).expect_err("not UTF-8");
        assert!(message.contains("not valid UTF-8"), "{message}");
    }

    #[test]
    fn scene_needs_a_body() {
        assert_error(&scene_with(""), "missing field `body`");
        assert_error(
            &format!("body = []\n{PHYSICS}{CLI}{VIEWER}"),
            "at least one [[body]]",
        );
    }

    #[test]
    fn every_section_is_required() {
        let body = body_with("mass = 1");
        assert_error(&format!("{body}{CLI}{VIEWER}"), "missing field `physics`");
        assert_error(&format!("{body}{PHYSICS}{VIEWER}"), "missing field `cli`");
        assert_error(&format!("{body}{PHYSICS}{CLI}"), "missing field `viewer`");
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
        for key in keys_of(PHYSICS) {
            let physics = edit_key(PHYSICS, key, None);
            assert_error(
                &format!("{body}{physics}{CLI}{VIEWER}"),
                &format!("missing field `{key}`"),
            );
        }
        for key in keys_of(CLI) {
            let cli = edit_key(CLI, key, None);
            assert_error(
                &format!("{body}{PHYSICS}{cli}{VIEWER}"),
                &format!("missing field `{key}`"),
            );
        }
        for key in keys_of(VIEWER) {
            let viewer = edit_key(VIEWER, key, None);
            assert_error(
                &format!("{body}{PHYSICS}{CLI}{viewer}"),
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
            &format!("{body}{PHYSICS}speed = 3\n{CLI}{VIEWER}"),
            "unknown field `speed`",
        );
        assert_error(
            &format!("{body}{PHYSICS}{CLI}speed = 3\n{VIEWER}"),
            "unknown field `speed`",
        );
        assert_error(
            &format!("{body}{PHYSICS}{CLI}{VIEWER}speed = 3\n"),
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
                &format!("{body}{PHYSICS}{cli}{VIEWER}"),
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
                "trail_width_mm",
            ] {
                let viewer = edit_key(VIEWER, key, Some(&format!("{key} = {value}")));
                assert_error(
                    &format!("{body}{PHYSICS}{CLI}{viewer}"),
                    "a finite number above zero",
                );
            }
        }
    }

    #[test]
    fn gravity_is_newtonian_or_general_relativity() {
        let body = body_with("mass = 1");
        let scene = |value: &str| {
            let physics = edit_key(PHYSICS, "gravity", Some(&format!("gravity = {value}")));
            format!("{body}{physics}{CLI}{VIEWER}")
        };
        for (value, expected) in [
            ("\"newtonian\"", Gravity::Newtonian),
            ("\"general-relativity\"", Gravity::GeneralRelativity),
        ] {
            let physics = parse(&scene(value)).expect("valid").physics;
            assert_eq!(physics.gravity, expected);
        }
        assert_error(
            &scene("\"einstein\""),
            "`newtonian` or `general-relativity`",
        );
    }

    #[test]
    fn softening_length_must_be_finite_and_not_negative() {
        let body = body_with("mass = 1");
        let scene = |value: &str| {
            let line = format!("softening_length = {value}");
            let physics = edit_key(PHYSICS, "softening_length", Some(&line));
            format!("{body}{physics}{CLI}{VIEWER}")
        };
        for (value, expected) in [("0", 0.0), ("0.1", 0.1)] {
            let physics = parse(&scene(value)).expect("valid").physics;
            assert_eq!(physics.softening_length, expected);
        }
        for value in ["-0.1", "inf", "nan"] {
            assert_error(&scene(value), "a finite number, zero or above");
        }
    }

    #[test]
    fn trail_seconds_may_be_zero_but_not_negative() {
        let body = body_with("mass = 1");
        let scene = |value: &str| {
            let line = format!("trail_seconds = {value}");
            let viewer = edit_key(VIEWER, "trail_seconds", Some(&line));
            format!("{body}{PHYSICS}{CLI}{viewer}")
        };
        for value in ["0", "0.0", "5000"] {
            let viewer = parse(&scene(value)).expect("valid").viewer;
            assert_eq!(viewer.trail_seconds, value.parse::<f64>().unwrap());
        }
        for value in ["-1.0", "inf", "nan"] {
            assert_error(&scene(value), "a finite number, zero or above");
        }
    }

    #[test]
    fn steps_per_print_must_be_above_zero() {
        let body = body_with("mass = 1");
        let cli = edit_key(CLI, "steps_per_print", Some("steps_per_print = 0"));
        assert_error(&format!("{body}{PHYSICS}{cli}{VIEWER}"), "nonzero");
    }

    #[test]
    fn total_steps_must_not_be_negative() {
        let body = body_with("mass = 1");
        let cli = edit_key(CLI, "total_steps", Some("total_steps = -1"));
        assert_error(&format!("{body}{PHYSICS}{cli}{VIEWER}"), "-1");
    }

    #[test]
    fn window_size_needs_exactly_two_numbers_from_1_to_16384() {
        let body = body_with("mass = 1");
        for value in [
            "[]",
            "[1280.0]",
            "[1280.0, 720.0, 1.0]",
            "[0, 720.0]",
            "[0.5, 720.0]",
            "[-1.0, 720.0]",
            "[1280.0, 16384.5]",
            "[1280.0, 20000.0]",
            "[inf, 720.0]",
            "[1280.0, nan]",
        ] {
            let viewer = edit_key(
                VIEWER,
                "window_size",
                Some(&format!("window_size = {value}")),
            );
            assert_error(
                &format!("{body}{PHYSICS}{CLI}{viewer}"),
                "two numbers from 1.0 to 16384.0",
            );
        }
        for value in ["[1.0, 1.0]", "[16384.0, 16384.0]"] {
            let viewer = edit_key(
                VIEWER,
                "window_size",
                Some(&format!("window_size = {value}")),
            );
            assert!(
                parse(&format!("{body}{PHYSICS}{CLI}{viewer}")).is_ok(),
                "{value}"
            );
        }
        let viewer = edit_key(VIEWER, "window_size", Some("window_size = 1280"));
        assert_error(&format!("{body}{PHYSICS}{CLI}{viewer}"), "invalid type");
    }

    #[test]
    fn background_is_a_hex_color() {
        let body = body_with("mass = 1");
        let viewer = edit_key(VIEWER, "background", Some("background = \"#FFF\""));
        assert_error(&format!("{body}{PHYSICS}{CLI}{viewer}"), "#RRGGBB");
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
