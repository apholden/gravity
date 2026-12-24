//! Builds what the GPU draws each frame: the push constants that hold the frame's numbers, and the
//! storage buffer of the bodies and their previous positions in model coordinates. The shaders
//! turn these into the trails, dots and arrows.

use gravity::entity::Entity;
use gravity::scene_file::ViewerSettings;
use gravity_viewer_shader::{body_floats, split, Params};
use spirv_std::glam::{vec2, Vec4};

use crate::trails::Trails;
use crate::viewport::Viewport;

/// Converts one sRGB channel in `0..=1` to linear light.
fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts an sRGB colour, as a scene file gives it, to linear RGB.
pub fn linear_rgb(srgb: [u8; 3]) -> [f32; 3] {
    srgb.map(|c| srgb_to_linear(f64::from(c) / 255.0) as f32)
}

/// Converts a count to the `u32` that the shader reads, panicking when it does not fit.
fn count(n: usize, what: &str) -> u32 {
    u32::try_from(n).unwrap_or_else(|_| panic!("too many {what} for the viewer: {n}"))
}

/// The push constants for one frame, in the window's physical pixels.
///
/// The viewport gives the centre and the scale, and the settings' lengths in millimetres become
/// pixels with `pixels_per_mm`. The background is in linear RGB, with an alpha of 1. `body_count`
/// and `sample_count` size the storage buffer that [`body_data`] builds.
///
/// # Panics
///
/// Panics if `pixels_per_mm` is not finite and positive, or if a count does not fit in a `u32`.
pub fn params(
    viewport: &Viewport,
    settings: &ViewerSettings,
    pixels_per_mm: f64,
    body_count: usize,
    sample_count: usize,
) -> Params {
    assert!(
        pixels_per_mm.is_finite() && pixels_per_mm > 0.0,
        "pixels_per_mm must be finite and positive, got {pixels_per_mm}"
    );
    let [red, green, blue] = linear_rgb(settings.background);
    let (centre_x, centre_y) = viewport.centre();
    let (centre_x_high, centre_x_low) = split(centre_x);
    let (centre_y_high, centre_y_low) = split(centre_y);
    let (width, height) = viewport.size();
    Params {
        background: Vec4::new(red, green, blue, 1.0),
        centre_high: vec2(centre_x_high, centre_y_high),
        centre_low: vec2(centre_x_low, centre_y_low),
        window: vec2(width as f32, height as f32),
        scale: viewport.scale() as f32,
        trail_seconds: settings.trail_seconds as f32,
        arrow_seconds: settings.arrow_seconds as f32,
        dot_radius: (settings.dot_diameter_mm / 2.0 * pixels_per_mm) as f32,
        trail_half_width: (settings.trail_width_mm / 2.0 * pixels_per_mm) as f32,
        shaft_half_width: (settings.arrow_shaft_width_mm / 2.0 * pixels_per_mm) as f32,
        head_length: (settings.arrow_head_length_mm * pixels_per_mm) as f32,
        head_half_width: (settings.arrow_head_width_mm / 2.0 * pixels_per_mm) as f32,
        body_count: count(body_count, "bodies"),
        sample_count: count(sample_count, "samples"),
    }
}

/// Appends a position in metres to `data`, as the high parts of x and y and then their low parts.
fn push_position(data: &mut Vec<f32>, x: f64, y: f64) {
    let (x_high, x_low) = split(x);
    let (y_high, y_low) = split(y);
    data.extend([x_high, y_high, x_low, y_low]);
}

/// The storage buffer for one frame, in the layout that the shader crate reads.
///
/// First come the ages in simulated seconds of the kept samples of `trails`, newest first. Then,
/// for each body in order, its current position (high and low parts), its velocity in metres per
/// second, its linear RGB colour from `colors`, and its positions at the kept samples, newest
/// first. The current positions are `entities`, which the trails end at.
///
/// # Panics
///
/// Panics if `entities` and `colors` have different lengths, or if a kept sample has no position
/// for one of the bodies.
pub fn body_data(entities: &[Entity], colors: &[[f32; 3]], trails: &Trails) -> Vec<f32> {
    assert_eq!(
        entities.len(),
        colors.len(),
        "one colour is needed per entity"
    );
    let samples = trails.samples().len();
    let mut data = Vec::with_capacity(samples + entities.len() * body_floats(samples));
    data.extend(trails.samples().rev().map(|sample| sample.age as f32));
    for (index, (body, color)) in entities.iter().zip(colors).enumerate() {
        push_position(&mut data, body.x, body.y);
        data.extend([body.v_x as f32, body.v_y as f32]);
        data.extend_from_slice(color);
        for sample in trails.samples().rev() {
            let (x, y) = sample.positions[index];
            push_position(&mut data, x, y);
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;

    /// Asserts that `actual` is within the absolute tolerance `tol` of `expected`.
    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (tolerance {tol})"
        );
    }

    fn body_at(x: f64, y: f64, v_x: f64, v_y: f64) -> Entity {
        let mut e = Entity::new(1.0, x, y);
        e.v_x = v_x;
        e.v_y = v_y;
        e
    }

    /// The viewer settings for the tests: the values that the default scene file gives.
    fn settings() -> ViewerSettings {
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
    }

    #[test]
    fn linear_rgb_converts_each_channel() {
        assert_eq!(linear_rgb([0, 255, 0]), [0.0, 1.0, 0.0]);
        // sRGB 0xE6 is about 0.902, which is about 0.791 in linear light.
        assert_close(f64::from(linear_rgb([0, 0, 0xE6])[2]), 0.791, 1e-3);
    }

    #[test]
    fn srgb_to_linear_matches_reference_values() {
        assert_close(srgb_to_linear(0.0), 0.0, 1e-12);
        assert_close(srgb_to_linear(1.0), 1.0, 1e-12);
        // The sRGB midpoint 0.5 is about 0.214 in linear light.
        assert_close(srgb_to_linear(0.5), 0.214_041_14, 1e-6);
    }

    #[test]
    fn body_data_lays_out_two_bodies_and_two_samples() {
        let before = vec![body_at(1.0, 4.0, 0.0, 0.0), body_at(-1.0, 0.25, 0.0, 0.0)];
        let after = vec![body_at(2.0, 3.0, 0.5, -0.25), body_at(-2.0, 0.5, 0.0, 1.0)];
        let colors = [[1.0, 0.0, 0.5], [0.25, 0.5, 0.75]];
        let mut trails = Trails::new(10.0);
        trails.start(&before);
        trails.advance(1.0, &after);

        let data = body_data(&after, &colors, &trails);

        let expected = vec![
            // The ages of the two samples, newest first.
            0.0, 1.0, //
            // Body 0: position, velocity, colour, then its positions, newest first.
            2.0, 3.0, 0.0, 0.0, 0.5, -0.25, 1.0, 0.0, 0.5, 2.0, 3.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0,
            // Body 1.
            -2.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.25, 0.5, 0.75, -2.0, 0.5, 0.0, 0.0, -1.0, 0.25, 0.0,
            0.0,
        ];
        assert_eq!(data, expected);
        assert_eq!(data.len(), 2 + 2 * body_floats(2));
    }

    #[test]
    fn body_data_keeps_positions_far_from_the_origin() {
        // 1.5e11 m is about the distance from the Sun to the Earth, far larger than one f32 can
        // resolve to a quarter of a metre.
        let x = 1.5e11 + 0.25;
        let y = -2.0e11 + 0.75;
        let entities = vec![body_at(x, y, 0.0, 0.0)];

        let data = body_data(&entities, &[[0.0; 3]], &Trails::new(0.0));

        assert_close(f64::from(data[0]) + f64::from(data[2]), x, 1e-3);
        assert_close(f64::from(data[1]) + f64::from(data[3]), y, 1e-3);
        // A single f32 would have lost the quarter metre by thousands of metres.
        assert!((f64::from(x as f32) - x).abs() > 1.0);
    }

    #[test]
    fn body_data_without_samples_has_only_the_bodies() {
        let entities = vec![body_at(1.0, -2.0, 0.5, 0.25), body_at(3.0, 4.0, 0.0, 0.0)];
        let colors = [[0.5, 0.25, 0.125], [1.0, 1.0, 1.0]];

        // Trails that were never started hold no samples.
        let data = body_data(&entities, &colors, &Trails::new(10.0));

        let expected = vec![
            1.0, -2.0, 0.0, 0.0, 0.5, 0.25, 0.5, 0.25, 0.125, //
            3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn zero_trail_seconds_records_no_samples() {
        let before = vec![body_at(1.0, 4.0, 0.0, 0.0), body_at(-1.0, 0.25, 0.0, 0.0)];
        let after = vec![body_at(2.0, 3.0, 0.5, -0.25), body_at(-2.0, 0.5, 0.0, 1.0)];
        let colors = [[1.0, 0.0, 0.5], [0.25, 0.5, 0.75]];
        let mut trails = Trails::new(0.0);
        trails.start(&before);
        trails.advance(1.0, &after);
        let zero = ViewerSettings {
            trail_seconds: 0.0,
            ..settings()
        };
        let viewport = Viewport::fit(&after, 800.0, 600.0);

        let data = body_data(&after, &colors, &trails);
        let frame = params(&viewport, &zero, 10.0, after.len(), trails.samples().len());

        assert_eq!(data.len(), 2 * body_floats(0));
        assert_eq!(frame.sample_count, 0);
        assert_eq!(frame.trail_seconds, 0.0);
    }

    #[test]
    fn params_are_in_pixels() {
        let entities = vec![body_at(-1.0, 0.0, 0.0, 0.0), body_at(1.0, 1.0, 0.0, 0.0)];
        // Scale 0.9 * 600 / 1 = 540 in y, and 0.9 * 800 / 2 = 360 in x: the smaller, 360.
        let viewport = Viewport::fit(&entities, 800.0, 600.0);

        let frame = params(&viewport, &settings(), 10.0, 2, 5);

        let [red, green, blue] = linear_rgb(settings().background);
        assert_eq!(frame.background, Vec4::new(red, green, blue, 1.0));
        assert_eq!(frame.centre_high, vec2(0.0, 0.5));
        assert_eq!(frame.centre_low, vec2(0.0, 0.0));
        assert_eq!(frame.window, vec2(800.0, 600.0));
        assert_close(f64::from(frame.scale), 360.0, 1e-3);
        // The dot is 4 mm across, so its radius is 2 mm, which is 20 px at 10 px per mm.
        assert_close(f64::from(frame.dot_radius), 20.0, 1e-4);
        assert_close(f64::from(frame.trail_half_width), 2.5, 1e-4);
        assert_close(f64::from(frame.shaft_half_width), 1.5, 1e-4);
        assert_close(f64::from(frame.head_length), 15.0, 1e-4);
        assert_close(f64::from(frame.head_half_width), 6.0, 1e-4);
        assert_eq!(frame.trail_seconds, 30_000.0);
        assert_eq!(frame.arrow_seconds, 20_000.0);
        assert_eq!(frame.body_count, 2);
        assert_eq!(frame.sample_count, 5);
    }

    #[test]
    fn params_has_the_layout_the_shader_reads() {
        assert_eq!(size_of::<Params>(), 80);
        assert_eq!(offset_of!(Params, background), 0);
        assert_eq!(offset_of!(Params, centre_high), 16);
        assert_eq!(offset_of!(Params, centre_low), 24);
        assert_eq!(offset_of!(Params, window), 32);
        assert_eq!(offset_of!(Params, scale), 40);
        assert_eq!(offset_of!(Params, trail_seconds), 44);
        assert_eq!(offset_of!(Params, arrow_seconds), 48);
        assert_eq!(offset_of!(Params, dot_radius), 52);
        assert_eq!(offset_of!(Params, trail_half_width), 56);
        assert_eq!(offset_of!(Params, shaft_half_width), 60);
        assert_eq!(offset_of!(Params, head_length), 64);
        assert_eq!(offset_of!(Params, head_half_width), 68);
        assert_eq!(offset_of!(Params, body_count), 72);
        assert_eq!(offset_of!(Params, sample_count), 76);
    }

    #[test]
    #[should_panic(expected = "one colour is needed per entity")]
    fn body_data_rejects_missing_colours() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        body_data(&entities, &[], &Trails::new(0.0));
    }

    #[test]
    #[should_panic(expected = "pixels_per_mm must be finite and positive")]
    fn params_rejects_a_zero_density() {
        let viewport = Viewport::fit(&[], 800.0, 600.0);
        params(&viewport, &settings(), 0.0, 0, 0);
    }
}
