//! Builds the triangles that draw the bodies: a dot for each body and an arrow for its velocity.

use gravity::entity::Entity;
use gravity::scene_file::ViewerSettings;

use crate::viewport::Viewport;

/// Number of triangles that make up a dot's rim.
const DOT_SEGMENTS: usize = 48;

/// Triangle vertices in one dot: a fan of [`DOT_SEGMENTS`] triangles.
const DOT_VERTEX_COUNT: usize = 3 * DOT_SEGMENTS;
/// Triangle vertices in a full arrow: two shaft triangles and one head triangle.
const ARROW_VERTEX_COUNT: usize = 9;

/// A coloured vertex in Vulkan normalised device coordinates.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex {
    /// Position in normalised device coordinates.
    pub position: [f32; 2],
    /// Colour in linear RGB.
    pub color: [f32; 3],
}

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

/// Appends one triangle to `out`, given its corners in pixels.
fn push_triangle(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    corners: [(f64, f64); 3],
    color: [f32; 3],
) {
    for corner in corners {
        out.push(Vertex {
            position: viewport.to_ndc(corner),
            color,
        });
    }
}

/// Appends a filled circle of `radius` pixels around `centre` as a triangle list.
fn push_dot(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    centre: (f64, f64),
    radius: f64,
    color: [f32; 3],
) {
    let rim = |i: usize| {
        let angle = std::f64::consts::TAU * i as f64 / DOT_SEGMENTS as f64;
        (
            centre.0 + radius * angle.cos(),
            centre.1 + radius * angle.sin(),
        )
    };
    for i in 0..DOT_SEGMENTS {
        push_triangle(out, viewport, [centre, rim(i), rim(i + 1)], color);
    }
}

/// The radius of a body's dot, in pixels.
fn dot_radius(settings: &ViewerSettings, pixels_per_mm: f64) -> f64 {
    settings.dot_diameter_mm / 2.0 * pixels_per_mm
}

/// Appends a velocity arrow for one body to `out`.
///
/// The arrow starts on the rim of the dot at `centre` and points along the velocity in pixel
/// space, which flips y. Its length to the tip is the speed times
/// [`ViewerSettings::arrow_seconds`] times the viewport scale. An arrow shorter than its head has
/// the head scaled down and no shaft. A zero or non-finite velocity draws nothing.
fn push_arrow(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    centre: (f64, f64),
    body: &Entity,
    pixels_per_mm: f64,
    color: [f32; 3],
    settings: &ViewerSettings,
) {
    let rim_radius = dot_radius(settings, pixels_per_mm);
    if !(body.v_x.is_finite() && body.v_y.is_finite()) {
        return;
    }
    let speed = (body.v_x * body.v_x + body.v_y * body.v_y).sqrt();
    if speed == 0.0 {
        return;
    }
    let length = speed * settings.arrow_seconds * viewport.scale();
    if !(length.is_finite() && length > 0.0) {
        return;
    }

    // Unit direction in pixel space, where y points down.
    let dir = (body.v_x / speed, -body.v_y / speed);
    let perp = (-dir.1, dir.0);
    let start = (centre.0 + dir.0 * rim_radius, centre.1 + dir.1 * rim_radius);
    let tip = (start.0 + dir.0 * length, start.1 + dir.1 * length);

    let head_length = settings.arrow_head_length_mm * pixels_per_mm;
    let head_half_width = settings.arrow_head_width_mm / 2.0 * pixels_per_mm;
    let shaft_half_width = settings.arrow_shaft_width_mm / 2.0 * pixels_per_mm;

    let offset = |p: (f64, f64), along: f64, across: f64| {
        (
            p.0 + dir.0 * along + perp.0 * across,
            p.1 + dir.1 * along + perp.1 * across,
        )
    };

    if length < head_length {
        // Too short for a full head: scale the head down to the arrow's length, with no shaft.
        let k = length / head_length;
        let base = start;
        push_triangle(
            out,
            viewport,
            [
                tip,
                offset(base, 0.0, head_half_width * k),
                offset(base, 0.0, -head_half_width * k),
            ],
            color,
        );
        return;
    }

    let neck_along = length - head_length;
    let shaft_start_pos = (
        offset(start, 0.0, shaft_half_width),
        offset(start, 0.0, -shaft_half_width),
    );
    let shaft_end = (
        offset(start, neck_along, shaft_half_width),
        offset(start, neck_along, -shaft_half_width),
    );
    push_triangle(
        out,
        viewport,
        [shaft_start_pos.0, shaft_start_pos.1, shaft_end.1],
        color,
    );
    push_triangle(
        out,
        viewport,
        [shaft_start_pos.0, shaft_end.1, shaft_end.0],
        color,
    );

    push_triangle(
        out,
        viewport,
        [
            tip,
            offset(start, neck_along, head_half_width),
            offset(start, neck_along, -head_half_width),
        ],
        color,
    );
}

/// Builds the triangle list that draws `entities` in `viewport`.
///
/// Every body's dot comes first, then every arrow, so no dot hides an arrow. Each body has a
/// filled circle of `settings.dot_diameter_mm` millimetres at `pixels_per_mm` physical pixels per
/// millimetre, and a velocity arrow in the same colour. Body `i` uses the sRGB colour
/// `colors[i]`.
///
/// # Panics
///
/// Panics if `pixels_per_mm` is not finite and positive, or if `entities` and `colors` have
/// different lengths.
pub fn build(
    entities: &[Entity],
    colors: &[[u8; 3]],
    viewport: &Viewport,
    settings: &ViewerSettings,
    pixels_per_mm: f64,
) -> Vec<Vertex> {
    assert_eq!(
        entities.len(),
        colors.len(),
        "one colour is needed per entity"
    );
    assert!(
        pixels_per_mm.is_finite() && pixels_per_mm > 0.0,
        "pixels_per_mm must be finite and positive, got {pixels_per_mm}"
    );
    let dot_radius = dot_radius(settings, pixels_per_mm);

    let mut dots = Vec::with_capacity(entities.len() * DOT_VERTEX_COUNT);
    let mut arrows = Vec::with_capacity(entities.len() * ARROW_VERTEX_COUNT);
    for (body, &color) in entities.iter().zip(colors) {
        let color = linear_rgb(color);
        let centre = viewport.to_pixels(body.x, body.y);
        push_dot(&mut dots, viewport, centre, dot_radius, color);
        push_arrow(
            &mut arrows,
            viewport,
            centre,
            body,
            pixels_per_mm,
            color,
            settings,
        );
    }

    dots.extend(arrows);
    dots
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts that `actual` is within the absolute tolerance `tol` of `expected`.
    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (tolerance {tol})"
        );
    }

    const WIDTH: f64 = 1000.0;
    const HEIGHT: f64 = 800.0;
    /// A display density of 96 dpi, as used by default.
    const PIXELS_PER_MM: f64 = 96.0 / 25.4;

    /// Converts an NDC vertex position back to pixels in the test window.
    fn to_px(ndc: [f32; 2]) -> (f64, f64) {
        (
            (f64::from(ndc[0]) + 1.0) * WIDTH / 2.0,
            (f64::from(ndc[1]) + 1.0) * HEIGHT / 2.0,
        )
    }

    fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
        ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
    }

    /// A viewport that fits `entities` into the test window.
    fn viewport_for(entities: &[Entity]) -> Viewport {
        Viewport::fit(entities, WIDTH, HEIGHT)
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
        }
    }

    /// Builds the scene with every body in white and the test settings, for tests of the geometry
    /// alone.
    fn build_white(entities: &[Entity], viewport: &Viewport, pixels_per_mm: f64) -> Vec<Vertex> {
        let colors = vec![[0xFF; 3]; entities.len()];
        build(entities, &colors, viewport, &settings(), pixels_per_mm)
    }

    #[test]
    fn dot_has_exactly_four_millimetre_diameter() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        let vp = viewport_for(&entities);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);
        let centre = vp.to_pixels(0.0, 0.0);

        assert_eq!(vertices.len(), DOT_VERTEX_COUNT);
        let expected_radius = 2.0 * PIXELS_PER_MM;
        for triangle in vertices.as_chunks::<3>().0 {
            // Each triangle is (centre, rim, rim).
            assert_close(distance(to_px(triangle[0].position), centre), 0.0, 1e-3);
            for rim in &triangle[1..] {
                assert_close(distance(to_px(rim.position), centre), expected_radius, 1e-3);
            }
        }

        // The rim has vertices at exactly opposite points, so the diameter is 4 mm.
        let rim_0 = to_px(vertices[1].position);
        let rim_half = to_px(vertices[3 * (DOT_SEGMENTS / 2) + 1].position);
        assert_close(distance(rim_0, rim_half), 4.0 * PIXELS_PER_MM, 1e-3);
    }

    #[test]
    fn dot_diameter_scales_with_pixels_per_mm() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        let vp = viewport_for(&entities);
        let vertices = build_white(&entities, &vp, 10.0);
        let centre = vp.to_pixels(0.0, 0.0);

        let rim = to_px(vertices[1].position);
        assert_close(distance(rim, centre), 20.0, 1e-3);
    }

    #[test]
    fn changed_dot_diameter_changes_the_dot_radius() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        let vp = viewport_for(&entities);
        let colors = [[0xFF; 3]];
        let wide = ViewerSettings {
            dot_diameter_mm: 6.0,
            ..settings()
        };
        let vertices = build(&entities, &colors, &vp, &wide, PIXELS_PER_MM);
        let centre = vp.to_pixels(0.0, 0.0);

        let rim = to_px(vertices[1].position);
        assert_close(distance(rim, centre), 3.0 * PIXELS_PER_MM, 1e-3);
    }

    #[test]
    fn zero_velocity_draws_no_arrow() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0), body_at(1.0, 1.0, 0.0, 0.0)];
        let vp = viewport_for(&entities);

        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        assert_eq!(vertices.len(), 2 * DOT_VERTEX_COUNT);
    }

    #[test]
    fn non_finite_velocity_draws_no_arrow() {
        for v in [f64::NAN, f64::INFINITY] {
            let entities = vec![body_at(0.0, 0.0, v, 1.0)];
            let vp = viewport_for(&entities);

            let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

            assert_eq!(vertices.len(), DOT_VERTEX_COUNT, "velocity {v}");
        }
    }

    /// The arrow vertices of a single body, which come after its dot.
    fn arrow_of(vertices: &[Vertex]) -> &[Vertex] {
        &vertices[DOT_VERTEX_COUNT..]
    }

    /// The pixel position of the tip, the arrow vertex furthest along `direction`.
    fn tip_of(arrow: &[Vertex], direction: (f64, f64)) -> (f64, f64) {
        arrow
            .iter()
            .map(|v| to_px(v.position))
            .max_by(|a, b| {
                let pa = a.0 * direction.0 + a.1 * direction.1;
                let pb = b.0 * direction.0 + b.1 * direction.1;
                pa.total_cmp(&pb)
            })
            .expect("arrow has vertices")
    }

    #[test]
    fn rightward_velocity_points_right() {
        let entities = vec![body_at(0.0, 0.0, 1e-4, 0.0)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        let tip = tip_of(arrow_of(&vertices), (1.0, 0.0));
        assert!(
            tip.0 > centre.0,
            "tip {tip:?} should be right of {centre:?}"
        );
        assert_close(tip.1, centre.1, 1e-3);
    }

    #[test]
    fn upward_velocity_points_up_on_screen() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 1e-4)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        // Up on screen is smaller pixel y.
        let tip = tip_of(arrow_of(&vertices), (0.0, -1.0));
        assert!(tip.1 < centre.1, "tip {tip:?} should be above {centre:?}");
        assert_close(tip.0, centre.0, 1e-3);
    }

    #[test]
    fn arrow_length_matches_speed_and_scale() {
        let entities = vec![body_at(0.0, 0.0, 1e-4, 0.0)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        let speed = 1e-4;
        let length = speed * settings().arrow_seconds * vp.scale();
        let rim_radius = 2.0 * PIXELS_PER_MM;
        let tip = tip_of(arrow_of(&vertices), (1.0, 0.0));
        // The arrow starts on the rim and its length is measured to the tip.
        assert_close(tip.0 - centre.0, rim_radius + length, 1e-3);
    }

    #[test]
    fn changed_arrow_seconds_changes_the_arrow_length() {
        let entities = vec![body_at(0.0, 0.0, 1e-4, 0.0)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let colors = [[0xFF; 3]];
        let short = ViewerSettings {
            arrow_seconds: 10_000.0,
            ..settings()
        };
        let vertices = build(&entities, &colors, &vp, &short, PIXELS_PER_MM);

        let speed = 1e-4;
        let length = speed * 10_000.0 * vp.scale();
        let rim_radius = 2.0 * PIXELS_PER_MM;
        let tip = tip_of(arrow_of(&vertices), (1.0, 0.0));
        assert_close(tip.0 - centre.0, rim_radius + length, 1e-3);
    }

    #[test]
    fn arrow_starts_on_the_rim() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 1e-4)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        // The shaft's base corners are the first two vertices of the arrow. Their midpoint is the
        // start of the arrow, which lies on the rim of the dot.
        let arrow = arrow_of(&vertices);
        let a = to_px(arrow[0].position);
        let b = to_px(arrow[1].position);
        let base_mid = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
        assert_close(distance(base_mid, centre), 2.0 * PIXELS_PER_MM, 1e-3);
    }

    #[test]
    fn short_arrow_has_only_a_scaled_head() {
        // A length of half the head: no shaft, and the head is halved in width too.
        let s = settings();
        let head_length_px = s.arrow_head_length_mm * PIXELS_PER_MM;
        let scale_probe = viewport_for(&[body_at(0.0, 0.0, 0.0, 0.0)]).scale();
        let speed = 0.5 * head_length_px / (s.arrow_seconds * scale_probe);
        let entities = vec![body_at(0.0, 0.0, speed, 0.0)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        let arrow = arrow_of(&vertices);
        assert_eq!(arrow.len(), 3, "a short arrow draws only its head");
        let rim_radius = 2.0 * PIXELS_PER_MM;
        let tip = to_px(arrow[0].position);
        assert_close(tip.0 - centre.0, rim_radius + 0.5 * head_length_px, 1e-3);
        let base_a = to_px(arrow[1].position);
        let base_b = to_px(arrow[2].position);
        assert_close((base_a.0 + base_b.0) / 2.0, centre.0 + rim_radius, 1e-3);
        assert_close(
            distance(base_a, base_b),
            0.5 * s.arrow_head_width_mm * PIXELS_PER_MM,
            1e-3,
        );
    }

    #[test]
    fn long_arrow_has_shaft_and_full_head() {
        let entities = vec![body_at(0.0, 0.0, 1e-4, 0.0)];
        let vp = viewport_for(&entities);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        let arrow = arrow_of(&vertices);
        assert_eq!(arrow.len(), ARROW_VERTEX_COUNT);
        // Vertices 0..6 are the shaft, then the head's tip and its two base corners.
        let head_base_a = to_px(arrow[7].position);
        let head_base_b = to_px(arrow[8].position);
        assert_close(
            distance(head_base_a, head_base_b),
            settings().arrow_head_width_mm * PIXELS_PER_MM,
            1e-3,
        );
    }

    #[test]
    fn dots_are_drawn_before_arrows() {
        let entities = vec![
            body_at(-1.0, 0.0, 1e-4, 0.0),
            body_at(1.0, 0.0, 0.0, 0.0),
            body_at(0.0, 1.0, 0.0, 1e-4),
        ];
        let vp = viewport_for(&entities);
        let vertices = build_white(&entities, &vp, PIXELS_PER_MM);

        let dots = 3 * DOT_VERTEX_COUNT;
        // Dot fans start at each body's centre, so each block's first vertex is a centre.
        for (i, body) in entities.iter().enumerate() {
            let centre = vp.to_pixels(body.x, body.y);
            let first = to_px(vertices[i * DOT_VERTEX_COUNT].position);
            assert_close(distance(first, centre), 0.0, 1e-3);
        }
        // Arrows follow all dots: body 0 moves and body 1 is at rest, so one arrow is drawn
        // for body 0 and one for body 2, 9 vertices each.
        assert_eq!(vertices.len(), dots + 2 * ARROW_VERTEX_COUNT);
    }

    #[test]
    fn each_body_uses_its_own_colour_on_its_dot_and_arrow() {
        let entities = vec![body_at(0.0, 0.0, 1e-4, 0.0), body_at(1.0, 0.0, 1e-4, 0.0)];
        let colors = [[0xE6, 0x9F, 0x00], [0x56, 0xB4, 0xE9]];
        let vp = viewport_for(&entities);
        let vertices = build(&entities, &colors, &vp, &settings(), PIXELS_PER_MM);

        let (dots, arrows) = vertices.split_at(2 * DOT_VERTEX_COUNT);
        for (i, &color) in colors.iter().enumerate() {
            let expected = linear_rgb(color);
            let dot = &dots[i * DOT_VERTEX_COUNT..][..DOT_VERTEX_COUNT];
            let arrow = &arrows[i * ARROW_VERTEX_COUNT..][..ARROW_VERTEX_COUNT];
            assert!(dot.iter().chain(arrow).all(|v| v.color == expected));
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
}
