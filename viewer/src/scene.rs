//! Builds the triangles that draw the bodies: a dot for each body and an arrow for its velocity.

use gravity::entity::Entity;

use crate::viewport::Viewport;

/// Diameter of a body's dot, in millimetres.
const DOT_DIAMETER_MM: f64 = 4.0;
/// Number of triangles that make up a dot's rim.
const DOT_SEGMENTS: usize = 48;
/// Simulated seconds that a velocity arrow spans in length.
///
/// An arrow's tip is where its body would be after this many simulated seconds at its present
/// velocity. At the viewer's time scale of 1,500 simulated seconds per real second, that is about
/// 13 real seconds.
pub const ARROW_SECONDS: f64 = 20_000.0;
/// Width of an arrow's shaft, in millimetres.
const SHAFT_WIDTH_MM: f64 = 0.3;
/// Length of an arrow's head, in millimetres.
const HEAD_LENGTH_MM: f64 = 1.5;
/// Width of an arrow's head, in millimetres.
const HEAD_WIDTH_MM: f64 = 1.2;

/// Triangle vertices in one dot: a fan of [`DOT_SEGMENTS`] triangles.
const DOT_VERTEX_COUNT: usize = 3 * DOT_SEGMENTS;
/// Triangle vertices in a full arrow: two shaft triangles and one head triangle.
const ARROW_VERTEX_COUNT: usize = 9;

/// Colour-blind-safe sRGB colours, readable on a near-black background: Okabe-Ito orange, sky
/// blue and bluish green.
const PALETTE_SRGB: [[u8; 3]; 3] = [[0xE6, 0x9F, 0x00], [0x56, 0xB4, 0xE9], [0x00, 0x9E, 0x73]];

/// Hue step between generated colours, in degrees. The golden angle spreads hues evenly.
const GOLDEN_ANGLE_DEG: f64 = 137.507_764_050_037_85;
/// Saturation of generated colours.
const GENERATED_SATURATION: f64 = 0.7;
/// Value (brightness) of generated colours.
const GENERATED_VALUE: f64 = 1.0;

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

/// Converts a hue in degrees, with the given saturation and value, to sRGB in `0..=1`.
fn hsv_to_srgb(hue_deg: f64, saturation: f64, value: f64) -> [f64; 3] {
    let h = hue_deg.rem_euclid(360.0) / 60.0;
    let chroma = value * saturation;
    let x = chroma * (1.0 - ((h % 2.0) - 1.0).abs());
    let m = value - chroma;
    let (r, g, b) = match h as u32 {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    [r + m, g + m, b + m]
}

/// Returns the linear RGB colour of the body at `index`.
///
/// The first bodies take the palette. Later bodies take hues spaced by the golden angle, so no
/// two bodies share a colour.
pub fn body_color(index: usize) -> [f32; 3] {
    let srgb = match PALETTE_SRGB.get(index) {
        Some(&[r, g, b]) => [r, g, b].map(|c| f64::from(c) / 255.0),
        None => {
            let generated = (index - PALETTE_SRGB.len()) as f64;
            hsv_to_srgb(
                generated * GOLDEN_ANGLE_DEG,
                GENERATED_SATURATION,
                GENERATED_VALUE,
            )
        }
    };
    srgb.map(|c| srgb_to_linear(c) as f32)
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

/// Appends a velocity arrow for one body to `out`.
///
/// The arrow starts on the rim of the dot at `centre` and points along the velocity in pixel
/// space, which flips y. Its length to the tip is the speed times [`ARROW_SECONDS`] times the
/// viewport scale. An arrow shorter than its head has the head scaled down and no shaft. A
/// zero or non-finite velocity draws nothing.
fn push_arrow(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    centre: (f64, f64),
    rim_radius: f64,
    body: &Entity,
    pixels_per_mm: f64,
    color: [f32; 3],
) {
    if !(body.v_x.is_finite() && body.v_y.is_finite()) {
        return;
    }
    let speed = (body.v_x * body.v_x + body.v_y * body.v_y).sqrt();
    if speed == 0.0 {
        return;
    }
    let length = speed * ARROW_SECONDS * viewport.scale();
    if !(length.is_finite() && length > 0.0) {
        return;
    }

    // Unit direction in pixel space, where y points down.
    let dir = (body.v_x / speed, -body.v_y / speed);
    let perp = (-dir.1, dir.0);
    let start = (centre.0 + dir.0 * rim_radius, centre.1 + dir.1 * rim_radius);
    let tip = (start.0 + dir.0 * length, start.1 + dir.1 * length);

    let head_length = HEAD_LENGTH_MM * pixels_per_mm;
    let head_half_width = HEAD_WIDTH_MM / 2.0 * pixels_per_mm;
    let shaft_half_width = SHAFT_WIDTH_MM / 2.0 * pixels_per_mm;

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
/// filled circle of 4 mm diameter at `pixels_per_mm` physical pixels per millimetre, and a
/// velocity arrow in the same colour. Body `i` uses [`body_color`]`(i)`.
///
/// # Panics
///
/// Panics if `pixels_per_mm` is not finite and positive.
pub fn build(entities: &[Entity], viewport: &Viewport, pixels_per_mm: f64) -> Vec<Vertex> {
    assert!(
        pixels_per_mm.is_finite() && pixels_per_mm > 0.0,
        "pixels_per_mm must be finite and positive, got {pixels_per_mm}"
    );
    let dot_radius = DOT_DIAMETER_MM / 2.0 * pixels_per_mm;

    let mut dots = Vec::with_capacity(entities.len() * DOT_VERTEX_COUNT);
    let mut arrows = Vec::with_capacity(entities.len() * ARROW_VERTEX_COUNT);
    for (i, body) in entities.iter().enumerate() {
        let color = body_color(i);
        let centre = viewport.to_pixels(body.x, body.y);
        push_dot(&mut dots, viewport, centre, dot_radius, color);
        push_arrow(
            &mut arrows,
            viewport,
            centre,
            dot_radius,
            body,
            pixels_per_mm,
            color,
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

    #[test]
    fn dot_has_exactly_four_millimetre_diameter() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        let vp = viewport_for(&entities);
        let vertices = build(&entities, &vp, PIXELS_PER_MM);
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
        let vertices = build(&entities, &vp, 10.0);
        let centre = vp.to_pixels(0.0, 0.0);

        let rim = to_px(vertices[1].position);
        assert_close(distance(rim, centre), 20.0, 1e-3);
    }

    #[test]
    fn zero_velocity_draws_no_arrow() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0), body_at(1.0, 1.0, 0.0, 0.0)];
        let vp = viewport_for(&entities);

        let vertices = build(&entities, &vp, PIXELS_PER_MM);

        assert_eq!(vertices.len(), 2 * DOT_VERTEX_COUNT);
    }

    #[test]
    fn non_finite_velocity_draws_no_arrow() {
        for v in [f64::NAN, f64::INFINITY] {
            let entities = vec![body_at(0.0, 0.0, v, 1.0)];
            let vp = viewport_for(&entities);

            let vertices = build(&entities, &vp, PIXELS_PER_MM);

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
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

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
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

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
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

        let speed = 1e-4;
        let length = speed * ARROW_SECONDS * vp.scale();
        let rim_radius = 2.0 * PIXELS_PER_MM;
        let tip = tip_of(arrow_of(&vertices), (1.0, 0.0));
        // The arrow starts on the rim and its length is measured to the tip.
        assert_close(tip.0 - centre.0, rim_radius + length, 1e-3);
    }

    #[test]
    fn arrow_starts_on_the_rim() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 1e-4)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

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
        let head_length_px = HEAD_LENGTH_MM * PIXELS_PER_MM;
        let scale_probe = viewport_for(&[body_at(0.0, 0.0, 0.0, 0.0)]).scale();
        let speed = 0.5 * head_length_px / (ARROW_SECONDS * scale_probe);
        let entities = vec![body_at(0.0, 0.0, speed, 0.0)];
        let vp = viewport_for(&entities);
        let centre = vp.to_pixels(0.0, 0.0);
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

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
            0.5 * HEAD_WIDTH_MM * PIXELS_PER_MM,
            1e-3,
        );
    }

    #[test]
    fn long_arrow_has_shaft_and_full_head() {
        let entities = vec![body_at(0.0, 0.0, 1e-4, 0.0)];
        let vp = viewport_for(&entities);
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

        let arrow = arrow_of(&vertices);
        assert_eq!(arrow.len(), ARROW_VERTEX_COUNT);
        // Vertices 0..6 are the shaft, then the head's tip and its two base corners.
        let head_base_a = to_px(arrow[7].position);
        let head_base_b = to_px(arrow[8].position);
        assert_close(
            distance(head_base_a, head_base_b),
            HEAD_WIDTH_MM * PIXELS_PER_MM,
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
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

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
    fn body_colours_are_distinct_for_twenty_bodies() {
        let colours: Vec<[u32; 3]> = (0..20).map(|i| body_color(i).map(f32::to_bits)).collect();

        for (i, a) in colours.iter().enumerate() {
            for b in &colours[i + 1..] {
                assert_ne!(a, b, "two bodies share a colour");
            }
        }
    }

    #[test]
    fn palette_colours_are_linear_and_in_range() {
        for i in 0..PALETTE_SRGB.len() {
            for c in body_color(i) {
                assert!((0.0..=1.0).contains(&c), "channel {c} out of range");
            }
        }
        // Okabe-Ito orange: sRGB 0xE6 is about 0.791, which is about 0.807 in linear light.
        assert_close(
            f64::from(body_color(0)[0]),
            srgb_to_linear(0xE6 as f64 / 255.0),
            1e-6,
        );
    }

    #[test]
    fn generated_colours_are_in_range() {
        for i in 0..200 {
            for c in body_color(i) {
                assert!(
                    (0.0..=1.0).contains(&c),
                    "body {i} channel {c} out of range"
                );
            }
        }
    }

    #[test]
    fn each_body_uses_its_own_colour_on_its_dot() {
        let entities: Vec<Entity> = (0..20).map(|i| body_at(i as f64, 0.0, 0.0, 0.0)).collect();
        let vp = viewport_for(&entities);
        let vertices = build(&entities, &vp, PIXELS_PER_MM);

        for i in 0..entities.len() {
            assert_eq!(vertices[i * DOT_VERTEX_COUNT].color, body_color(i));
        }
    }

    #[test]
    fn srgb_to_linear_matches_reference_values() {
        assert_close(srgb_to_linear(0.0), 0.0, 1e-12);
        assert_close(srgb_to_linear(1.0), 1.0, 1e-12);
        // The sRGB midpoint 0.5 is about 0.214 in linear light.
        assert_close(srgb_to_linear(0.5), 0.214_041_14, 1e-6);
    }

    #[test]
    fn hsv_primaries() {
        assert_eq!(hsv_to_srgb(0.0, 1.0, 1.0), [1.0, 0.0, 0.0]);
        let green = hsv_to_srgb(120.0, 1.0, 1.0);
        assert_close(green[1], 1.0, 1e-12);
        assert_close(green[0], 0.0, 1e-12);
    }
}
