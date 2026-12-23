//! Builds the triangles that draw the bodies: a fading trail behind each, a dot for each body and an
//! arrow for its velocity.

use gravity::entity::Entity;
use gravity::scene_file::ViewerSettings;

use crate::trails::{TrailSample, Trails};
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

/// Appends one triangle to `out`, given its corners in pixels, each with its own colour.
fn push_coloured_triangle(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    corners: [((f64, f64), [f32; 3]); 3],
) {
    for (corner, color) in corners {
        out.push(Vertex {
            position: viewport.to_ndc(corner),
            color,
        });
    }
}

/// Appends one triangle to `out`, given its corners in pixels, all in one colour.
fn push_triangle(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    corners: [(f64, f64); 3],
    color: [f32; 3],
) {
    push_coloured_triangle(out, viewport, corners.map(|corner| (corner, color)));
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

/// The colour of a trail at `age` simulated seconds: the body's colour at age zero, blending
/// linearly towards `background` at `seconds` and older. Blending is done in linear RGB.
fn trail_color(body: [f32; 3], background: [f32; 3], age: f64, seconds: f64) -> [f32; 3] {
    let t = if seconds > 0.0 {
        (age / seconds).clamp(0.0, 1.0) as f32
    } else {
        1.0
    };
    std::array::from_fn(|k| body[k] + (background[k] - body[k]) * t)
}

/// Appends the quad for one trail segment from `from` to `to`, in pixels, to `out`.
///
/// The quad is `2 * half_width` pixels wide and centred on the segment. Its `from` end has colour
/// `from_color` and its `to` end has `to_color`. A segment with zero length, or with a non-finite
/// end, draws nothing.
fn push_segment(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    from: ((f64, f64), [f32; 3]),
    to: ((f64, f64), [f32; 3]),
    half_width: f64,
) {
    let (from, from_color) = from;
    let (to, to_color) = to;
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let length = (dx * dx + dy * dy).sqrt();
    if !(length.is_finite() && length > 0.0) {
        return;
    }
    // The unit normal to the segment, scaled to half the width.
    let across = (-dy / length * half_width, dx / length * half_width);
    let corner = |p: (f64, f64), sign: f64| (p.0 + sign * across.0, p.1 + sign * across.1);
    let from_plus = (corner(from, 1.0), from_color);
    let from_minus = (corner(from, -1.0), from_color);
    let to_plus = (corner(to, 1.0), to_color);
    let to_minus = (corner(to, -1.0), to_color);
    push_coloured_triangle(out, viewport, [from_plus, to_plus, to_minus]);
    push_coloured_triangle(out, viewport, [from_plus, to_minus, from_minus]);
}

/// Appends the trails of all bodies to `out`, as quads, fading from each body's colour to the
/// background.
///
/// The trail of each body is made of segments between the kept samples and, last, the bodies'
/// current `entities`. The outer loop is over the time segments, oldest first, and the inner loop
/// is over the bodies, so that newer, brighter segments cover older, fainter ones. The renderer
/// does not blend.
fn push_trails(
    out: &mut Vec<Vertex>,
    viewport: &Viewport,
    trails: &Trails,
    entities: &[Entity],
    colors: &[[f32; 3]],
    settings: &ViewerSettings,
    pixels_per_mm: f64,
) {
    let background = linear_rgb(settings.background);
    let half_width = settings.trail_width_mm / 2.0 * pixels_per_mm;
    let seconds = trails.seconds();

    let current: Vec<(f64, f64)> = entities.iter().map(|e| (e.x, e.y)).collect();
    let samples: Vec<TrailSample> = trails.samples().collect();
    // Each level is the bodies' positions at one time, from the oldest sample to the current one.
    let mut levels: Vec<(f64, &[(f64, f64)])> = samples
        .iter()
        .map(|sample| (sample.age, sample.positions))
        .collect();
    levels.push((0.0, current.as_slice()));

    for pair in levels.windows(2) {
        let (from_age, from_positions) = pair[0];
        let (to_age, to_positions) = pair[1];
        for (i, &body) in colors.iter().enumerate() {
            let (Some(&from), Some(&to)) = (from_positions.get(i), to_positions.get(i)) else {
                continue;
            };
            let from_color = trail_color(body, background, from_age, seconds);
            let to_color = trail_color(body, background, to_age, seconds);
            push_segment(
                out,
                viewport,
                (viewport.to_pixels(from.0, from.1), from_color),
                (viewport.to_pixels(to.0, to.1), to_color),
                half_width,
            );
        }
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
/// The trails come first, then every body's dot, then every arrow, so that the dots and arrows
/// cover the trails and no dot hides an arrow. Each body has a filled circle of
/// `settings.dot_diameter_mm` millimetres at `pixels_per_mm` physical pixels per millimetre, and a
/// velocity arrow in the same colour. Body `i` uses the sRGB colour `colors[i]`. The trails are
/// those of `trails`, which ends at the bodies' current positions in `entities`.
///
/// # Panics
///
/// Panics if `pixels_per_mm` is not finite and positive, or if `entities` and `colors` have
/// different lengths.
pub fn build(
    entities: &[Entity],
    colors: &[[u8; 3]],
    trails: &Trails,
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
    let linear: Vec<[f32; 3]> = colors.iter().map(|&color| linear_rgb(color)).collect();

    let mut out = Vec::with_capacity(entities.len() * (DOT_VERTEX_COUNT + ARROW_VERTEX_COUNT));
    push_trails(
        &mut out,
        viewport,
        trails,
        entities,
        &linear,
        settings,
        pixels_per_mm,
    );
    let mut arrows = Vec::with_capacity(entities.len() * ARROW_VERTEX_COUNT);
    for (body, &color) in entities.iter().zip(&linear) {
        let centre = viewport.to_pixels(body.x, body.y);
        push_dot(&mut out, viewport, centre, dot_radius, color);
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

    out.extend(arrows);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trails::Trails;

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
            trail_seconds: 30_000.0,
            trail_width_mm: 0.5,
            viewport: None,
        }
    }

    /// Builds the scene with every body in white, no trails and the test settings, for tests of the
    /// geometry alone.
    fn build_white(entities: &[Entity], viewport: &Viewport, pixels_per_mm: f64) -> Vec<Vertex> {
        let colors = vec![[0xFF; 3]; entities.len()];
        let trails = Trails::new(0.0);
        build(
            entities,
            &colors,
            &trails,
            viewport,
            &settings(),
            pixels_per_mm,
        )
    }

    /// Trails that record `before` at time zero and `after` one simulated second later, so that
    /// each body has one segment from its `before` to its `after` position.
    fn trails_between(before: &[Entity], after: &[Entity], seconds: f64) -> Trails {
        let mut trails = Trails::new(seconds);
        trails.start(before);
        trails.advance(1.0, after);
        trails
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
        let vertices = build(
            &entities,
            &colors,
            &Trails::new(0.0),
            &vp,
            &wide,
            PIXELS_PER_MM,
        );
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
        let vertices = build(
            &entities,
            &colors,
            &Trails::new(0.0),
            &vp,
            &short,
            PIXELS_PER_MM,
        );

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
        let vertices = build(
            &entities,
            &colors,
            &Trails::new(0.0),
            &vp,
            &settings(),
            PIXELS_PER_MM,
        );

        let (dots, arrows) = vertices.split_at(2 * DOT_VERTEX_COUNT);
        for (i, &color) in colors.iter().enumerate() {
            let expected = linear_rgb(color);
            let dot = &dots[i * DOT_VERTEX_COUNT..][..DOT_VERTEX_COUNT];
            let arrow = &arrows[i * ARROW_VERTEX_COUNT..][..ARROW_VERTEX_COUNT];
            assert!(dot.iter().chain(arrow).all(|v| v.color == expected));
        }
    }

    #[test]
    fn no_trail_vertices_when_trails_are_empty() {
        let entities = vec![body_at(0.0, 0.0, 0.0, 0.0), body_at(1.0, 1.0, 0.0, 0.0)];
        let vp = viewport_for(&entities);
        let colors = [[0xFF; 3]; 2];
        let trails = Trails::new(30_000.0);

        let vertices = build(&entities, &colors, &trails, &vp, &settings(), PIXELS_PER_MM);

        assert_eq!(vertices.len(), 2 * DOT_VERTEX_COUNT);
    }

    #[test]
    fn trail_vertices_come_before_the_dots() {
        let before = vec![body_at(-1.0, 0.0, 0.0, 0.0)];
        let after = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        let vp = viewport_for(&after);
        let trails = trails_between(&before, &after, 30_000.0);

        let vertices = build(
            &after,
            &[[0xFF; 3]],
            &trails,
            &vp,
            &settings(),
            PIXELS_PER_MM,
        );

        // One quad of six vertices for the trail, then the dot, whose first vertex is its centre.
        assert_eq!(vertices.len(), 6 + DOT_VERTEX_COUNT);
        let centre = to_px(vertices[6].position);
        assert_close(distance(centre, vp.to_pixels(0.0, 0.0)), 0.0, 1e-3);
    }

    #[test]
    fn trail_quad_is_as_wide_as_the_setting_and_centred_on_the_segment() {
        let before = vec![body_at(-1.0, 0.0, 0.0, 0.0)];
        let after = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        let vp = viewport_for(&after);
        let trails = trails_between(&before, &after, 30_000.0);

        let vertices = build(
            &after,
            &[[0xFF; 3]],
            &trails,
            &vp,
            &settings(),
            PIXELS_PER_MM,
        );

        let width = settings().trail_width_mm * PIXELS_PER_MM;
        // The quad's corners are [from+, to+, to-, from+, to-, from-].
        assert_close(
            distance(to_px(vertices[0].position), to_px(vertices[5].position)),
            width,
            1e-3,
        );
        let from = vp.to_pixels(-1.0, 0.0);
        let to = vp.to_pixels(0.0, 0.0);
        let middle = (
            (to_px(vertices[0].position).0 + to_px(vertices[2].position).0) / 2.0,
            (to_px(vertices[0].position).1 + to_px(vertices[2].position).1) / 2.0,
        );
        assert_close(distance(middle, ((from.0 + to.0) / 2.0, from.1)), 0.0, 1e-3);
    }

    #[test]
    fn trail_is_the_body_colour_at_age_zero_and_the_background_at_trail_seconds() {
        let before = vec![body_at(-1.0, 0.0, 0.0, 0.0)];
        let after = vec![body_at(0.0, 0.0, 0.0, 0.0)];
        let vp = viewport_for(&after);
        // The sample is one second old, which is the whole trail length.
        let trails = trails_between(&before, &after, 1.0);
        let body = [0xE6, 0x9F, 0x00];

        let vertices = build(&after, &[body], &trails, &vp, &settings(), PIXELS_PER_MM);

        // The `from` end is at the trail's full length, so it has the background colour, and the
        // `to` end is the current position, so it has the body's colour.
        let background = linear_rgb(settings().background);
        for (got, want) in vertices[0].color.iter().zip(background) {
            assert_close(f64::from(*got), f64::from(want), 1e-6);
        }
        assert_eq!(vertices[1].color, linear_rgb(body));
    }

    #[test]
    fn trail_segments_are_drawn_oldest_first_then_by_body() {
        let levels = [
            vec![body_at(-1.0, 0.0, 0.0, 0.0), body_at(1.0, 0.0, 0.0, 0.0)],
            vec![body_at(-0.5, 0.0, 0.0, 0.0), body_at(1.5, 0.5, 0.0, 0.0)],
            vec![body_at(0.0, 0.0, 0.0, 0.0), body_at(2.0, 1.0, 0.0, 0.0)],
        ];
        let current = &levels[2];
        let vp = viewport_for(current);
        let mut trails = Trails::new(10.0);
        trails.start(&levels[0]);
        trails.advance(1.0, &levels[1]);
        trails.advance(1.0, &levels[2]);
        let colors = [[0xE6, 0x9F, 0x00], [0x56, 0xB4, 0xE9]];

        let vertices = build(current, &colors, &trails, &vp, &settings(), PIXELS_PER_MM);

        // Blocks of six vertices: segment 0 for body 0 and body 1, then segment 1 for both.
        let block = |k: usize| &vertices[6 * k..6 * k + 6];
        let mut expected = Vec::new();
        for segment in 0..2 {
            for (from, to) in levels[segment].iter().zip(&levels[segment + 1]) {
                let a = vp.to_pixels(from.x, from.y);
                let b = vp.to_pixels(to.x, to.y);
                expected.push(((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0));
            }
        }
        for (k, want) in expected.iter().enumerate() {
            let (a, b) = (to_px(block(k)[0].position), to_px(block(k)[2].position));
            let middle = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
            assert_close(distance(middle, *want), 0.0, 1e-3);
        }
        assert_eq!(vertices.len(), 4 * 6 + 2 * DOT_VERTEX_COUNT);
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
