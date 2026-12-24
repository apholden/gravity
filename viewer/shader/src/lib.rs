//! Shaders for the gravity viewer, written in Rust and compiled to SPIR-V by rust-gpu.
//!
//! The CPU sends the bodies' state in model coordinates (metres, `y` up) in one storage buffer,
//! and the numbers that are the same for the whole frame in [`Params`]. The rest is done here:
//!
//! 1. The vertex shaders read the buffer and convert from metres to window pixels (`y` down).
//! 2. The tessellation shaders build the shapes in pixels: a quad for each trail segment, a fan
//!    for each dot, and a shaft and a head for each velocity arrow. They end in Vulkan normalised
//!    device coordinates, where `-1, -1` is the top left of the window.
//! 3. The fragment shader paints the interpolated colour.
//!
//! The viewer also depends on this crate, for [`Params`] and the layout of the buffer, so that the
//! two sides cannot disagree. The compiled module is committed as `viewer/src/shader.spv`; see the
//! viewer's documentation for how to regenerate it.
//!
//! # The buffer
//!
//! With `s` previous positions for each body, the buffer is an array of `f32` that holds:
//!
//! - the ages of the `s` previous positions, in simulated seconds, newest first;
//! - for each body, [`body_floats`]`(s)` numbers: its position (4), its velocity (2), its linear
//!   RGB colour (3), then its `s` previous positions (4 each), newest first.
//!
//! A position is four numbers, the high parts of `x` and `y` and then their low parts, from
//! [`split`]. The two parts together keep the precision that one `f32` would lose when the bodies
//! are far from the origin compared with the size of the view.

#![cfg_attr(target_arch = "spirv", no_std)]

use spirv_std::glam::{vec2, vec3, Vec2, Vec3, Vec4};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// The numbers in a position: high `x` and `y`, then low `x` and `y`.
const POSITION_FLOATS: usize = 4;
/// Where a body's velocity starts in its part of the buffer.
const VELOCITY_OFFSET: usize = POSITION_FLOATS;
/// Where a body's colour starts in its part of the buffer.
const COLOR_OFFSET: usize = VELOCITY_OFFSET + 2;
/// Where a body's previous positions start in its part of the buffer.
const HISTORY_OFFSET: usize = COLOR_OFFSET + 3;

/// The control points of a trail patch: the two ends of a segment.
pub const TRAIL_PATCH_POINTS: u32 = 2;
/// The control points of a dot or arrow patch: the body.
pub const BODY_PATCH_POINTS: u32 = 1;
/// The patches in an arrow: its shaft, then its head.
pub const ARROW_PATCHES: u32 = 2;

/// The segments along each side of the triangle that is bent into a dot, so that a dot's rim has
/// three times as many. Vulkan guarantees levels up to 64.
const DOT_SIDE_SEGMENTS: f32 = 16.0;

/// The numbers that are the same for the whole frame, sent as push constants.
///
/// The fields are in an order that leaves no padding, because the viewer sends the bytes as they
/// are. Vulkan guarantees room for 128 bytes. Lengths are in physical pixels, except where noted.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Params {
    /// The background, which trails fade to, in linear RGB. The fourth component is unused.
    pub background: Vec4,
    /// The high part of the model position at the centre of the window, in metres.
    pub centre_high: Vec2,
    /// The low part of the model position at the centre of the window, in metres.
    pub centre_low: Vec2,
    /// The window's width and height.
    pub window: Vec2,
    /// Pixels per metre.
    pub scale: f32,
    /// The simulated seconds that a trail spans.
    pub trail_seconds: f32,
    /// The simulated seconds that an arrow spans in length.
    pub arrow_seconds: f32,
    pub dot_radius: f32,
    pub trail_half_width: f32,
    pub shaft_half_width: f32,
    pub head_length: f32,
    pub head_half_width: f32,
    /// The number of bodies in the buffer.
    pub body_count: u32,
    /// The number of previous positions that the buffer holds for each body.
    pub sample_count: u32,
}

/// The numbers that each body takes in the buffer, with `samples` previous positions.
pub fn body_floats(samples: usize) -> usize {
    HISTORY_OFFSET + samples * POSITION_FLOATS
}

/// Splits `value` into a high and a low part, whose sum is much closer to it than one `f32`.
#[cfg(not(target_arch = "spirv"))]
pub fn split(value: f64) -> (f32, f32) {
    let high = value as f32;
    (high, (value - f64::from(high)) as f32)
}

/// Converts a model position in metres to pixels. The position and the window's centre are each in
/// a high and a low part. Subtracting part by part cancels what they share before it can round.
pub fn to_pixels(high: Vec2, low: Vec2, params: &Params) -> Vec2 {
    let metres = (high - params.centre_high) + (low - params.centre_low);
    params.window * 0.5 + vec2(metres.x, -metres.y) * params.scale
}

/// Converts a velocity in metres per second to the vector from an arrow's start to its tip.
fn arrow_vector(velocity: Vec2, params: &Params) -> Vec2 {
    vec2(velocity.x, -velocity.y) * (params.arrow_seconds * params.scale)
}

/// Converts pixels to the clip-space position that Vulkan takes from the last vertex stage.
fn to_clip(pixels: Vec2, params: &Params) -> Vec4 {
    let ndc = pixels / params.window * 2.0 - Vec2::ONE;
    Vec4::new(ndc.x, ndc.y, 0.0, 1.0)
}

/// Whether `length` is above zero and finite. It is false for NaN.
fn is_drawable(length: f32) -> bool {
    length > 0.0 && length <= f32::MAX
}

/// Whether both coordinates of `point` are finite.
fn is_finite(point: Vec2) -> bool {
    point.x.abs() <= f32::MAX && point.y.abs() <= f32::MAX
}

/// The colour of a trail at `age` seconds: the body's colour at age zero, blending linearly to the
/// background at `trail_seconds` and older.
fn trail_color(body: Vec3, age: f32, params: &Params) -> Vec3 {
    let background = vec3(
        params.background.x,
        params.background.y,
        params.background.z,
    );
    let t = (age / params.trail_seconds).clamp(0.0, 1.0);
    body + (background - body) * t
}

/// The point of a trail segment's quad at `along` and `across`, each in `0..=1`.
fn trail_point(from: Vec2, to: Vec2, along: f32, across: f32, params: &Params) -> Vec2 {
    let direction = (to - from).normalize();
    let normal = vec2(-direction.y, direction.x);
    from + (to - from) * along + normal * ((across * 2.0 - 1.0) * params.trail_half_width)
}

/// The point of a dot, as an offset from its centre, at barycentric coordinates in a triangle.
///
/// The middle of the triangle is the centre of the dot, and its three sides each cover a third of
/// the rim, by equal angles.
fn dot_point(coord: Vec3, radius: f32) -> Vec2 {
    let nearest = coord.x.min(coord.y).min(coord.z);
    // How far round the triangle the point is, in sides, from the corner where `x` is 1.
    let sides = if nearest >= 1.0 / 3.0 - 1e-4 {
        return Vec2::ZERO;
    } else if coord.z == nearest {
        coord.y / (coord.x + coord.y)
    } else if coord.x == nearest {
        1.0 + coord.z / (coord.y + coord.z)
    } else {
        2.0 + coord.x / (coord.z + coord.x)
    };
    let angle = sides * (core::f32::consts::TAU / 3.0);
    vec2(angle.cos(), angle.sin()) * (radius * (1.0 - 3.0 * nearest))
}

/// The point of an arrow's shaft or head, as an offset from the centre of the dot, at `along` and
/// `across`, each in `0..=1`.
///
/// The arrow starts on the rim of the dot, and `arrow` is the vector from there to its tip. An
/// arrow shorter than its head has the head scaled down.
fn arrow_point(arrow: Vec2, is_head: bool, along: f32, across: f32, params: &Params) -> Vec2 {
    let length = arrow.length();
    let direction = arrow / length;
    let normal = vec2(-direction.y, direction.x);
    let head_scale = (length / params.head_length).min(1.0);
    let neck = length - params.head_length * head_scale;
    let (distance, half_width) = if is_head {
        (
            neck + (length - neck) * along,
            params.head_half_width * head_scale * (1.0 - along),
        )
    } else {
        (neck * along, params.shaft_half_width)
    };
    direction * (params.dot_radius + distance) + normal * ((across * 2.0 - 1.0) * half_width)
}

/// Whether an arrow's shaft or head has anything to draw.
fn arrow_part_is_visible(arrow: Vec2, is_head: bool, params: &Params) -> bool {
    let length = arrow.length();
    is_drawable(length) && (is_head || length > params.head_length)
}

/// Where the part of the buffer for body `body` starts.
fn body_start(body: usize, params: &Params) -> usize {
    let samples = params.sample_count as usize;
    samples + body * body_floats(samples)
}

fn read_vec2(data: &[f32], at: usize) -> Vec2 {
    vec2(data[at], data[at + 1])
}

/// Reads the position that starts at `at`, and converts it to pixels.
fn read_pixels(data: &[f32], at: usize, params: &Params) -> Vec2 {
    to_pixels(read_vec2(data, at), read_vec2(data, at + 2), params)
}

fn read_color(data: &[f32], start: usize) -> Vec3 {
    let at = start + COLOR_OFFSET;
    vec3(data[at], data[at + 1], data[at + 2])
}

/// The body and the position in its trail, for one vertex of the trails.
///
/// Position 0 is where the body is now, and position `k` is its `k`th previous one. Each pair of
/// vertices is one segment, from its older end to its newer one. The segments are ordered oldest
/// first, and within a time by body, so that newer, brighter segments of any body cover older,
/// fainter ones: there is no blending.
fn trail_vertex(vertex: u32, params: &Params) -> (u32, u32) {
    let segment = vertex / TRAIL_PATCH_POINTS;
    let end = vertex % TRAIL_PATCH_POINTS;
    let body = segment % params.body_count;
    let time = segment / params.body_count;
    (body, params.sample_count - time - end)
}

/// Vertex shader for the trails: one end of a trail segment, in pixels.
#[spirv(vertex)]
pub fn trail_vs(
    #[spirv(vertex_index)] vertex: u32,
    #[spirv(push_constant)] params: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &[f32],
    #[spirv(location = 0)] out_position: &mut Vec2,
    #[spirv(location = 1)] out_color: &mut Vec3,
) {
    let (body, step) = trail_vertex(vertex, params);
    let start = body_start(body as usize, params);
    let (at, age) = if step == 0 {
        (start, 0.0)
    } else {
        let previous = step as usize - 1;
        let at = start + HISTORY_OFFSET + previous * POSITION_FLOATS;
        (at, data[previous])
    };
    *out_position = read_pixels(data, at, params);
    *out_color = trail_color(read_color(data, start), age, params);
}

/// Tessellation control shader for the trails: one quad for each segment, or nothing when the
/// segment has no length or an end that is not finite.
#[spirv(tessellation_control(output_vertices = 2))]
pub fn trail_tcs(
    #[spirv(invocation_id)] id: u32,
    #[spirv(location = 0)] position: [Vec2; 2],
    #[spirv(location = 1)] color: [Vec3; 2],
    #[spirv(location = 0)] out_position: &mut [Vec2; 2],
    #[spirv(location = 1)] out_color: &mut [Vec3; 2],
    #[spirv(tess_level_outer)] outer: &mut [f32; 4],
    #[spirv(tess_level_inner)] inner: &mut [f32; 2],
) {
    let id = id as usize;
    out_position[id] = position[id];
    out_color[id] = color[id];
    let visible = is_drawable((position[1] - position[0]).length());
    set_quad(visible, outer, inner);
}

/// Tessellation evaluation shader for the trails: one corner of a segment's quad.
#[spirv(tessellation_evaluation(quads, spacing_equal, vertex_order_ccw))]
pub fn trail_tes(
    #[spirv(tess_coord)] coord: Vec3,
    #[spirv(push_constant)] params: &Params,
    #[spirv(location = 0)] position: [Vec2; 2],
    #[spirv(location = 1)] color: [Vec3; 2],
    #[spirv(position)] out_position: &mut Vec4,
    #[spirv(location = 0)] out_color: &mut Vec3,
) {
    let point = trail_point(position[0], position[1], coord.x, coord.y, params);
    *out_position = to_clip(point, params);
    *out_color = color[0] + (color[1] - color[0]) * coord.x;
}

/// Vertex shader for the dots: the body's centre in pixels.
#[spirv(vertex)]
pub fn dot_vs(
    #[spirv(vertex_index)] vertex: u32,
    #[spirv(push_constant)] params: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &[f32],
    #[spirv(location = 0)] out_centre: &mut Vec2,
    #[spirv(location = 1)] out_color: &mut Vec3,
) {
    let start = body_start(vertex as usize, params);
    *out_centre = read_pixels(data, start, params);
    *out_color = read_color(data, start);
}

/// Tessellation control shader for the dots: a triangle with a point in its middle and
/// [`DOT_SIDE_SEGMENTS`] segments along each side, which makes a fan.
#[spirv(tessellation_control(output_vertices = 1))]
pub fn dot_tcs(
    #[spirv(invocation_id)] id: u32,
    #[spirv(location = 0)] centre: [Vec2; 1],
    #[spirv(location = 1)] color: [Vec3; 1],
    #[spirv(location = 0)] out_centre: &mut [Vec2; 1],
    #[spirv(location = 1)] out_color: &mut [Vec3; 1],
    #[spirv(tess_level_outer)] outer: &mut [f32; 4],
    #[spirv(tess_level_inner)] inner: &mut [f32; 2],
) {
    let id = id as usize;
    out_centre[id] = centre[id];
    out_color[id] = color[id];
    let level = if is_finite(centre[0]) {
        DOT_SIDE_SEGMENTS
    } else {
        0.0
    };
    *outer = [level, level, level, 0.0];
    // An inner level of 2 makes one point, in the middle.
    *inner = [2.0, 0.0];
}

/// Tessellation evaluation shader for the dots: bends the triangle into a circle.
#[spirv(tessellation_evaluation(triangles, spacing_equal, vertex_order_ccw))]
pub fn dot_tes(
    #[spirv(tess_coord)] coord: Vec3,
    #[spirv(push_constant)] params: &Params,
    #[spirv(location = 0)] centre: [Vec2; 1],
    #[spirv(location = 1)] color: [Vec3; 1],
    #[spirv(position)] out_position: &mut Vec4,
    #[spirv(location = 0)] out_color: &mut Vec3,
) {
    let point = centre[0] + dot_point(coord, params.dot_radius);
    *out_position = to_clip(point, params);
    *out_color = color[0];
}

/// Vertex shader for the arrows: the body's centre, and the vector from its arrow's start to its
/// tip, in pixels.
#[spirv(vertex)]
pub fn arrow_vs(
    #[spirv(vertex_index)] vertex: u32,
    #[spirv(push_constant)] params: &Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &[f32],
    #[spirv(location = 0)] out_centre: &mut Vec2,
    #[spirv(location = 1)] out_color: &mut Vec3,
    #[spirv(location = 2)] out_arrow: &mut Vec2,
) {
    let start = body_start((vertex / ARROW_PATCHES) as usize, params);
    *out_centre = read_pixels(data, start, params);
    *out_color = read_color(data, start);
    *out_arrow = arrow_vector(read_vec2(data, start + VELOCITY_OFFSET), params);
}

/// Whether patch `primitive` of the arrows is a head, rather than a shaft.
fn is_arrow_head(primitive: u32) -> bool {
    primitive % ARROW_PATCHES == 1
}

/// Tessellation control shader for the arrows: one quad for a shaft or a head, or nothing when
/// there is no such part to draw.
#[spirv(tessellation_control(output_vertices = 1))]
#[allow(clippy::too_many_arguments)]
pub fn arrow_tcs(
    #[spirv(invocation_id)] id: u32,
    #[spirv(primitive_id)] primitive: u32,
    #[spirv(push_constant)] params: &Params,
    #[spirv(location = 0)] centre: [Vec2; 1],
    #[spirv(location = 1)] color: [Vec3; 1],
    #[spirv(location = 2)] arrow: [Vec2; 1],
    #[spirv(location = 0)] out_centre: &mut [Vec2; 1],
    #[spirv(location = 1)] out_color: &mut [Vec3; 1],
    #[spirv(location = 2)] out_arrow: &mut [Vec2; 1],
    #[spirv(tess_level_outer)] outer: &mut [f32; 4],
    #[spirv(tess_level_inner)] inner: &mut [f32; 2],
) {
    let id = id as usize;
    out_centre[id] = centre[id];
    out_color[id] = color[id];
    out_arrow[id] = arrow[id];
    let visible =
        is_finite(centre[0]) && arrow_part_is_visible(arrow[0], is_arrow_head(primitive), params);
    set_quad(visible, outer, inner);
}

/// Tessellation evaluation shader for the arrows: one corner of the shaft or the head. The quad of
/// a head closes to a point at the tip.
#[spirv(tessellation_evaluation(quads, spacing_equal, vertex_order_ccw))]
#[allow(clippy::too_many_arguments)]
pub fn arrow_tes(
    #[spirv(tess_coord)] coord: Vec3,
    #[spirv(primitive_id)] primitive: u32,
    #[spirv(push_constant)] params: &Params,
    #[spirv(location = 0)] centre: [Vec2; 1],
    #[spirv(location = 1)] color: [Vec3; 1],
    #[spirv(location = 2)] arrow: [Vec2; 1],
    #[spirv(position)] out_position: &mut Vec4,
    #[spirv(location = 0)] out_color: &mut Vec3,
) {
    let is_head = is_arrow_head(primitive);
    let point = centre[0] + arrow_point(arrow[0], is_head, coord.x, coord.y, params);
    *out_position = to_clip(point, params);
    *out_color = color[0];
}

/// Sets the tessellation levels of a quad patch: two triangles, or none when it is not visible.
fn set_quad(visible: bool, outer: &mut [f32; 4], inner: &mut [f32; 2]) {
    let level = if visible { 1.0 } else { 0.0 };
    *outer = [level; 4];
    *inner = [level; 2];
}

/// Fragment shader: paints each fragment with the colour interpolated from the vertices.
///
/// The colour is input location 0, from the evaluation shaders, and the result is output location
/// 0, which is the colour attachment.
#[spirv(fragment)]
pub fn main_fs(#[spirv(location = 0)] color: Vec3, output: &mut Vec4) {
    *output = color.extend(1.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1000 x 800 pixel window centred on the origin, at 100 pixels per metre.
    fn params() -> Params {
        Params {
            background: Vec4::new(0.1, 0.2, 0.3, 1.0),
            window: vec2(1000.0, 800.0),
            scale: 100.0,
            trail_seconds: 10.0,
            arrow_seconds: 2.0,
            dot_radius: 8.0,
            trail_half_width: 1.0,
            shaft_half_width: 0.5,
            head_length: 6.0,
            head_half_width: 2.0,
            body_count: 3,
            sample_count: 2,
            ..Params::default()
        }
    }

    fn assert_near(actual: Vec2, expected: Vec2) {
        assert!(
            (actual - expected).length() < 1e-3,
            "expected {expected}, got {actual}"
        );
    }

    /// Converts a model position to pixels in a window centred on `centre`.
    fn pixels(x: f64, y: f64, centre: (f64, f64)) -> Vec2 {
        let ((x, x_low), (y, y_low)) = (split(x), split(y));
        let (centre_x, centre_y) = (split(centre.0), split(centre.1));
        let params = Params {
            centre_high: vec2(centre_x.0, centre_y.0),
            centre_low: vec2(centre_x.1, centre_y.1),
            ..params()
        };
        to_pixels(vec2(x, y), vec2(x_low, y_low), &params)
    }

    #[test]
    fn the_centre_is_mid_window_and_y_is_flipped() {
        assert_near(pixels(3.0, 4.0, (3.0, 4.0)), vec2(500.0, 400.0));
        assert_near(pixels(4.0, 6.0, (3.0, 4.0)), vec2(600.0, 200.0));
    }

    #[test]
    fn positions_far_from_the_origin_keep_their_precision() {
        // One `f32` cannot tell these positions apart: near 1.5e11 its steps are 16384.
        let far = 1.5e11;
        assert_near(
            pixels(far + 0.25, 0.5 - far, (far, -far)),
            vec2(525.0, 350.0),
        );
    }

    #[test]
    fn clip_corners_are_the_window_corners() {
        let p = params();
        assert_eq!(to_clip(Vec2::ZERO, &p), Vec4::new(-1.0, -1.0, 0.0, 1.0));
        assert_eq!(to_clip(p.window, &p), Vec4::new(1.0, 1.0, 0.0, 1.0));
    }

    #[test]
    fn trails_run_from_oldest_to_newest_then_by_body() {
        let p = params();
        let vertices: Vec<_> = (0..12).map(|v| trail_vertex(v, &p)).collect();
        assert_eq!(
            vertices,
            [
                (0, 2),
                (0, 1),
                (1, 2),
                (1, 1),
                (2, 2),
                (2, 1),
                (0, 1),
                (0, 0),
                (1, 1),
                (1, 0),
                (2, 1),
                (2, 0),
            ]
        );
    }

    #[test]
    fn trail_fades_from_the_body_colour_to_the_background() {
        let p = params();
        let body = vec3(1.0, 0.5, 0.0);
        let background = vec3(0.1, 0.2, 0.3);
        assert_eq!(trail_color(body, 0.0, &p), body);
        assert!((trail_color(body, 5.0, &p) - (body + background) / 2.0).length() < 1e-6);
        assert!((trail_color(body, 10.0, &p) - background).length() < 1e-6);
        assert!((trail_color(body, 99.0, &p) - background).length() < 1e-6);
    }

    #[test]
    fn trail_quad_is_centred_on_the_segment() {
        let p = params();
        let (from, to) = (vec2(10.0, 20.0), vec2(30.0, 20.0));
        assert_near(trail_point(from, to, 0.0, 0.0, &p), vec2(10.0, 19.0));
        assert_near(trail_point(from, to, 0.0, 1.0, &p), vec2(10.0, 21.0));
        assert_near(trail_point(from, to, 1.0, 0.0, &p), vec2(30.0, 19.0));
        assert_near(trail_point(from, to, 1.0, 1.0, &p), vec2(30.0, 21.0));
    }

    #[test]
    fn dot_sides_go_round_the_rim_in_equal_steps() {
        let n = DOT_SIDE_SEGMENTS as usize;
        for i in 0..=3 * n {
            let t = (i % n) as f32 / n as f32;
            let coord = match i / n {
                0 => vec3(1.0 - t, t, 0.0),
                1 => vec3(0.0, 1.0 - t, t),
                2 => vec3(t, 0.0, 1.0 - t),
                _ => vec3(1.0, 0.0, 0.0),
            };
            let angle = core::f32::consts::TAU * i as f32 / (3 * n) as f32;
            assert_near(dot_point(coord, 8.0), Vec2::from_angle(angle) * 8.0);
        }
    }

    #[test]
    fn dot_middle_is_its_centre() {
        assert_eq!(dot_point(Vec3::splat(1.0 / 3.0), 8.0), Vec2::ZERO);
    }

    #[test]
    fn arrow_vector_follows_the_velocity_with_y_flipped() {
        assert_near(arrow_vector(vec2(0.1, 0.2), &params()), vec2(20.0, -40.0));
    }

    #[test]
    fn long_arrow_has_a_shaft_from_the_rim_and_a_full_head() {
        let p = params();
        let arrow = vec2(20.0, 0.0);
        let shaft = |along, across| arrow_point(arrow, false, along, across, &p);
        let head = |along, across| arrow_point(arrow, true, along, across, &p);
        assert_near(shaft(0.0, 0.0), vec2(8.0, -0.5));
        assert_near(shaft(0.0, 1.0), vec2(8.0, 0.5));
        assert_near(shaft(1.0, 0.0), vec2(22.0, -0.5));
        assert_near(head(0.0, 0.0), vec2(22.0, -2.0));
        assert_near(head(0.0, 1.0), vec2(22.0, 2.0));
        // Both corners at the end meet at the tip.
        assert_near(head(1.0, 0.0), vec2(28.0, 0.0));
        assert_near(head(1.0, 1.0), vec2(28.0, 0.0));
        assert!(arrow_part_is_visible(arrow, false, &p));
        assert!(arrow_part_is_visible(arrow, true, &p));
    }

    #[test]
    fn short_arrow_has_only_a_scaled_head() {
        let p = params();
        let arrow = vec2(0.0, -3.0);
        assert!(!arrow_part_is_visible(arrow, false, &p));
        assert!(arrow_part_is_visible(arrow, true, &p));
        assert_near(arrow_point(arrow, true, 0.0, 0.0, &p), vec2(-1.0, -8.0));
        assert_near(arrow_point(arrow, true, 0.0, 1.0, &p), vec2(1.0, -8.0));
        assert_near(arrow_point(arrow, true, 1.0, 0.0, &p), vec2(0.0, -11.0));
    }

    #[test]
    fn arrows_without_a_finite_length_are_not_drawn() {
        for arrow in [Vec2::ZERO, vec2(f32::NAN, 1.0), vec2(f32::INFINITY, 1.0)] {
            assert!(!arrow_part_is_visible(arrow, true, &params()), "{arrow}");
        }
    }

    #[test]
    fn body_parts_follow_the_ages_without_overlap() {
        let p = params();
        assert_eq!(body_start(0, &p), 2);
        assert_eq!(body_start(1, &p) - body_start(0, &p), body_floats(2));
        assert_eq!(body_floats(2), 9 + 2 * 4);
    }
}
