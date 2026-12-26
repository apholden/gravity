//! The trails: each body's recent positions, drawn as a fading line of quads, one for each segment.

use spirv_std::glam::{vec2, vec3, Vec2, Vec3, Vec4};
use spirv_std::spirv;

use crate::buffer::{body_start, read_color, read_pixels, HISTORY_OFFSET, POSITION_FLOATS};
use crate::common::{is_drawable, set_quad, to_clip, Params};

/// The control points of a trail patch: the two ends of a segment.
pub const TRAIL_PATCH_POINTS: u32 = 2;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::{assert_near, params};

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
}
