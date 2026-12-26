//! The dots: each body's disc, drawn as a fan of triangles around its centre.

use spirv_std::glam::{vec2, Vec2, Vec3, Vec4};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use crate::buffer::{body_start, read_color, read_pixels};
use crate::common::{is_finite, to_clip, Params};

/// The segments along each side of the triangle that is bent into a dot, so that a dot's rim has
/// three times as many. Vulkan guarantees levels up to 64.
const DOT_SIDE_SEGMENTS: f32 = 16.0;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::assert_near;
    use spirv_std::glam::vec3;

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
}
