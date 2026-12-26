//! The velocity arrows: a shaft and a head for each body, drawn from the rim of its dot in the
//! direction it moves.

use spirv_std::glam::{vec2, Vec2, Vec3, Vec4};
use spirv_std::spirv;

use crate::buffer::{body_start, read_color, read_pixels, read_vec2, VELOCITY_OFFSET};
use crate::common::{is_drawable, is_finite, set_quad, to_clip, Params};

/// The patches in an arrow: its shaft, then its head.
pub const ARROW_PATCHES: u32 = 2;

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

/// Whether an arrow's shaft or head has anything to draw.
fn arrow_part_is_visible(arrow: Vec2, is_head: bool, params: &Params) -> bool {
    let length = arrow.length();
    is_drawable(length) && (is_head || length > params.head_length)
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

/// Converts a velocity in metres per second to the vector from an arrow's start to its tip.
fn arrow_vector(velocity: Vec2, params: &Params) -> Vec2 {
    vec2(velocity.x, -velocity.y) * (params.arrow_seconds * params.scale)
}

/// Whether patch `primitive` of the arrows is a head, rather than a shaft.
fn is_arrow_head(primitive: u32) -> bool {
    primitive % ARROW_PATCHES == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::{assert_near, params};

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
}
