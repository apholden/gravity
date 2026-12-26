//! The storage buffer: where each number is, and how the shaders read a body and its positions from
//! it. The layout is described in the crate's docs.

use spirv_std::glam::{vec2, vec3, Vec2, Vec3};

use crate::common::{to_pixels, Params};

/// The numbers in a position: high `x` and `y`, then low `x` and `y`.
pub(crate) const POSITION_FLOATS: usize = 4;
/// Where a body's velocity starts in its part of the buffer.
pub(crate) const VELOCITY_OFFSET: usize = POSITION_FLOATS;
/// Where a body's colour starts in its part of the buffer.
const COLOR_OFFSET: usize = VELOCITY_OFFSET + 2;
/// Where a body's previous positions start in its part of the buffer.
pub(crate) const HISTORY_OFFSET: usize = COLOR_OFFSET + 3;

/// The numbers that each body takes in the buffer, with `samples` previous positions.
pub fn body_floats(samples: usize) -> usize {
    HISTORY_OFFSET + samples * POSITION_FLOATS
}

/// Where the part of the buffer for body `body` starts.
pub(crate) fn body_start(body: usize, params: &Params) -> usize {
    let samples = params.sample_count as usize;
    samples + body * body_floats(samples)
}

pub(crate) fn read_color(data: &[f32], start: usize) -> Vec3 {
    let at = start + COLOR_OFFSET;
    vec3(data[at], data[at + 1], data[at + 2])
}

/// Reads the position that starts at `at`, and converts it to pixels.
pub(crate) fn read_pixels(data: &[f32], at: usize, params: &Params) -> Vec2 {
    to_pixels(read_vec2(data, at), read_vec2(data, at + 2), params)
}

pub(crate) fn read_vec2(data: &[f32], at: usize) -> Vec2 {
    vec2(data[at], data[at + 1])
}

/// Splits `value` into a high and a low part, whose sum is much closer to it than one `f32`.
#[cfg(not(target_arch = "spirv"))]
pub fn split(value: f64) -> (f32, f32) {
    let high = value as f32;
    (high, (value - f64::from(high)) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::params;

    #[test]
    fn body_parts_follow_the_ages_without_overlap() {
        let p = params();
        assert_eq!(body_start(0, &p), 2);
        assert_eq!(body_start(1, &p) - body_start(0, &p), body_floats(2));
        assert_eq!(body_floats(2), 9 + 2 * 4);
    }
}
