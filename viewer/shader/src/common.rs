//! What all the shapes share: the parameters, the conversions to pixels and clip space, and the
//! fragment shader that paints every shape.

use spirv_std::glam::{vec2, Vec2, Vec3, Vec4};
use spirv_std::spirv;

/// The control points of a dot or arrow patch: the body.
pub const BODY_PATCH_POINTS: u32 = 1;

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

/// Fragment shader: paints each fragment with the colour interpolated from the vertices.
///
/// The colour is input location 0, from the evaluation shaders, and the result is output location
/// 0, which is the colour attachment.
#[spirv(fragment)]
pub fn main_fs(#[spirv(location = 0)] color: Vec3, output: &mut Vec4) {
    *output = color.extend(1.0);
}

/// Whether `length` is above zero and finite. It is false for NaN.
pub(crate) fn is_drawable(length: f32) -> bool {
    length > 0.0 && length <= f32::MAX
}

/// Whether both coordinates of `point` are finite.
pub(crate) fn is_finite(point: Vec2) -> bool {
    point.x.abs() <= f32::MAX && point.y.abs() <= f32::MAX
}

/// Sets the tessellation levels of a quad patch: two triangles, or none when it is not visible.
pub(crate) fn set_quad(visible: bool, outer: &mut [f32; 4], inner: &mut [f32; 2]) {
    let level = if visible { 1.0 } else { 0.0 };
    *outer = [level; 4];
    *inner = [level; 2];
}

/// Converts pixels to the clip-space position that Vulkan takes from the last vertex stage.
pub(crate) fn to_clip(pixels: Vec2, params: &Params) -> Vec4 {
    let ndc = pixels / params.window * 2.0 - Vec2::ONE;
    Vec4::new(ndc.x, ndc.y, 0.0, 1.0)
}

/// Converts a model position in metres to pixels. The position and the window's centre are each in
/// a high and a low part. Subtracting part by part cancels what they share before it can round.
pub fn to_pixels(high: Vec2, low: Vec2, params: &Params) -> Vec2 {
    let metres = (high - params.centre_high) + (low - params.centre_low);
    params.window * 0.5 + vec2(metres.x, -metres.y) * params.scale
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// A 1000 x 800 pixel window centred on the origin, at 100 pixels per metre.
    pub(crate) fn params() -> Params {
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

    pub(crate) fn assert_near(actual: Vec2, expected: Vec2) {
        assert!(
            (actual - expected).length() < 1e-3,
            "expected {expected}, got {actual}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{assert_near, params};
    use super::*;
    use crate::buffer::split;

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
}
