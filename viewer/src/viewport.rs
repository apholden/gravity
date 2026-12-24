//! Fits the window's view of the world, in metres with y pointing up, to a window in pixels. The
//! view is sent to the GPU as its centre and scale, and the vertex shaders do the mapping.

use gravity::entity::Entity;
use gravity::scene_file::ViewportBounds;

/// The fraction of the window that the bodies' bounding box spans along its limiting axis.
const FILL_FRACTION: f64 = 0.9;

/// The extent, in metres, that sets the scale when every body is at the same point.
///
/// The scale then makes this extent span [`FILL_FRACTION`] of the smaller window side.
const FALLBACK_EXTENT_METRES: f64 = 1.0;

/// The view of the world, fitted to the bodies' initial positions or to the region that the scene
/// file gives: its centre in metres, and its scale in pixels per metre for a window of a given
/// size.
///
/// Pixels have their origin at the top left, with y pointing down. The world's y axis points up,
/// so the shaders flip it.
#[derive(Debug, Clone, PartialEq)]
pub struct Viewport {
    /// Pixels per metre.
    scale: f64,
    /// World x and y of the centre of the window.
    centre_x: f64,
    centre_y: f64,
    /// Window size in physical pixels.
    width: f64,
    height: f64,
}

/// Clamps a window dimension to a finite, non-negative value.
fn window_dimension(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

impl Viewport {
    /// Fits the bodies' positions into a window of `width` x `height` physical pixels.
    ///
    /// The bounding box of the positions is centred in the window on both axes. The scale is the
    /// smaller of the two per-axis scales, so that the box spans [`FILL_FRACTION`] of the window
    /// along its limiting axis. An axis with zero extent imposes no limit. If every body is at
    /// the same point, the scale makes a 1 m extent span [`FILL_FRACTION`] of the smaller
    /// window side. Bodies with non-finite positions are ignored. The scale is always finite.
    pub fn fit(entities: &[Entity], width: f64, height: f64) -> Self {
        let mut bounds: Option<(f64, f64, f64, f64)> = None;
        for e in entities
            .iter()
            .filter(|e| e.x.is_finite() && e.y.is_finite())
        {
            bounds = Some(match bounds {
                None => (e.x, e.x, e.y, e.y),
                Some((min_x, max_x, min_y, max_y)) => (
                    min_x.min(e.x),
                    max_x.max(e.x),
                    min_y.min(e.y),
                    max_y.max(e.y),
                ),
            });
        }
        let (min_x, max_x, min_y, max_y) = bounds.unwrap_or((0.0, 0.0, 0.0, 0.0));
        Self::map_box(min_x, max_x, min_y, max_y, FILL_FRACTION, width, height)
    }

    /// Shows the region that the scene file's `viewport` gives, in a window of `width` x `height`
    /// physical pixels.
    ///
    /// The region is centred in the window, and the scale is the smaller of the two per-axis
    /// scales, so that the region spans the whole window along its limiting axis. Both axes use
    /// the same scale, so the other axis shows more than the region. The region's corners must be
    /// finite and `max` above `min` on both axes, which `scene_file` checks.
    pub fn show(bounds: &ViewportBounds, width: f64, height: f64) -> Self {
        let [min_x, min_y] = bounds.min;
        let [max_x, max_y] = bounds.max;
        Self::map_box(min_x, max_x, min_y, max_y, 1.0, width, height)
    }

    /// The mapping that centres the box from `(min_x, min_y)` to `(max_x, max_y)`, in metres, in
    /// a window of `width` x `height` pixels. The scale is the smaller of the two per-axis scales,
    /// so that the box spans `fill` of the window along its limiting axis. An axis with zero
    /// extent imposes no limit. If neither axis limits the scale, a 1 m extent spans `fill` of the
    /// smaller window side. The scale is always finite.
    fn map_box(
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        fill: f64,
        width: f64,
        height: f64,
    ) -> Self {
        let width = window_dimension(width);
        let height = window_dimension(height);

        let extent_x = max_x - min_x;
        let extent_y = max_y - min_y;

        let mut scale = f64::INFINITY;
        if extent_x > 0.0 {
            scale = scale.min(fill * width / extent_x);
        }
        if extent_y > 0.0 {
            scale = scale.min(fill * height / extent_y);
        }
        if !scale.is_finite() {
            scale = fill * width.min(height) / FALLBACK_EXTENT_METRES;
        }

        Self {
            scale,
            centre_x: (min_x + max_x) / 2.0,
            centre_y: (min_y + max_y) / 2.0,
            width,
            height,
        }
    }

    /// Returns the scale in pixels per metre.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Returns the world x and y of the centre of the window, in metres.
    pub fn centre(&self) -> (f64, f64) {
        (self.centre_x, self.centre_y)
    }

    /// Returns the window's width and height in physical pixels.
    pub fn size(&self) -> (f64, f64) {
        (self.width, self.height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gravity_viewer_shader::{split, to_pixels as shader_to_pixels, Params};
    use spirv_std::glam::vec2;

    /// Asserts that `actual` is within the absolute tolerance `tol` of `expected`.
    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (tolerance {tol})"
        );
    }

    /// The tolerance for pixel positions, which the shader computes in `f32`.
    const PIXEL_TOLERANCE: f64 = 1e-3;

    /// Asserts that the pixel position `actual` is within [`PIXEL_TOLERANCE`] of `expected`.
    fn assert_pixels(actual: (f64, f64), expected: (f64, f64)) {
        assert_close(actual.0, expected.0, PIXEL_TOLERANCE);
        assert_close(actual.1, expected.1, PIXEL_TOLERANCE);
    }

    /// The pixel position of the world point (`x`, `y`), from the shader's own `to_pixels`.
    ///
    /// The viewport's centre and the point are each split into a high and a low part, and the
    /// parameters hold the viewport's centre, size and scale, as the GPU receives them.
    fn to_pixels(vp: &Viewport, x: f64, y: f64) -> (f64, f64) {
        let (centre_x, centre_y) = vp.centre();
        let (width, height) = vp.size();
        let (centre_x_high, centre_x_low) = split(centre_x);
        let (centre_y_high, centre_y_low) = split(centre_y);
        let params = Params {
            centre_high: vec2(centre_x_high, centre_y_high),
            centre_low: vec2(centre_x_low, centre_y_low),
            window: vec2(width as f32, height as f32),
            scale: vp.scale() as f32,
            ..Default::default()
        };
        let (x_high, x_low) = split(x);
        let (y_high, y_low) = split(y);
        let pixels = shader_to_pixels(vec2(x_high, y_high), vec2(x_low, y_low), &params);
        (f64::from(pixels.x), f64::from(pixels.y))
    }

    /// Two bodies spanning 2 m in x and 1 m in y, from (-1, 0) to (1, 1).
    fn wide_box() -> Vec<Entity> {
        vec![Entity::new(1.0, -1.0, 0.0), Entity::new(1.0, 1.0, 1.0)]
    }

    #[test]
    fn wide_window_is_limited_by_height() {
        // Scale in x would be 0.9 * 1600 / 2 = 720, in y 0.9 * 400 / 1 = 360. The smaller wins.
        let vp = Viewport::fit(&wide_box(), 1600.0, 400.0);

        assert_close(vp.scale(), 360.0, 1e-9);
        let (_, top) = to_pixels(&vp, 0.0, 1.0);
        let (_, bottom) = to_pixels(&vp, 0.0, 0.0);
        assert_close(bottom - top, 0.9 * 400.0, PIXEL_TOLERANCE);
    }

    #[test]
    fn tall_window_is_limited_by_width() {
        // Scale in x would be 0.9 * 400 / 2 = 180, in y 0.9 * 1600 / 1 = 1440. The smaller wins.
        let vp = Viewport::fit(&wide_box(), 400.0, 1600.0);

        assert_close(vp.scale(), 180.0, 1e-9);
        let (left, _) = to_pixels(&vp, -1.0, 0.0);
        let (right, _) = to_pixels(&vp, 1.0, 0.0);
        assert_close(right - left, 0.9 * 400.0, PIXEL_TOLERANCE);
    }

    #[test]
    fn bounding_box_is_centred_on_both_axes() {
        for (width, height) in [(1600.0, 400.0), (400.0, 1600.0), (1000.0, 1000.0)] {
            let vp = Viewport::fit(&wide_box(), width, height);

            let (left, top) = to_pixels(&vp, -1.0, 1.0);
            let (right, bottom) = to_pixels(&vp, 1.0, 0.0);
            assert_close((left + right) / 2.0, width / 2.0, PIXEL_TOLERANCE);
            assert_close((top + bottom) / 2.0, height / 2.0, PIXEL_TOLERANCE);
        }
    }

    #[test]
    fn centre_of_bounding_box_maps_to_window_centre() {
        let entities = vec![Entity::new(1.0, 10.0, 20.0), Entity::new(1.0, 14.0, 22.0)];
        let vp = Viewport::fit(&entities, 800.0, 600.0);

        assert_pixels(to_pixels(&vp, 12.0, 21.0), (400.0, 300.0));
    }

    #[test]
    fn y_axis_is_flipped() {
        let vp = Viewport::fit(&wide_box(), 800.0, 600.0);

        let (_, low) = to_pixels(&vp, 0.0, -0.5);
        let (_, high) = to_pixels(&vp, 0.0, 0.5);
        assert!(
            high < low,
            "higher world y must be nearer the top ({high} vs {low})"
        );
    }

    #[test]
    fn x_axis_is_not_flipped() {
        let vp = Viewport::fit(&wide_box(), 800.0, 600.0);

        let (left, _) = to_pixels(&vp, -0.5, 0.0);
        let (right, _) = to_pixels(&vp, 0.5, 0.0);
        assert!(left < right);
    }

    #[test]
    fn centre_and_size_describe_the_window() {
        let vp = Viewport::fit(&wide_box(), 800.0, 600.0);

        assert_eq!(vp.centre(), (0.0, 0.5));
        assert_eq!(vp.size(), (800.0, 600.0));
    }

    #[test]
    fn single_body_is_centred_with_fallback_scale() {
        let vp = Viewport::fit(&[Entity::new(1.0, 5.0, -7.0)], 1000.0, 800.0);

        // Both extents are zero, so a 1 m extent spans 90% of the smaller side (800 px).
        assert_close(vp.scale(), 0.9 * 800.0, 1e-9);
        assert_pixels(to_pixels(&vp, 5.0, -7.0), (500.0, 400.0));
    }

    #[test]
    fn empty_system_is_finite_and_centred() {
        let vp = Viewport::fit(&[], 1000.0, 800.0);

        assert!(vp.scale().is_finite());
        assert_pixels(to_pixels(&vp, 0.0, 0.0), (500.0, 400.0));
    }

    #[test]
    fn zero_extent_on_one_axis_imposes_no_limit() {
        // All bodies share x = 0, so only y limits the scale: 0.9 * 600 / 3 = 180.
        let entities = vec![Entity::new(1.0, 0.0, -1.0), Entity::new(1.0, 0.0, 2.0)];
        let vp = Viewport::fit(&entities, 800.0, 600.0);

        assert_close(vp.scale(), 180.0, 1e-9);
    }

    #[test]
    fn zero_window_gives_zero_scale() {
        let vp = Viewport::fit(&wide_box(), 0.0, 0.0);

        assert!(vp.scale().is_finite());
        assert_eq!(vp.scale(), 0.0);
    }

    #[test]
    fn non_finite_window_is_treated_as_empty() {
        let vp = Viewport::fit(&wide_box(), f64::NAN, f64::INFINITY);

        assert!(vp.scale().is_finite());
        assert_eq!(vp.scale(), 0.0);
    }

    #[test]
    fn non_finite_bodies_are_ignored() {
        let entities = vec![
            Entity::new(1.0, -1.0, 0.0),
            Entity::new(1.0, 1.0, 0.0),
            Entity::new(1.0, f64::NAN, 5.0),
        ];
        let vp = Viewport::fit(&entities, 800.0, 600.0);

        assert_close(vp.scale(), 0.9 * 800.0 / 2.0, 1e-9);
        assert!(vp.scale().is_finite());
    }

    #[test]
    fn tiny_extent_never_gives_infinite_scale() {
        let entities = vec![Entity::new(1.0, 0.0, 0.0), Entity::new(1.0, 1e-320, 0.0)];
        let vp = Viewport::fit(&entities, 800.0, 600.0);

        assert!(vp.scale().is_finite());
    }

    /// The region from (-1, -1) to (1, 1), as the scene file would give it.
    fn square_region() -> ViewportBounds {
        ViewportBounds {
            min: [-1.0, -1.0],
            max: [1.0, 1.0],
        }
    }

    #[test]
    fn region_corners_land_on_window_edges_when_aspect_ratios_match() {
        let region = ViewportBounds {
            min: [-2.0, -1.0],
            max: [2.0, 1.0],
        };
        let vp = Viewport::show(&region, 800.0, 400.0);

        assert_pixels(to_pixels(&vp, -2.0, -1.0), (0.0, 400.0));
        assert_pixels(to_pixels(&vp, 2.0, 1.0), (800.0, 0.0));
    }

    #[test]
    fn wide_window_centres_the_region_and_fills_the_height() {
        let vp = Viewport::show(&square_region(), 1600.0, 400.0);

        // Scale 400 / 2 = 200 px per metre, limited by height, so the region is 400 px wide.
        assert_close(vp.scale(), 200.0, 1e-9);
        assert_pixels(to_pixels(&vp, -1.0, 1.0), (600.0, 0.0));
        assert_pixels(to_pixels(&vp, 1.0, -1.0), (1000.0, 400.0));
    }

    #[test]
    fn tall_window_centres_the_region_and_fills_the_width() {
        let vp = Viewport::show(&square_region(), 400.0, 1600.0);

        assert_close(vp.scale(), 200.0, 1e-9);
        assert_pixels(to_pixels(&vp, -1.0, 1.0), (0.0, 600.0));
        assert_pixels(to_pixels(&vp, 1.0, -1.0), (400.0, 1000.0));
    }

    #[test]
    fn region_y_axis_is_flipped() {
        let vp = Viewport::show(&square_region(), 800.0, 600.0);

        let (_, high) = to_pixels(&vp, 0.0, 0.5);
        let (_, low) = to_pixels(&vp, 0.0, -0.5);
        assert!(
            high < low,
            "higher world y must be nearer the top ({high} vs {low})"
        );
    }

    #[test]
    fn zero_window_gives_zero_scale_for_region() {
        let vp = Viewport::show(&square_region(), 0.0, 0.0);

        assert!(vp.scale().is_finite());
        assert_eq!(vp.scale(), 0.0);
    }
}
