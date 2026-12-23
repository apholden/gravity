//! Maps world positions, in metres with y pointing up, onto a window in pixels and onto Vulkan
//! normalised device coordinates.

use gravity::entity::Entity;
use gravity::scene_file::ViewportBounds;

/// The fraction of the window that the bodies' bounding box spans along its limiting axis.
const FILL_FRACTION: f64 = 0.9;

/// The extent, in metres, that sets the scale when every body is at the same point.
///
/// The scale then makes this extent span [`FILL_FRACTION`] of the smaller window side.
const FALLBACK_EXTENT_METRES: f64 = 1.0;

/// A mapping from world metres to window pixels, fitted to the bodies' initial positions or to
/// the region that the scene file gives.
///
/// Pixels have their origin at the top left, with y pointing down. The world's y axis points up,
/// so the mapping flips it.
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

    /// Converts a world position in metres to a pixel position, with the origin at the top left
    /// and y pointing down.
    pub fn to_pixels(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.width / 2.0 + (x - self.centre_x) * self.scale,
            self.height / 2.0 - (y - self.centre_y) * self.scale,
        )
    }

    /// Converts a pixel position to Vulkan normalised device coordinates.
    ///
    /// (-1, -1) is the top left of the window and (1, 1) is the bottom right. A window with no
    /// size maps every point to the centre (0, 0).
    pub fn to_ndc(&self, px: (f64, f64)) -> [f32; 2] {
        [ndc_axis(px.0, self.width), ndc_axis(px.1, self.height)]
    }
}

/// Maps one pixel coordinate in `0..=size` to `-1..=1`.
fn ndc_axis(p: f64, size: f64) -> f32 {
    if size > 0.0 {
        (2.0 * p / size - 1.0) as f32
    } else {
        0.0
    }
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

    /// Two bodies spanning 2 m in x and 1 m in y, from (-1, 0) to (1, 1).
    fn wide_box() -> Vec<Entity> {
        vec![Entity::new(1.0, -1.0, 0.0), Entity::new(1.0, 1.0, 1.0)]
    }

    #[test]
    fn wide_window_is_limited_by_height() {
        // Scale in x would be 0.9 * 1600 / 2 = 720, in y 0.9 * 400 / 1 = 360. The smaller wins.
        let vp = Viewport::fit(&wide_box(), 1600.0, 400.0);

        assert_close(vp.scale(), 360.0, 1e-9);
        let (_, top) = vp.to_pixels(0.0, 1.0);
        let (_, bottom) = vp.to_pixels(0.0, 0.0);
        assert_close(bottom - top, 0.9 * 400.0, 1e-9);
    }

    #[test]
    fn tall_window_is_limited_by_width() {
        // Scale in x would be 0.9 * 400 / 2 = 180, in y 0.9 * 1600 / 1 = 1440. The smaller wins.
        let vp = Viewport::fit(&wide_box(), 400.0, 1600.0);

        assert_close(vp.scale(), 180.0, 1e-9);
        let (left, _) = vp.to_pixels(-1.0, 0.0);
        let (right, _) = vp.to_pixels(1.0, 0.0);
        assert_close(right - left, 0.9 * 400.0, 1e-9);
    }

    #[test]
    fn bounding_box_is_centred_on_both_axes() {
        for (width, height) in [(1600.0, 400.0), (400.0, 1600.0), (1000.0, 1000.0)] {
            let vp = Viewport::fit(&wide_box(), width, height);

            let (left, top) = vp.to_pixels(-1.0, 1.0);
            let (right, bottom) = vp.to_pixels(1.0, 0.0);
            assert_close((left + right) / 2.0, width / 2.0, 1e-9);
            assert_close((top + bottom) / 2.0, height / 2.0, 1e-9);
        }
    }

    #[test]
    fn centre_of_bounding_box_maps_to_window_centre() {
        let entities = vec![Entity::new(1.0, 10.0, 20.0), Entity::new(1.0, 14.0, 22.0)];
        let vp = Viewport::fit(&entities, 800.0, 600.0);

        let (x, y) = vp.to_pixels(12.0, 21.0);
        assert_close(x, 400.0, 1e-9);
        assert_close(y, 300.0, 1e-9);
    }

    #[test]
    fn y_axis_is_flipped() {
        let vp = Viewport::fit(&wide_box(), 800.0, 600.0);

        let (_, low) = vp.to_pixels(0.0, -0.5);
        let (_, high) = vp.to_pixels(0.0, 0.5);
        assert!(
            high < low,
            "higher world y must be nearer the top ({high} vs {low})"
        );
    }

    #[test]
    fn x_axis_is_not_flipped() {
        let vp = Viewport::fit(&wide_box(), 800.0, 600.0);

        let (left, _) = vp.to_pixels(-0.5, 0.0);
        let (right, _) = vp.to_pixels(0.5, 0.0);
        assert!(left < right);
    }

    #[test]
    fn ndc_corners_are_the_window_corners() {
        let vp = Viewport::fit(&wide_box(), 800.0, 600.0);

        assert_eq!(vp.to_ndc((0.0, 0.0)), [-1.0, -1.0]);
        assert_eq!(vp.to_ndc((800.0, 0.0)), [1.0, -1.0]);
        assert_eq!(vp.to_ndc((0.0, 600.0)), [-1.0, 1.0]);
        assert_eq!(vp.to_ndc((800.0, 600.0)), [1.0, 1.0]);
        assert_eq!(vp.to_ndc((400.0, 300.0)), [0.0, 0.0]);
    }

    #[test]
    fn ndc_top_is_negative_y() {
        let vp = Viewport::fit(&wide_box(), 800.0, 600.0);

        let (_, top) = vp.to_pixels(0.0, 0.5);
        let (_, bottom) = vp.to_pixels(0.0, -0.5);
        assert!(vp.to_ndc((0.0, top))[1] < vp.to_ndc((0.0, bottom))[1]);
    }

    #[test]
    fn single_body_is_centred_with_fallback_scale() {
        let vp = Viewport::fit(&[Entity::new(1.0, 5.0, -7.0)], 1000.0, 800.0);

        // Both extents are zero, so a 1 m extent spans 90% of the smaller side (800 px).
        assert_close(vp.scale(), 0.9 * 800.0, 1e-9);
        assert_eq!(vp.to_pixels(5.0, -7.0), (500.0, 400.0));
    }

    #[test]
    fn empty_system_is_finite_and_centred() {
        let vp = Viewport::fit(&[], 1000.0, 800.0);

        assert!(vp.scale().is_finite());
        assert_eq!(vp.to_pixels(0.0, 0.0), (500.0, 400.0));
    }

    #[test]
    fn zero_extent_on_one_axis_imposes_no_limit() {
        // All bodies share x = 0, so only y limits the scale: 0.9 * 600 / 3 = 180.
        let entities = vec![Entity::new(1.0, 0.0, -1.0), Entity::new(1.0, 0.0, 2.0)];
        let vp = Viewport::fit(&entities, 800.0, 600.0);

        assert_close(vp.scale(), 180.0, 1e-9);
    }

    #[test]
    fn zero_window_gives_finite_scale_and_centre_ndc() {
        let vp = Viewport::fit(&wide_box(), 0.0, 0.0);

        assert!(vp.scale().is_finite());
        assert_eq!(vp.scale(), 0.0);
        assert_eq!(vp.to_ndc((0.0, 0.0)), [0.0, 0.0]);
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

        assert_eq!(vp.to_pixels(-2.0, -1.0), (0.0, 400.0));
        assert_eq!(vp.to_pixels(2.0, 1.0), (800.0, 0.0));
    }

    #[test]
    fn wide_window_centres_the_region_and_fills_the_height() {
        let vp = Viewport::show(&square_region(), 1600.0, 400.0);

        // Scale 400 / 2 = 200 px per metre, limited by height, so the region is 400 px wide.
        assert_close(vp.scale(), 200.0, 1e-9);
        assert_eq!(vp.to_pixels(-1.0, 1.0), (600.0, 0.0));
        assert_eq!(vp.to_pixels(1.0, -1.0), (1000.0, 400.0));
    }

    #[test]
    fn tall_window_centres_the_region_and_fills_the_width() {
        let vp = Viewport::show(&square_region(), 400.0, 1600.0);

        assert_close(vp.scale(), 200.0, 1e-9);
        assert_eq!(vp.to_pixels(-1.0, 1.0), (0.0, 600.0));
        assert_eq!(vp.to_pixels(1.0, -1.0), (400.0, 1000.0));
    }

    #[test]
    fn region_y_axis_is_flipped() {
        let vp = Viewport::show(&square_region(), 800.0, 600.0);

        let (_, high) = vp.to_pixels(0.0, 0.5);
        let (_, low) = vp.to_pixels(0.0, -0.5);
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
