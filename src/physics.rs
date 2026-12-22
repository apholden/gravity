//! The gravitational force between bodies.

use crate::entity::Entity;

/// The gravitational constant, in m^3 kg^-1 s^-2.
pub const G: f64 = 6.67430e-11;

/// Returns the force of attraction between two entities due to gravity.
///
/// The force follows Newton's law of universal gravitation:
///
/// ```text
/// F = G * m1 * m2 / r^2
/// ```
///
/// where `r^2` is the squared distance between the two entities. The force is
/// always attractive, so the returned value is a non-negative magnitude.
pub fn attraction(a: &Entity, b: &Entity) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let d_squared = dx * dx + dy * dy;
    G * a.mass() * b.mass() / d_squared
}

/// Applies an attractive `force` between two entities.
///
/// Each entity is pulled toward the other along the line joining them. The
/// force is split into components using the angle from `entity_2` to
/// `entity_1`, and each entity's acceleration changes by its component divided
/// by its mass (Newton's second law). The accelerations are added to, so
/// several calls in one step accumulate.
pub fn add_force(entity_1: &mut Entity, entity_2: &mut Entity, force: f64) {
    let dx = entity_1.x - entity_2.x;
    let dy = entity_1.y - entity_2.y;

    let theta = dy.atan2(dx);
    let f_x = force * theta.cos();
    let f_y = force * theta.sin();

    let m_1 = entity_1.mass();
    let m_2 = entity_2.mass();
    entity_1.a_x -= f_x / m_1;
    entity_1.a_y -= f_y / m_1;
    entity_2.a_x += f_x / m_2;
    entity_2.a_y += f_y / m_2;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts that `actual` is within a relative tolerance of `expected`.
    fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
        let error = ((actual - expected) / expected).abs();
        assert!(
            error <= tolerance,
            "expected {expected}, got {actual} (relative error {error})"
        );
    }

    /// Asserts that `actual` is within an absolute tolerance of `expected`.
    fn assert_near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    /// Applies a unit force between two unit-mass entities at the given positions
    /// and returns them, so their accelerations can be inspected.
    fn pull_unit(p1: (f64, f64), p2: (f64, f64)) -> (Entity, Entity) {
        let mut e1 = Entity::new(1.0, p1.0, p1.1);
        let mut e2 = Entity::new(1.0, p2.0, p2.1);
        add_force(&mut e1, &mut e2, 1.0);
        (e1, e2)
    }

    #[test]
    fn attraction_known_value() {
        // Masses 1 and 2 at distance 5 (a 3-4-5 triangle): F = G * 1 * 2 / 25 = 5.33944e-12.
        let a = Entity::new(1.0, 0.0, 0.0);
        let b = Entity::new(2.0, 3.0, 4.0);

        assert_relative(attraction(&a, &b), 5.33944e-12, 1e-12);
    }

    #[test]
    fn attraction_is_inverse_square() {
        let a = Entity::new(1.0, 0.0, 0.0);
        let near = Entity::new(1.0, 1.0, 0.0);
        let double = Entity::new(1.0, 2.0, 0.0);
        let triple = Entity::new(1.0, 0.0, 3.0);

        let f1 = attraction(&a, &near);
        // Doubling the distance quarters the force.
        assert_relative(attraction(&a, &double), f1 / 4.0, 1e-12);
        // Tripling the distance divides the force by nine.
        assert_relative(attraction(&a, &triple), f1 / 9.0, 1e-12);
    }

    #[test]
    fn attraction_is_symmetric_in_its_arguments() {
        let a = Entity::new(1.5, -2.0, 0.5);
        let b = Entity::new(4.0, 3.0, -1.0);

        assert_relative(attraction(&a, &b), attraction(&b, &a), 1e-12);
    }

    #[test]
    fn attraction_scales_with_both_masses() {
        let a = Entity::new(1.0, 0.0, 0.0);
        let b = Entity::new(1.0, 1.0, 0.0);
        let heavy_a = Entity::new(3.0, 0.0, 0.0);

        assert_relative(attraction(&heavy_a, &b), 3.0 * attraction(&a, &b), 1e-12);
    }

    #[test]
    fn add_force_pulls_along_positive_x() {
        // e1 sits to the right of e2, so e1 is pulled in -x and e2 in +x.
        let (e1, e2) = pull_unit((1.0, 0.0), (0.0, 0.0));

        assert_near(e1.a_x, -1.0, 1e-15);
        assert_near(e1.a_y, 0.0, 1e-15);
        assert_near(e2.a_x, 1.0, 1e-15);
        assert_near(e2.a_y, 0.0, 1e-15);
    }

    #[test]
    fn add_force_pulls_along_negative_x() {
        let (e1, e2) = pull_unit((-1.0, 0.0), (0.0, 0.0));

        assert_near(e1.a_x, 1.0, 1e-15);
        assert_near(e1.a_y, 0.0, 1e-15);
        assert_near(e2.a_x, -1.0, 1e-15);
        assert_near(e2.a_y, 0.0, 1e-15);
    }

    #[test]
    fn add_force_pulls_along_positive_y() {
        let (e1, e2) = pull_unit((0.0, 1.0), (0.0, 0.0));

        assert_near(e1.a_x, 0.0, 1e-15);
        assert_near(e1.a_y, -1.0, 1e-15);
        assert_near(e2.a_x, 0.0, 1e-15);
        assert_near(e2.a_y, 1.0, 1e-15);
    }

    #[test]
    fn add_force_pulls_along_negative_y() {
        let (e1, e2) = pull_unit((0.0, -1.0), (0.0, 0.0));

        assert_near(e1.a_x, 0.0, 1e-15);
        assert_near(e1.a_y, 1.0, 1e-15);
        assert_near(e2.a_x, 0.0, 1e-15);
        assert_near(e2.a_y, -1.0, 1e-15);
    }

    #[test]
    fn add_force_pulls_along_diagonal() {
        // e1 at (1, 1) relative to e2 at the origin: each component is
        // F / sqrt(2) = 0.70710678..., directed toward the origin.
        let (e1, e2) = pull_unit((1.0, 1.0), (0.0, 0.0));
        let component = std::f64::consts::FRAC_1_SQRT_2;

        assert_near(e1.a_x, -component, 1e-12);
        assert_near(e1.a_y, -component, 1e-12);
        assert_near(e2.a_x, component, 1e-12);
        assert_near(e2.a_y, component, 1e-12);
    }

    #[test]
    fn acceleration_is_inversely_proportional_to_mass() {
        let mut e1 = Entity::new(1.0, 1.0, 0.0);
        let mut e2 = Entity::new(4.0, 0.0, 0.0);

        // Force 1 in the +x direction: a_1 = -1 / 1 and a_2 = +1 / 4.
        add_force(&mut e1, &mut e2, 1.0);

        assert_near(e1.a_x, -1.0, 1e-15);
        assert_near(e2.a_x, 0.25, 1e-15);

        // Swap the masses: the lighter body now accelerates four times harder.
        let mut e3 = Entity::new(4.0, 1.0, 0.0);
        let mut e4 = Entity::new(1.0, 0.0, 0.0);
        add_force(&mut e3, &mut e4, 1.0);

        assert_near(e3.a_x, -0.25, 1e-15);
        assert_near(e4.a_x, 1.0, 1e-15);
    }

    #[test]
    fn add_force_conserves_momentum() {
        // Equal and opposite forces: the total change of momentum m * a is zero.
        let mut e1 = Entity::new(2.0, 1.5, -0.5);
        let mut e2 = Entity::new(5.0, -2.0, 3.0);

        add_force(&mut e1, &mut e2, 3.7);

        let p_x = e1.mass() * e1.a_x + e2.mass() * e2.a_x;
        let p_y = e1.mass() * e1.a_y + e2.mass() * e2.a_y;
        assert_near(p_x, 0.0, 1e-12);
        assert_near(p_y, 0.0, 1e-12);
    }

    #[test]
    fn add_force_accumulates_over_several_calls() {
        // Each call adds its contribution, so two calls double the acceleration.
        let (once, _) = pull_unit((1.0, 0.0), (0.0, 0.0));

        let mut e1 = Entity::new(1.0, 1.0, 0.0);
        let mut e2 = Entity::new(1.0, 0.0, 0.0);
        add_force(&mut e1, &mut e2, 1.0);
        add_force(&mut e1, &mut e2, 1.0);

        assert_near(e1.a_x, 2.0 * once.a_x, 1e-15);
        assert_near(e2.a_x, -2.0 * once.a_x, 1e-15);
        assert_near(e1.a_y, 0.0, 1e-15);
        assert_near(e2.a_y, 0.0, 1e-15);
    }
}
