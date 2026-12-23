//! The gravitational acceleration between bodies.

use crate::entity::Entity;

/// The gravitational constant, in m^3 kg^-1 s^-2.
pub const G: f64 = 6.67430e-11;

/// Computes the gravitational acceleration of every entity at the given positions.
///
/// The entities supply only their masses. Their own positions are ignored, so the caller can
/// evaluate the accelerations at trial positions, as the Runge-Kutta integrator does.
///
/// Each pair of entities attracts with Newton's law of universal gravitation,
///
/// ```text
/// F = G * m_i * m_j / r^2
/// ```
///
/// softened at short range as described below, which is split into components along the line joining the pair. Each body's acceleration is
/// its component divided by its own mass (Newton's second law), so the two accelerations of a
/// pair are equal and opposite in momentum: `m_i * a_i + m_j * a_j = 0`.
///
/// `softening_length` is the Plummer softening length `s`, in metres. It replaces `1 / r^2` with
/// `r / (r^2 + s^2)^(3/2)`, so the pull of a pair stays finite and falls to zero as the bodies meet,
/// and is almost unchanged when `r` is much longer than `s`. Zero gives exactly Newton's law.
///
/// Returns one `(a_x, a_y)` pair per entity, in the same order as `entities`.
///
/// # Panics
///
/// Panics if `entities` and `positions` have different lengths.
pub fn accelerations(
    entities: &[Entity],
    positions: &[(f64, f64)],
    softening_length: f64,
) -> Vec<(f64, f64)> {
    assert_eq!(
        entities.len(),
        positions.len(),
        "one position is needed per entity"
    );

    let softening_squared = softening_length * softening_length;
    let n = entities.len();
    let mut acc = vec![(0.0, 0.0); n];

    for i in 0..n {
        for j in 0..i {
            let dx = positions[i].0 - positions[j].0;
            let dy = positions[i].1 - positions[j].1;
            let d_squared = dx * dx + dy * dy;

            let m_i = entities[i].mass();
            let m_j = entities[j].mass();
            // Without softening, `softened` equals `d_squared` and the square root is exactly 1, so
            // the result is bit-for-bit that of G * m_i * m_j / d_squared.
            let softened = d_squared + softening_squared;
            let f = G * m_i * m_j / softened * (d_squared / softened).sqrt();

            let theta = dy.atan2(dx);
            let f_x = f * theta.cos();
            let f_y = f * theta.sin();

            acc[i].0 -= f_x / m_i;
            acc[i].1 -= f_y / m_i;
            acc[j].0 += f_x / m_j;
            acc[j].1 += f_y / m_j;
        }
    }

    acc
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

    /// Accelerations of two unit-mass entities at `p1` and `p2`, with the entities placed at the
    /// same positions as the arguments.
    fn pull_unit(p1: (f64, f64), p2: (f64, f64)) -> [(f64, f64); 2] {
        let entities = [Entity::new(1.0, p1.0, p1.1), Entity::new(1.0, p2.0, p2.1)];
        let positions = [p1, p2];
        let acc = accelerations(&entities, &positions, 0.0);
        [acc[0], acc[1]]
    }

    #[test]
    fn known_value() {
        // Masses 1 and 2 at distance 5 (a 3-4-5 triangle). Body 0 is pulled toward body 1 by
        // G * 2 / 25 = 5.33944e-12, along (3, 4) / 5. Body 1 is pulled toward body 0 by
        // G * 1 / 25 = 2.66972e-12, along (-3, -4) / 5.
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(2.0, 3.0, 4.0)];
        let positions = [(0.0, 0.0), (3.0, 4.0)];
        let acc = accelerations(&entities, &positions, 0.0);

        assert_relative(acc[0].0, 5.33944e-12 * 0.6, 1e-12);
        assert_relative(acc[0].1, 5.33944e-12 * 0.8, 1e-12);
        assert_relative(acc[1].0, -2.66972e-12 * 0.6, 1e-12);
        assert_relative(acc[1].1, -2.66972e-12 * 0.8, 1e-12);
    }

    #[test]
    fn magnitude_is_inverse_square() {
        // A body at distance d from a mass 1 is accelerated by G / d^2.
        let mass = Entity::new(1.0, 0.0, 0.0);
        let magnitude = |d: f64| {
            let entities = [Entity::new(1.0, 0.0, 0.0), mass.clone()];
            let positions = [(0.0, 0.0), (d, 0.0)];
            let acc = accelerations(&entities, &positions, 0.0);
            acc[1].0.hypot(acc[1].1)
        };

        let near = magnitude(1.0);
        // Doubling the distance quarters the acceleration.
        assert_relative(magnitude(2.0), near / 4.0, 1e-12);
        // Tripling the distance divides the acceleration by nine.
        assert_relative(magnitude(3.0), near / 9.0, 1e-12);
        assert_relative(near, G, 1e-12);
    }

    #[test]
    fn pulls_along_positive_x() {
        // Body 0 sits to the right of body 1, so body 0 is pulled in -x and body 1 in +x.
        let [a0, a1] = pull_unit((1.0, 0.0), (0.0, 0.0));

        assert_near(a0.0, -G, 1e-20);
        assert_near(a0.1, 0.0, 1e-20);
        assert_near(a1.0, G, 1e-20);
        assert_near(a1.1, 0.0, 1e-20);
    }

    #[test]
    fn pulls_along_negative_x() {
        let [a0, a1] = pull_unit((-1.0, 0.0), (0.0, 0.0));

        assert_near(a0.0, G, 1e-20);
        assert_near(a0.1, 0.0, 1e-20);
        assert_near(a1.0, -G, 1e-20);
        assert_near(a1.1, 0.0, 1e-20);
    }

    #[test]
    fn pulls_along_positive_y() {
        let [a0, a1] = pull_unit((0.0, 1.0), (0.0, 0.0));

        assert_near(a0.0, 0.0, 1e-20);
        assert_near(a0.1, -G, 1e-20);
        assert_near(a1.0, 0.0, 1e-20);
        assert_near(a1.1, G, 1e-20);
    }

    #[test]
    fn pulls_along_negative_y() {
        let [a0, a1] = pull_unit((0.0, -1.0), (0.0, 0.0));

        assert_near(a0.0, 0.0, 1e-20);
        assert_near(a0.1, G, 1e-20);
        assert_near(a1.0, 0.0, 1e-20);
        assert_near(a1.1, -G, 1e-20);
    }

    #[test]
    fn pulls_along_diagonal() {
        // Body 0 at (1, 1) relative to body 1 at the origin. Each component of the
        // acceleration is G / 2 / sqrt(2) = G * FRAC_1_SQRT_2 / 2, directed toward the origin.
        let [a0, a1] = pull_unit((1.0, 1.0), (0.0, 0.0));
        let component = G / 2.0 * std::f64::consts::FRAC_1_SQRT_2;

        assert_relative(a0.0, -component, 1e-12);
        assert_relative(a0.1, -component, 1e-12);
        assert_relative(a1.0, component, 1e-12);
        assert_relative(a1.1, component, 1e-12);
    }

    #[test]
    fn acceleration_is_inversely_proportional_to_mass() {
        // Equal and opposite forces, so |a_1| * m_1 = |a_2| * m_2. With masses 1 and 4 the
        // lighter body accelerates four times as hard.
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(4.0, 1.0, 0.0)];
        let positions = [(0.0, 0.0), (1.0, 0.0)];
        let acc = accelerations(&entities, &positions, 0.0);

        // Body 0 (mass 1) is pulled by body 1 (mass 4): G * 4 / 1 = 4G.
        assert_relative(acc[0].0, 4.0 * G, 1e-12);
        // Body 1 (mass 4) is pulled by body 0 (mass 1): G * 1 / 1 = G.
        assert_relative(acc[1].0, -G, 1e-12);
        // Momentum of the pair is equal and opposite.
        assert_relative(
            acc[0].0 * entities[0].mass(),
            -(acc[1].0 * entities[1].mass()),
            1e-12,
        );
    }

    #[test]
    fn momentum_is_conserved() {
        // The sum of m * a over all bodies is zero for any configuration.
        let entities = [
            Entity::new(2.0, 1.5, -0.5),
            Entity::new(5.0, -2.0, 3.0),
            Entity::new(0.7, 0.3, 0.9),
        ];
        let positions = [(1.5, -0.5), (-2.0, 3.0), (0.3, 0.9)];
        let acc = accelerations(&entities, &positions, 0.0);

        let p_x: f64 = entities.iter().zip(&acc).map(|(e, a)| e.mass() * a.0).sum();
        let p_y: f64 = entities.iter().zip(&acc).map(|(e, a)| e.mass() * a.1).sum();
        let scale: f64 = entities
            .iter()
            .zip(&acc)
            .map(|(e, a)| e.mass() * (a.0.abs() + a.1.abs()))
            .sum();
        assert!(scale > 0.0);
        assert_near(p_x, 0.0, 1e-12 * scale);
        assert_near(p_y, 0.0, 1e-12 * scale);
    }

    #[test]
    fn superposition_over_three_bodies() {
        // The acceleration of each body from three bodies is the sum of its accelerations from
        // each of the other two bodies taken alone.
        let entities = [
            Entity::new(1.0, 0.0, 0.0),
            Entity::new(2.0, 1.0, 0.0),
            Entity::new(3.0, 0.0, 1.5),
        ];
        let positions = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.5)];
        let all = accelerations(&entities, &positions, 0.0);

        let pair = |i: usize, j: usize| {
            let es = [entities[i].clone(), entities[j].clone()];
            let ps = [positions[i], positions[j]];
            accelerations(&es, &ps, 0.0)
        };
        let from_01 = pair(0, 1);
        let from_02 = pair(0, 2);
        let from_12 = pair(1, 2);

        // Body 0 gets its contributions from pairs (0, 1) and (0, 2).
        assert_relative(all[0].0, from_01[0].0 + from_02[0].0, 1e-12);
        assert_relative(all[0].1, from_01[0].1 + from_02[0].1, 1e-12);
        // Body 1 from pairs (0, 1) and (1, 2).
        assert_near(all[1].0, from_01[1].0 + from_12[0].0, 1e-12 * G);
        assert_near(all[1].1, from_01[1].1 + from_12[0].1, 1e-12 * G);
        // Body 2 from pairs (0, 2) and (1, 2).
        assert_near(all[2].0, from_02[1].0 + from_12[1].0, 1e-12 * G);
        assert_near(all[2].1, from_02[1].1 + from_12[1].1, 1e-12 * G);
    }

    #[test]
    fn uses_supplied_positions_not_entity_positions() {
        // The entities sit far away, but the supplied positions put the bodies one unit apart.
        let entities = [Entity::new(1.0, 100.0, 100.0), Entity::new(1.0, -50.0, 7.0)];
        let positions = [(1.0, 0.0), (0.0, 0.0)];
        let acc = accelerations(&entities, &positions, 0.0);

        assert_near(acc[0].0, -G, 1e-20);
        assert_near(acc[0].1, 0.0, 1e-20);
        assert_near(acc[1].0, G, 1e-20);
        assert_near(acc[1].1, 0.0, 1e-20);
    }

    /// The pull on a unit mass at distance `r` from another, with softening length `s`.
    fn softened_pull(r: f64, s: f64) -> f64 {
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(1.0, r, 0.0)];
        accelerations(&entities, &[(0.0, 0.0), (r, 0.0)], s)[0].0
    }

    #[test]
    fn softening_follows_the_plummer_law() {
        // r = 3 and s = 4 give r^2 + s^2 = 25, so the pull is G * 3 / 125.
        assert_relative(softened_pull(3.0, 4.0), G * 3.0 / 125.0, 1e-12);
    }

    #[test]
    fn softening_limits_the_pull_only_at_short_range() {
        // Far away, the pull is Newton's. Close in, it falls towards zero instead of growing.
        assert_relative(softened_pull(1_000.0, 0.1), G / 1e6, 1e-7);
        assert_relative(softened_pull(1e-6, 0.1), G * 1e-6 / 1e-3, 1e-7);
    }

    #[test]
    fn softened_bodies_at_one_point_do_not_pull() {
        assert_eq!(softened_pull(0.0, 0.1), 0.0);
    }

    #[test]
    fn lone_body_has_no_acceleration() {
        let entities = [Entity::new(3.0, 1.0, 2.0)];
        let acc = accelerations(&entities, &[(1.0, 2.0)], 0.0);

        assert_eq!(acc, vec![(0.0, 0.0)]);
    }

    #[test]
    fn empty_system_has_no_accelerations() {
        assert!(accelerations(&[], &[], 0.0).is_empty());
    }

    #[test]
    #[should_panic(expected = "one position is needed per entity")]
    fn mismatched_lengths_panic() {
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(1.0, 1.0, 0.0)];
        accelerations(&entities, &[(0.0, 0.0)], 0.0);
    }
}
