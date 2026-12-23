//! Advancing bodies through time with the classical fourth-order Runge-Kutta method.

use crate::entity::Entity;
use crate::physics::Gravity;

/// Weight of the half-step stages in the Runge-Kutta stage states.
const HALF: f64 = 0.5;
/// Weight of the full RK4 combination, `dt / 6`.
const SIXTH: f64 = 1.0 / 6.0;
/// Weight of the two midpoint slopes in the RK4 combination.
const MIDPOINT_WEIGHT: f64 = 2.0;

/// A two-component vector: a position, velocity or acceleration of one body.
type Vec2 = (f64, f64);

/// Returns `base + scale * slope`, component-wise, for each body.
///
/// The operations are written in this order on purpose: the printed output depends on the
/// floating-point rounding of `scale * slope` being added to `base`.
fn offset(base: &[Vec2], scale: f64, slope: &[Vec2]) -> Vec<Vec2> {
    base.iter()
        .zip(slope)
        .map(|(&(b_x, b_y), &(s_x, s_y))| (b_x + scale * s_x, b_y + scale * s_y))
        .collect()
}

/// Returns `k1 + 2 * k2 + 2 * k3 + k4`, component-wise, for each body.
///
/// The sum is accumulated left to right, because the printed output depends on the rounding order.
fn weighted_sum(k1: &[Vec2], k2: &[Vec2], k3: &[Vec2], k4: &[Vec2]) -> Vec<Vec2> {
    k1.iter()
        .zip(k2)
        .zip(k3)
        .zip(k4)
        .map(|(((&(a_x, a_y), &(b_x, b_y)), &(c_x, c_y)), &(d_x, d_y))| {
            (
                a_x + MIDPOINT_WEIGHT * b_x + MIDPOINT_WEIGHT * c_x + d_x,
                a_y + MIDPOINT_WEIGHT * b_y + MIDPOINT_WEIGHT * c_y + d_y,
            )
        })
        .collect()
}

/// Advances every entity by one time step `dt` using the classical fourth-order Runge-Kutta
/// method.
///
/// Each body's state is its position and velocity, and the derivative of that state is its
/// velocity together with the acceleration from [`Gravity::accelerations`]. Four slopes
/// are evaluated, at the start, twice at the midpoint, and at the end of the step. The new state
/// is the start state plus `dt / 6` times the weighted average of the slopes.
///
/// The slopes are evaluated at the positions and velocities given by the stages, so the mass of each body is
/// the only property taken from the entities; their current positions and velocities are the
/// starting state.
///
/// `gravity` is the law that the bodies follow, and `softening_length` softens it at short range.
/// Zero gives no softening.
pub fn rk4_step(entities: &mut [Entity], dt: f64, gravity: Gravity, softening_length: f64) {
    let pos0: Vec<Vec2> = entities.iter().map(|e| (e.x, e.y)).collect();
    let vel0: Vec<Vec2> = entities.iter().map(|e| (e.v_x, e.v_y)).collect();
    let half = dt * HALF;

    // Stage 1: slopes at the starting state.
    let acc1 = gravity.accelerations(entities, &pos0, &vel0, softening_length);

    // Stage 2: slopes at the midpoint, reached with the stage 1 slopes.
    let pos1 = offset(&pos0, half, &vel0);
    let vel1 = offset(&vel0, half, &acc1);
    let acc2 = gravity.accelerations(entities, &pos1, &vel1, softening_length);

    // Stage 3: slopes at the midpoint, reached with the stage 2 slopes.
    let pos2 = offset(&pos0, half, &vel1);
    let vel2 = offset(&vel0, half, &acc2);
    let acc3 = gravity.accelerations(entities, &pos2, &vel2, softening_length);

    // Stage 4: slopes at the end of the step, reached with the stage 3 slopes.
    let pos3 = offset(&pos0, dt, &vel2);
    let vel3 = offset(&vel0, dt, &acc3);
    let acc4 = gravity.accelerations(entities, &pos3, &vel3, softening_length);

    // Combine the slopes: state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4).
    let pos_slope = weighted_sum(&vel0, &vel1, &vel2, &vel3);
    let vel_slope = weighted_sum(&acc1, &acc2, &acc3, &acc4);
    let pos_next = offset(&pos0, dt * SIXTH, &pos_slope);
    let vel_next = offset(&vel0, dt * SIXTH, &vel_slope);

    for ((entity, &(x, y)), &(v_x, v_y)) in entities.iter_mut().zip(&pos_next).zip(&vel_next) {
        entity.x = x;
        entity.y = y;
        entity.v_x = v_x;
        entity.v_y = v_y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{C, G};

    /// Asserts that `actual` is within an absolute tolerance of `expected`.
    fn assert_near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }

    /// Asserts that `actual` is within a relative tolerance of `expected`.
    fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
        let error = ((actual - expected) / expected).abs();
        assert!(
            error <= tolerance,
            "expected {expected}, got {actual} (relative error {error})"
        );
    }

    /// Total kinetic plus gravitational potential energy.
    fn energy(entities: &[Entity]) -> f64 {
        let kinetic: f64 = entities
            .iter()
            .map(|e| 0.5 * e.mass() * (e.v_x * e.v_x + e.v_y * e.v_y))
            .sum();
        let mut potential = 0.0;
        for i in 0..entities.len() {
            for j in 0..i {
                let dx = entities[i].x - entities[j].x;
                let dy = entities[i].y - entities[j].y;
                let r = (dx * dx + dy * dy).sqrt();
                potential -= G * entities[i].mass() * entities[j].mass() / r;
            }
        }
        kinetic + potential
    }

    /// Total momentum (p_x, p_y).
    fn momentum(entities: &[Entity]) -> (f64, f64) {
        entities.iter().fold((0.0, 0.0), |(p_x, p_y), e| {
            (p_x + e.mass() * e.v_x, p_y + e.mass() * e.v_y)
        })
    }

    /// Two equal bodies of mass `m` at (`r`, 0) and (-`r`, 0), moving on a circular orbit about
    /// the origin. Returns the bodies and the angular velocity of the orbit.
    ///
    /// The centripetal acceleration of each body is G * m / (2r)^2, which must equal
    /// omega^2 * r, so omega = sqrt(G * m / (4 r^3)). Each body starts with speed omega * r in
    /// the +y direction (body 0) and -y direction (body 1).
    fn circular_pair(m: f64, r: f64) -> (Vec<Entity>, f64) {
        let omega = (G * m / (4.0 * r * r * r)).sqrt();
        let mut a = Entity::new(m, r, 0.0);
        let mut b = Entity::new(m, -r, 0.0);
        a.v_y = omega * r;
        b.v_y = -omega * r;
        (vec![a, b], omega)
    }

    /// Integrates the circular pair to time `t_end` in `steps` equal steps and returns the
    /// distance of body 0 from its analytic position.
    fn orbit_error(steps: usize, t_end: f64) -> f64 {
        // 1/G makes G * m = 1, so the orbit is of order one: omega = 4 for r = 0.25, period
        // about 1.57.
        let m = 1.0 / G;
        let r = 0.25;
        let (mut bodies, omega) = circular_pair(m, r);
        let dt = t_end / steps as f64;
        for _ in 0..steps {
            rk4_step(&mut bodies, dt, Gravity::Newtonian, 0.0);
        }
        let angle = omega * t_end;
        let (expected_x, expected_y) = (r * angle.cos(), r * angle.sin());
        let err_x = bodies[0].x - expected_x;
        let err_y = bodies[0].y - expected_y;
        err_x.hypot(err_y)
    }

    #[test]
    fn lone_moving_body_travels_in_a_straight_line() {
        // With no other bodies there is no acceleration, so the velocity is constant and the
        // position advances by v * t.
        let mut bodies = vec![Entity::new(2.0, 1.0, -2.0)];
        bodies[0].v_x = 1.5;
        bodies[0].v_y = -0.5;
        let dt = 0.01;
        let steps = 500;

        for _ in 0..steps {
            rk4_step(&mut bodies, dt, Gravity::Newtonian, 0.0);
        }

        let t = dt * steps as f64;
        let body = &bodies[0];
        assert_near(body.v_x, 1.5, 1e-15);
        assert_near(body.v_y, -0.5, 1e-15);
        assert_near(body.x, 1.0 + 1.5 * t, 1e-12);
        assert_near(body.y, -2.0 - 0.5 * t, 1e-12);
    }

    #[test]
    fn two_equal_bodies_approach_symmetrically() {
        // Bodies of mass 1 at x = -1 and x = 1 pull on each other equally. After several steps
        // they stay mirror images of each other across the origin, and they meet in the middle.
        let mut bodies = vec![Entity::new(1.0, -1.0, 0.0), Entity::new(1.0, 1.0, 0.0)];
        let dt = 0.01;

        for _ in 0..50 {
            rk4_step(&mut bodies, dt, Gravity::Newtonian, 0.0);
            let [left, right] = bodies.as_slice() else {
                panic!("expected two bodies");
            };
            assert_near(left.x, -right.x, 1e-12);
            assert_near(left.y, right.y, 1e-12);
            assert_near(left.v_x, -right.v_x, 1e-12 * (1.0 + left.v_x.abs()));
            assert!(left.v_x > 0.0, "left body should move right");
            assert!(right.v_x < 0.0, "right body should move left");
        }
    }

    #[test]
    fn one_step_from_rest_matches_taylor_expansion() {
        // Masses 1/G make each body's acceleration G * m / d^2 = 1 / d^2, which is 1 at the
        // starting separation d = 1.
        //
        // Let d(t) be the separation. Then d'' = -2 / d^2 and d'(0) = 0, which gives
        // d(t) = 1 - t^2 + O(t^4). The acceleration of body 0 is a(t) = 1 / d(t)^2, which is
        // 1 + 2 t^2 + O(t^4), so its velocity is v(t) = t + 2 t^3 / 3 + O(t^5) and its position is
        // x(t) = t^2 / 2 + t^4 / 6 + O(t^6).
        //
        // Semi-implicit Euler would instead give v = a * dt and x = a * dt^2 (twice the
        // correct position), so the position check catches that error.
        let m = 1.0 / G;
        let mut bodies = vec![Entity::new(m, 0.0, 0.0), Entity::new(m, 1.0, 0.0)];
        let dt = 0.01;

        rk4_step(&mut bodies, dt, Gravity::Newtonian, 0.0);

        let expected_v = dt + 2.0 * dt.powi(3) / 3.0;
        let expected_x = dt * dt / 2.0 + dt.powi(4) / 6.0;
        assert_relative(bodies[0].v_x, expected_v, 1e-7);
        assert_relative(bodies[0].x, expected_x, 1e-7);
        assert_relative(bodies[1].v_x, -expected_v, 1e-7);
        assert_relative(bodies[1].x, 1.0 - expected_x, 1e-7);
        assert_near(bodies[0].v_y, 0.0, 1e-20);
        assert_near(bodies[0].y, 0.0, 1e-20);
    }

    #[test]
    fn converges_at_fourth_order_on_a_circular_orbit() {
        // Halving the step should cut the global error by 2^4 = 16.
        let t_end = 1.0;
        let coarse = orbit_error(100, t_end);
        let fine = orbit_error(200, t_end);

        let ratio = coarse / fine;
        assert!(
            (12.0..=20.0).contains(&ratio),
            "error ratio {ratio} is not near 16 (coarse {coarse}, fine {fine})"
        );
    }

    #[test]
    fn energy_and_momentum_are_conserved_over_an_orbit() {
        // One full period of the circular orbit: omega = 4, so T = 2 pi / 4.
        let (mut bodies, omega) = circular_pair(1.0 / G, 0.25);
        let period = 2.0 * std::f64::consts::PI / omega;
        let dt = 0.001;
        let steps = (period / dt).round() as usize;

        let energy_0 = energy(&bodies);
        let (p_x_0, p_y_0) = momentum(&bodies);
        let mut max_energy_error: f64 = 0.0;
        for _ in 0..steps {
            rk4_step(&mut bodies, dt, Gravity::Newtonian, 0.0);
            max_energy_error =
                max_energy_error.max(((energy(&bodies) - energy_0) / energy_0).abs());
        }

        assert!(
            max_energy_error <= 1e-9,
            "relative energy drift {max_energy_error} exceeds 1e-9"
        );

        // Momentum starts at zero and must stay there, to rounding.
        let (p_x, p_y) = momentum(&bodies);
        let scale = bodies
            .iter()
            .map(|e| e.mass() * (e.v_x.abs() + e.v_y.abs()))
            .sum::<f64>();
        assert!(
            p_x.abs() <= 1e-12 * scale,
            "x momentum {p_x} (initial {p_x_0})"
        );
        assert!(
            p_y.abs() <= 1e-12 * scale,
            "y momentum {p_y} (initial {p_y_0})"
        );
    }

    /// The angle that the periapsis of a two-body orbit turns through in one revolution.
    ///
    /// The bodies have `G * m / c^2` of `length_a` and `length_b` metres. The orbit has a
    /// semi-latus rectum of 1 m and an eccentricity of 0.5, and starts at periapsis on the x axis.
    fn precession(length_a: f64, length_b: f64, gravity: Gravity) -> f64 {
        let total = length_a + length_b;
        let distance = 1.0 / 1.5;
        let speed = C * total.sqrt() * 1.5;
        let body = |length: f64, share: f64| {
            let mut body = Entity::new(length * C * C / G, share * distance, 0.0);
            body.v_y = share * speed;
            body
        };
        let mut bodies = vec![
            body(length_a, length_b / total),
            body(length_b, -length_a / total),
        ];

        let period = 2.0 * std::f64::consts::PI * (1.0_f64 / 0.75).powf(1.5) / (C * total.sqrt());
        let steps_per_orbit = 10_000;
        let dt = period / f64::from(steps_per_orbit);

        // The distance is shortest where x . v turns from negative to positive.
        let mut previous = (0.0, 0.0);
        for step in 0..2 * steps_per_orbit {
            rk4_step(&mut bodies, dt, gravity, 0.0);
            let (x, y) = (bodies[0].x - bodies[1].x, bodies[0].y - bodies[1].y);
            let (v_x, v_y) = (bodies[0].v_x - bodies[1].v_x, bodies[0].v_y - bodies[1].v_y);
            let radial = x * v_x + y * v_y;
            let angle = y.atan2(x);
            if step > 0 && previous.0 < 0.0 && radial >= 0.0 {
                let fraction = previous.0 / (previous.0 - radial);
                return previous.1 + fraction * (angle - previous.1);
            }
            previous = (radial, angle);
        }
        panic!("the orbit did not return to periapsis");
    }

    #[test]
    fn relativistic_orbits_precess_by_the_known_angle() {
        // General relativity turns the periapsis by 6 pi G M / (c^2 p) per revolution, where M is
        // the total mass and p the semi-latus rectum, whatever the ratio of the masses.
        let expected = 6.0 * std::f64::consts::PI * 1e-5;
        for (a, b) in [(1e-5, 1e-15), (5e-6, 5e-6), (2.5e-6, 7.5e-6)] {
            assert_relative(precession(a, b, Gravity::GeneralRelativity), expected, 1e-3);
            assert_near(precession(a, b, Gravity::Newtonian), 0.0, 1e-3 * expected);
        }
    }

    /// Total momentum to first post-Newtonian order, with softening length `s`.
    fn relativistic_momentum(entities: &[Entity], s: f64) -> (f64, f64) {
        let mut total = (0.0, 0.0);
        for (i, a) in entities.iter().enumerate() {
            let mut factor = 1.0 + 0.5 * (a.v_x * a.v_x + a.v_y * a.v_y) / (C * C);
            for (j, b) in entities.iter().enumerate() {
                if i == j {
                    continue;
                }
                let (x, y) = (a.x - b.x, a.y - b.y);
                let r_squared = x * x + y * y + s * s;
                let half_potential = 0.5 * G * b.mass() / r_squared.sqrt() / (C * C);
                factor -= half_potential;
                let along = a.mass() * half_potential * (x * a.v_x + y * a.v_y) / r_squared;
                total.0 -= along * x;
                total.1 -= along * y;
            }
            total.0 += a.mass() * a.v_x * factor;
            total.1 += a.mass() * a.v_y * factor;
        }
        total
    }

    #[test]
    fn relativistic_momentum_of_three_bodies_is_conserved() {
        // The Newtonian momentum drifts by terms of order 1 / c^2. The relativistic momentum
        // cancels them, so it drifts far less. This covers the terms that need a third body.
        for softening_length in [0.0, 0.3] {
            let body = |length: f64, x, y, v_x: f64, v_y: f64| {
                let mut body = Entity::new(length * C * C / G, x, y);
                body.v_x = v_x * C;
                body.v_y = v_y * C;
                body
            };
            let mut bodies = vec![
                body(1e-6, 0.0, 0.0, 2e-4, -5e-4),
                body(2e-6, 1.0, 0.2, 3e-4, 9e-4),
                body(3e-6, -0.3, 1.1, -7e-4, 1e-4),
            ];
            let newtonian_0 = momentum(&bodies);
            let relativistic_0 = relativistic_momentum(&bodies, softening_length);
            for _ in 0..1_000 {
                rk4_step(
                    &mut bodies,
                    0.5 / C,
                    Gravity::GeneralRelativity,
                    softening_length,
                );
            }

            let drift = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1);
            let newtonian = drift(momentum(&bodies), newtonian_0);
            let relativistic = drift(
                relativistic_momentum(&bodies, softening_length),
                relativistic_0,
            );
            assert!(
                relativistic < 1e-3 * newtonian,
                "momentum drifted by {relativistic}, against {newtonian} for the Newtonian sum"
            );
        }
    }

    #[test]
    fn empty_system_steps_without_panicking() {
        let mut bodies: Vec<Entity> = Vec::new();
        rk4_step(&mut bodies, 0.1, Gravity::Newtonian, 0.0);
        assert!(bodies.is_empty());
    }
}
