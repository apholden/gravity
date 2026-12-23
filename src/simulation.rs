//! Stepping a whole system of bodies through time.

use crate::entity::Entity;
use crate::integrator::rk4_step;

/// Returns the initial state of the three-body system that the binaries simulate.
///
/// The bodies start at rest, placed asymmetrically, so that the system gains angular momentum
/// as it evolves.
pub fn three_bodies() -> Vec<Entity> {
    vec![
        Entity::new(1.0, -1.0, 0.0),
        Entity::new(1.0, 1.0, 0.0),
        Entity::new(2.0, 1.0, 1.0),
    ]
}

/// A system of bodies that is advanced in fixed time steps.
#[derive(Debug, Clone, PartialEq)]
pub struct Simulation {
    entities: Vec<Entity>,
    dt: f64,
}

impl Simulation {
    /// Creates a simulation of `entities`, advanced by `dt` on each step.
    pub fn new(entities: Vec<Entity>, dt: f64) -> Self {
        Self { entities, dt }
    }

    /// Returns the bodies in the system.
    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    /// Advances the system by one time step, using [`rk4_step`].
    pub fn step(&mut self) {
        rk4_step(&mut self.entities, self.dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::G;

    const DT: f64 = 0.01;

    /// Asserts that `actual` is within the absolute tolerance `tol` of `expected`.
    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (tolerance {tol})"
        );
    }

    #[test]
    fn empty_system_steps_without_panicking() {
        let mut sim = Simulation::new(Vec::new(), DT);
        for _ in 0..10 {
            sim.step();
        }
        assert!(sim.entities().is_empty());
    }

    #[test]
    fn lone_body_stays_at_rest() {
        let mut sim = Simulation::new(vec![Entity::new(1.0, 2.0, -3.0)], DT);
        for _ in 0..100 {
            sim.step();
        }

        let body = &sim.entities()[0];
        assert_eq!(body.x, 2.0);
        assert_eq!(body.y, -3.0);
        assert_eq!(body.v_x, 0.0);
        assert_eq!(body.v_y, 0.0);
    }

    #[test]
    fn two_bodies_move_toward_each_other_symmetrically() {
        // Bodies of mass 1 at x = -1 and x = 1 are 2 apart, so the acceleration on each is
        // G * 1 / 2^2 = G / 4, directed toward the other body. The bodies barely move during
        // one step, so the RK4 velocity after one step from rest matches G / 4 * DT to within
        // rounding.
        let mut sim = Simulation::new(
            vec![Entity::new(1.0, -1.0, 0.0), Entity::new(1.0, 1.0, 0.0)],
            DT,
        );
        sim.step();

        let [left, right] = sim.entities() else {
            panic!("expected two entities");
        };
        let expected_speed = G / 4.0 * DT;
        let tol = 1e-9 * expected_speed;

        assert_close(left.v_x, expected_speed, tol);
        assert_close(right.v_x, -expected_speed, tol);
        assert_close(left.v_y, 0.0, tol);
        assert_close(right.v_y, 0.0, tol);
        assert_close(left.v_x + right.v_x, 0.0, tol);
        assert!(left.x > -1.0, "left body should move right");
        assert!(right.x < 1.0, "right body should move left");
    }

    #[test]
    fn all_pairs_interact_in_three_body_system() {
        // Unit masses at (0, 0), (1, 0) and (0, 1). Hand-computed accelerations:
        //   body 0: pulled +x by body 1 (G) and +y by body 2 (G)
        //   body 1: pulled -x by body 0 (G), and toward body 2 (G / 2 along (-1, 1) / sqrt(2))
        //   body 2: pulled -y by body 0 (G), and toward body 1 (G / 2 along (1, -1) / sqrt(2))
        let mut sim = Simulation::new(
            vec![
                Entity::new(1.0, 0.0, 0.0),
                Entity::new(1.0, 1.0, 0.0),
                Entity::new(1.0, 0.0, 1.0),
            ],
            DT,
        );
        sim.step();

        let half_diag = G / (2.0 * 2.0_f64.sqrt());
        let expected = [
            (G, G),
            (-G - half_diag, half_diag),
            (half_diag, -G - half_diag),
        ];
        let tol = 1e-9 * G * DT;

        for (body, (ax, ay)) in sim.entities().iter().zip(expected) {
            assert_close(body.v_x, ax * DT, tol);
            assert_close(body.v_y, ay * DT, tol);
        }
    }

    #[test]
    fn total_momentum_is_conserved() {
        let mut sim = Simulation::new(
            vec![
                Entity::new(1.0, -1.0, 0.0),
                Entity::new(1.0, 1.0, 0.0),
                Entity::new(2.0, 1.0, 1.0),
            ],
            DT,
        );

        let momentum = |sim: &Simulation| {
            sim.entities()
                .iter()
                .fold((0.0, 0.0, 0.0), |(px, py, scale), e| {
                    (
                        px + e.mass() * e.v_x,
                        py + e.mass() * e.v_y,
                        scale + e.mass() * (e.v_x.abs() + e.v_y.abs()),
                    )
                })
        };

        for _ in 0..1_000 {
            sim.step();
        }

        let (px, py, scale) = momentum(&sim);
        assert!(scale > 0.0, "bodies should have moved");
        let tol = 1e-12 * scale;
        assert!(
            px.abs() <= tol,
            "x momentum drifted to {px} (tolerance {tol})"
        );
        assert!(
            py.abs() <= tol,
            "y momentum drifted to {py} (tolerance {tol})"
        );
    }

    #[test]
    fn three_bodies_has_the_initial_state() {
        let bodies = three_bodies();

        let [a, b, c] = bodies.as_slice() else {
            panic!("expected three bodies, got {}", bodies.len());
        };
        assert_eq!((a.mass(), a.x, a.y), (1.0, -1.0, 0.0));
        assert_eq!((b.mass(), b.x, b.y), (1.0, 1.0, 0.0));
        assert_eq!((c.mass(), c.x, c.y), (2.0, 1.0, 1.0));
        for body in &bodies {
            assert_eq!((body.v_x, body.v_y), (0.0, 0.0));
        }
    }

    #[test]
    fn step_matches_rk4_step() {
        let entities = vec![
            Entity::new(1.0, -1.0, 0.0),
            Entity::new(1.0, 1.0, 0.0),
            Entity::new(2.0, 1.0, 1.0),
        ];
        let mut sim = Simulation::new(entities.clone(), DT);
        let mut direct = entities;

        for _ in 0..10 {
            sim.step();
            rk4_step(&mut direct, DT);
        }

        assert_eq!(sim.entities(), direct.as_slice());
    }
}
