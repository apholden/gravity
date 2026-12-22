//! A body's state and how it moves over a time step.

/// An entity in a 2D space.
///
/// An entity has a mass, a position, a velocity and an acceleration. The
/// acceleration is accumulated from gravitational forces (see
/// [`add_force`](crate::physics::add_force)) and consumed by [`Entity::update`].
#[derive(Debug, Clone, PartialEq)]
pub struct Entity {
    mass: f64,
    pub x: f64,
    pub y: f64,
    pub v_x: f64,
    pub v_y: f64,
    pub a_x: f64,
    pub a_y: f64,
}

impl Entity {
    /// Creates an entity at rest, with zero velocity and zero acceleration.
    pub fn new(mass: f64, x: f64, y: f64) -> Self {
        Self {
            mass,
            x,
            y,
            v_x: 0.0,
            v_y: 0.0,
            a_x: 0.0,
            a_y: 0.0,
        }
    }

    /// The entity's mass. It is fixed at construction.
    pub fn mass(&self) -> f64 {
        self.mass
    }

    /// Advances the entity by the time step `dt`.
    ///
    /// The velocity is updated first, from the current acceleration, and the
    /// position is then updated from the new velocity (semi-implicit Euler):
    ///
    /// ```text
    /// v_x = v_x + a_x * dt
    /// v_y = v_y + a_y * dt
    /// x   = x + v_x * dt
    /// y   = y + v_y * dt
    /// ```
    ///
    /// The acceleration is reset to zero afterwards, ready for the next step.
    pub fn update(&mut self, dt: f64) {
        self.v_x += self.a_x * dt;
        self.v_y += self.a_y * dt;
        self.x += self.v_x * dt;
        self.y += self.v_y * dt;

        self.a_x = 0.0;
        self.a_y = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_sets_position_and_mass_with_zero_motion() {
        let e = Entity::new(2.0, 1.0, -3.0);

        assert_eq!(e.mass(), 2.0);
        assert_eq!(e.x, 1.0);
        assert_eq!(e.y, -3.0);
        assert_eq!(e.v_x, 0.0);
        assert_eq!(e.v_y, 0.0);
        assert_eq!(e.a_x, 0.0);
        assert_eq!(e.a_y, 0.0);
    }

    #[test]
    fn update_changes_velocity_before_position() {
        // With a = (2, -4) and dt = 0.5 the new velocity is (1, -2).
        // Semi-implicit Euler moves the position by the *new* velocity:
        // x = 0 + 1 * 0.5 = 0.5 and y = 0 + (-2) * 0.5 = -1.
        // Updating position first would give (0, 0) instead.
        let mut e = Entity::new(1.0, 0.0, 0.0);
        e.a_x = 2.0;
        e.a_y = -4.0;

        e.update(0.5);

        assert_eq!(e.v_x, 1.0);
        assert_eq!(e.v_y, -2.0);
        assert_eq!(e.x, 0.5);
        assert_eq!(e.y, -1.0);
    }

    #[test]
    fn update_resets_acceleration() {
        let mut e = Entity::new(1.0, 0.0, 0.0);
        e.a_x = 3.0;
        e.a_y = 7.0;

        e.update(0.1);

        assert_eq!(e.a_x, 0.0);
        assert_eq!(e.a_y, 0.0);
    }

    #[test]
    fn constant_velocity_without_acceleration() {
        // v = (3, -2), dt = 0.5: each step moves (1.5, -1.0).
        // After four steps the position is (6, -4) and the velocity is unchanged.
        let mut e = Entity::new(1.0, 0.0, 0.0);
        e.v_x = 3.0;
        e.v_y = -2.0;

        for _ in 0..4 {
            e.update(0.5);
        }

        assert_eq!(e.v_x, 3.0);
        assert_eq!(e.v_y, -2.0);
        assert_eq!(e.x, 6.0);
        assert_eq!(e.y, -4.0);
    }
}
