//! A body's state: its fixed mass, position and velocity.

/// An entity in a 2D space.
///
/// An entity has a mass, a position and a velocity. The mass is fixed at construction. The
/// position and velocity are public so that integrators such as [`crate::integrator::rk4_step`]
/// can update them directly.
#[derive(Debug, Clone, PartialEq)]
pub struct Entity {
    mass: f64,
    pub x: f64,
    pub y: f64,
    pub v_x: f64,
    pub v_y: f64,
}

impl Entity {
    /// Creates an entity at rest, with zero velocity, at position (`x`, `y`).
    pub fn new(mass: f64, x: f64, y: f64) -> Self {
        Self {
            mass,
            x,
            y,
            v_x: 0.0,
            v_y: 0.0,
        }
    }

    /// The entity's mass. It is fixed at construction.
    pub fn mass(&self) -> f64 {
        self.mass
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_sets_mass_and_position_with_zero_velocity() {
        let e = Entity::new(2.0, 1.0, -3.0);

        assert_eq!(e.mass(), 2.0);
        assert_eq!(e.x, 1.0);
        assert_eq!(e.y, -3.0);
        assert_eq!(e.v_x, 0.0);
        assert_eq!(e.v_y, 0.0);
    }

    #[test]
    fn new_keeps_zero_and_negative_coordinates() {
        let e = Entity::new(0.5, 0.0, -0.0);

        assert_eq!(e.mass(), 0.5);
        assert_eq!(e.x, 0.0);
        assert_eq!(e.y, 0.0);
        assert!(e.y.is_sign_negative());
    }
}
