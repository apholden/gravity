//! A simple simulation of gravity, Newtonian or relativistic, acting on multiple bodies in 2D.
//!
//! - [`entity`]: a body's state: its mass, position and velocity.
//! - [`physics`]: the gravitational acceleration between bodies.
//! - [`integrator`]: advancing bodies through time with fourth-order Runge-Kutta.
//! - [`simulation`]: stepping a whole system of bodies through time.
//! - [`scene_file`]: reading the initial bodies from a TOML file.
//! - [`mod@format`]: rendering bodies as text.
//! - [`message`]: printing error messages safely.

pub mod entity;
pub mod format;
pub mod integrator;
pub mod message;
pub mod physics;
pub mod scene_file;
pub mod simulation;
