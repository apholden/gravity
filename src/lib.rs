//! A simple simulation of Newtonian gravity acting on multiple bodies in 2D.
//!
//! - [`entity`]: a body's state and how it moves over a time step.
//! - [`physics`]: the gravitational force between bodies.
//! - [`simulation`]: stepping a whole system of bodies through time.
//! - [`mod@format`]: rendering bodies as text.

pub mod entity;
pub mod format;
pub mod physics;
pub mod simulation;
