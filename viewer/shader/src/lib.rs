//! Shaders for the gravity viewer, written in Rust and compiled to SPIR-V by rust-gpu.
//!
//! The CPU sends the bodies' state in model coordinates (metres, `y` up) in one storage buffer,
//! and the numbers that are the same for the whole frame in [`Params`]. The rest is done here:
//!
//! 1. The vertex shaders read the buffer and convert from metres to window pixels (`y` down).
//! 2. The tessellation shaders build the shapes in pixels: a quad for each trail segment, a fan
//!    for each dot, and a shaft and a head for each velocity arrow. They end in Vulkan normalised
//!    device coordinates, where `-1, -1` is the top left of the window.
//! 3. The fragment shader paints the interpolated colour.
//!
//! The code is in one module for each of the shapes, `trails`, `dots` and `arrows`, plus `common`,
//! which holds what they share, including the fragment shader, and `buffer`, which reads the
//! storage buffer. Each shape's entry points are named by their module path, such as
//! `trails::trail_vs`, which is how the viewer finds them.
//!
//! The viewer also depends on this crate, for [`Params`] and the layout of the buffer, so that the
//! two sides cannot disagree. The compiled module is committed as `viewer/src/shader.spv`; see the
//! viewer's documentation for how to regenerate it.
//!
//! # The buffer
//!
//! With `s` previous positions for each body, the buffer is an array of `f32` that holds:
//!
//! - the ages of the `s` previous positions, in simulated seconds, newest first;
//! - for each body, [`body_floats`]`(s)` numbers: its position (4), its velocity (2), its linear
//!   RGB colour (3), then its `s` previous positions (4 each), newest first.
//!
//! A position is four numbers, the high parts of `x` and `y` and then their low parts, from
//! [`split`]. The two parts together keep the precision that one `f32` would lose when the bodies
//! are far from the origin compared with the size of the view.

#![cfg_attr(target_arch = "spirv", no_std)]

mod buffer;

pub mod arrows;
pub mod common;
pub mod dots;
pub mod trails;

pub use arrows::ARROW_PATCHES;
pub use buffer::body_floats;
#[cfg(not(target_arch = "spirv"))]
pub use buffer::split;
pub use common::{to_pixels, Params, BODY_PATCH_POINTS};
pub use trails::TRAIL_PATCH_POINTS;
