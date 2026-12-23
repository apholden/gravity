//! Shaders for the gravity viewer, written in Rust and compiled to SPIR-V by rust-gpu.
//!
//! The vertex positions are already in Vulkan normalised device coordinates (`-1, -1` is the
//! top left of the window, and `y` points down), so the vertex shader passes them through
//! unchanged, with depth `0` and `w` `1`. The compiled module is committed as
//! `viewer/src/shader.spv`; see the viewer's documentation for how to regenerate it.

#![no_std]

use spirv_std::glam::{Vec2, Vec3, Vec4};
use spirv_std::spirv;

/// Vertex shader: places each vertex at its normalised device position and forwards its colour.
///
/// The position is input location 0 and the colour is input location 1. The colour is output
/// location 0, for the fragment shader.
#[spirv(vertex)]
pub fn main_vs(
    #[spirv(location = 0)] position: Vec2,
    #[spirv(location = 1)] color: Vec3,
    #[spirv(position)] out_position: &mut Vec4,
    #[spirv(location = 0)] out_color: &mut Vec3,
) {
    *out_position = Vec4::new(position.x, position.y, 0.0, 1.0);
    *out_color = color;
}

/// Fragment shader: paints each fragment with the colour interpolated from the vertices.
///
/// The colour is input location 0, written by [`main_vs`], and the result is output location 0,
/// which is the colour attachment.
#[spirv(fragment)]
pub fn main_fs(#[spirv(location = 0)] color: Vec3, output: &mut Vec4) {
    *output = Vec4::new(color.x, color.y, color.z, 1.0);
}
