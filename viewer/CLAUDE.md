# viewer

`gravity-viewer` is a workspace member that shows the `gravity` bodies in a window, drawn with Vulkan.

## Commands

- `cargo run -p gravity-viewer --release`: open the window with `scene.toml`. Add `-- <file>` for another scene.
- `cargo test -p gravity-viewer`: unit tests for this crate. Add `-p gravity-viewer-shader` for the geometry, which is in the shader crate and is tested on the CPU.
- Regenerate the shader after any change to `shader/`, then commit `src/shader.spv`:

```sh
# Once: install the shader compiler. It pins its own nightly Rust toolchain.
cargo install cargo-gpu --version 0.11.0 --locked

# From the repository root: rebuild the shader, then finish it and write it into the crate.
cargo gpu build \
  --shader-crate viewer/shader \
  --target spirv-unknown-vulkan1.2 \
  --output-dir target/shader
cargo run -p gravity-viewer-shader --example finish_shader -- \
  target/shader/gravity_viewer_shader.spv viewer/src/shader.spv
```

## Layout

- `src/main.rs`: the winit 0.30 event loop, the `--dpi` option and the scene file argument. The time scale and the window and drawing settings come from the `[viewer]` section of the scene file, and the law of gravity and the softening length from `[physics]`.
- `src/renderer.rs`: the raw `ash` renderer. It is the only module that uses `unsafe`.
- `src/scene.rs`: what the GPU is sent each frame: `params`, the push constants, and `body_data`, the storage buffer of the bodies and their previous positions in model coordinates. It also converts the scene file's colours to linear RGB.
- `src/trails.rs`: `Trails`, the recent positions of all bodies in metres, which `scene::body_data` sends for the trails.
- `src/viewport.rs`: `Viewport`, the region that the window shows: its centre in metres, its scale in pixels per metre and the window size. The vertex shaders apply it.
- `src/shader.spv`: the compiled shader, committed to the repository.
- `shader/`: the `gravity-viewer-shader` crate, written in rust-gpu with `spirv-std`. The viewer also depends on it, for `Params` and the buffer layout. Its `finish_shader` example is the last step of building `src/shader.spv`. Its modules:
  - `shader/src/lib.rs`: the crate docs, with the buffer layout, and the re-exports of the public API.
  - `shader/src/common.rs`: `Params`, the fragment shader, and the conversions to pixels and clip space that all the shapes share.
  - `shader/src/buffer.rs`: the layout of the storage buffer and how the shaders read a body from it.
  - `shader/src/trails.rs`, `dots.rs` and `arrows.rs`: the vertex and tessellation shaders of each shape, with its helpers and tests.

## Invariants

- The shader is written in rust-gpu. `src/shader.spv` is what the build uses, so a normal build needs only stable Rust. Regenerate and commit `src/shader.spv` with every shader change.
- The shader is compiled for `spirv-unknown-vulkan1.2`, which uses the Vulkan memory model. The renderer requests Vulkan 1.2, requires `vulkanMemoryModel` on the device and enables it. Do not lower the API version without changing the shader target.
- The CPU sends model coordinates and does no geometry. The vertex shaders convert metres to window pixels, and the tessellation shaders build the shapes in pixels and end in Vulkan NDC: (-1, -1) is the top left and y points down.
- The storage buffer holds the ages of the previous positions, then for each body its position, velocity and colour followed by its previous positions, newest first. The module docs of `shader/src/lib.rs` give the exact layout, and the constants in `shader/src/buffer.rs` are private to that crate, so `scene::body_data` must follow the docs.
- Within each module of `shader/src/`, the constants and types come first, then the entry points in the order vertex, tessellation control, tessellation evaluation, then the helper functions in alphabetical order, then the tests.
- rust-gpu names each entry point by its module path, so `build_pipelines` in `renderer.rs` looks them up as `trails::trail_vs`, `dots::dot_tcs`, `arrows::arrow_tes`, `common::main_fs` and so on. Renaming a module or an entry point means changing those strings too.
- Each position, and the viewport's centre, is sent as a high and a low `f32` whose sum is close to the `f64` (`split`). The shader subtracts them part by part. A single `f32` would make bodies far from the origin jump between pixels.
- `Params` has no padding and must stay within 128 bytes, the push constant size that Vulkan guarantees. A test checks its field offsets.
- There is one pipeline each for trails, dots and arrows, all drawing patches with no vertex input: a segment is a patch of two points that becomes a quad, a dot is a patch of one point that becomes a fan of 48 triangles, and an arrow is two patches of one point, its shaft and its head. A tessellation level of zero drops a patch with nothing to draw, such as the arrow of a body at rest.
- The device must support `tessellationShader`, which the renderer checks and enables.
- rust-gpu 0.11 cannot emit the `Patch` decoration, which the tessellation level built-ins need, so the `finish_shader` example adds it to the compiled module. Never copy cargo-gpu's output straight to `src/shader.spv`: a test fails if the decorations are missing. The `Tessellation` capability is set in `shader/Cargo.toml`.
- `finish_shader` is a stopgap. Watch the rust-gpu project (https://github.com/Rust-GPU/rust-gpu), and check its release notes whenever `spirv-std` or `cargo-gpu` is upgraded, for a way to emit `Patch`. Once it has one, mark the `tess_level_outer` and `tess_level_inner` parameters in `shader/src/trails.rs`, `shader/src/dots.rs` and `shader/src/arrows.rs` with it if they need it, check with `spirv-dis` that the compiled module has both decorations, then delete `shader/examples/finish_shader.rs` and its `[[example]]` entry in `shader/Cargo.toml`, and go back to copying the compiled module to `src/shader.spv` in the steps here and in `README.md`.
- Without a `viewport` setting, `Viewport::fit` uses only the initial bodies and the window size. With one, `Viewport::show` uses only that region and the window size. Neither follows the moving bodies, and the viewport is refitted only on resize.
- The renderer draws trails, then dots, then arrows, so the dots and arrows cover the trails and no dot hides an arrow.
- The renderer has no blending, so a trail fades by its colour, not by transparency: each end of a trail segment is blended in linear RGB from the body's colour at age zero towards `background` at `trail_seconds` and older. `trail_vertex` in the shader crate orders the segments oldest first, and within a time, body by body, so that newer, brighter segments cover older, fainter ones.
- `Trails` keeps at most about `MAX_SAMPLES` (1024) samples, thinned so that a new sample is kept only after `trail_seconds / MAX_SAMPLES` of simulated time. It records nothing when `trail_seconds` is zero. `App` calls `Trails::start` on `resumed` and `Trails::advance` after each `rk4_step`, so a pause adds no samples.
- Dots are `dot_diameter_mm` across (4 mm in the default scene): the physical pixels per millimetre come from `--dpi`, or from 96 dpi times the scale factor by default.
- The simulation advances at `time_scale` (1,500 simulated seconds per real second in the default scene), so all the bodies of the default scene stay in the fixed view for about 83 real seconds. A real gap between frames longer than `max_frame_seconds` (1 s in the default scene) is a pause: no step is taken and the clock restarts. Hidden windows also restart the clock.
- `arrow_seconds` sets arrow length: speed times `arrow_seconds` times the viewport scale, so the tip is where the body would be after 20,000 simulated seconds in the default scene. Arrows are drawn in the body's colour.
- The `[viewer]` settings live only in the scene file, with no defaults in the code. Both programs require every key except the optional `viewport`, so `scene.toml` must give all the required ones.
- `ash` uses its default `loaded` feature, so `libvulkan` is opened at run time and the build needs no Vulkan SDK.
- Every `unsafe` block has a `// SAFETY:` comment. The renderer waits for the device to be idle before destroying anything, apart from a frame's body buffer, for which it waits for that frame's fence. It destroys the surface before the window.
- Every Vulkan object goes into `Context` or `Renderer` as soon as it is created, so that their `Drop` frees it when a later step fails. Handles that do not exist yet are null, which Vulkan's destroy functions ignore.
- An error from `Renderer::draw` is final: later calls fail at once, because the frame's fence and semaphore may be in a state that the next frame would wait on forever.
- The frames in flight share one multisampled image, so the render pass dependency needs its source access mask. Only synchronization validation reports it when it is missing.
- Debug builds enable `VK_LAYER_KHRONOS_validation` when it is installed.
- Unit tests go in a `#[cfg(test)] mod tests` at the bottom of each module.
