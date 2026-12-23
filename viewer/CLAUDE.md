# viewer

`gravity-viewer` is a workspace member that shows the `gravity` bodies in a window, drawn with Vulkan.

## Commands

- `cargo run -p gravity-viewer --release`: open the window with `scene.toml`. Add `-- <file>` for another scene.
- `cargo test -p gravity-viewer`: unit tests for this crate.
- Regenerate the shader after any change to `shader/`, then commit `src/shader.spv`:

```sh
# Once: install the shader compiler. It pins its own nightly Rust toolchain.
cargo install cargo-gpu --version 0.11.0 --locked

# From the repository root: rebuild the shader and copy it into the crate.
cargo gpu build \
  --shader-crate viewer/shader \
  --target spirv-unknown-vulkan1.2 \
  --output-dir target/shader
cp target/shader/gravity_viewer_shader.spv viewer/src/shader.spv
```

## Layout

- `src/main.rs`: the winit 0.30 event loop, the `--dpi` option and the scene file argument. The time scale and the window and drawing settings come from the `[viewer]` section of the scene file, and the law of gravity and the softening length from `[physics]`.
- `src/renderer.rs`: the raw `ash` renderer. It is the only module that uses `unsafe`.
- `src/scene.rs`: `build`, which turns the bodies and their trails into a triangle list of trails, dots and arrows, in the scene file's colours.
- `src/trails.rs`: `Trails`, the recent positions of all bodies in metres, which `scene::build` draws as fading trails.
- `src/viewport.rs`: `Viewport`, the mapping from metres to pixels and to Vulkan normalised device coordinates.
- `src/shader.spv`: the compiled shader, committed to the repository.
- `shader/`: the `gravity-viewer-shader` crate, written in rust-gpu with `spirv-std`.

## Invariants

- The shader is written in rust-gpu. `src/shader.spv` is what the build uses, so a normal build needs only stable Rust. Regenerate and commit `src/shader.spv` with every shader change.
- The shader is compiled for `spirv-unknown-vulkan1.2`, which uses the Vulkan memory model. The renderer requests Vulkan 1.2, requires `vulkanMemoryModel` on the device and enables it. Do not lower the API version without changing the shader target.
- Vertices are already in Vulkan NDC: (-1, -1) is the top left and y points down. The shader does no coordinate conversion.
- Without a `viewport` setting, `Viewport::fit` uses only the initial bodies and the window size. With one, `Viewport::show` uses only that region and the window size. Neither follows the moving bodies, and the viewport is refitted only on resize.
- `scene::build` draws in pixels and converts to NDC through `Viewport::to_ndc`. The order is trails, then dots, then arrows, so the dots and arrows cover the trails and no dot hides an arrow.
- The renderer has no blending, so a trail fades by its colour, not by transparency: each end of a trail segment is blended in linear RGB from the body's colour at age zero towards `background` at `trail_seconds` and older. Trail segments are drawn oldest first, and within a time, body by body, so that newer, brighter segments cover older, fainter ones.
- `Trails` keeps at most about `MAX_SAMPLES` (1024) samples, thinned so that a new sample is kept only after `trail_seconds / MAX_SAMPLES` of simulated time. It records nothing when `trail_seconds` is zero. `App` calls `Trails::start` on `resumed` and `Trails::advance` after each `rk4_step`, so a pause adds no samples.
- Dots are `dot_diameter_mm` across (4 mm in the default scene): the physical pixels per millimetre come from `--dpi`, or from 96 dpi times the scale factor by default.
- The simulation advances at `time_scale` (1,500 simulated seconds per real second in the default scene), so all the bodies of the default scene stay in the fixed view for about 83 real seconds. A real gap between frames longer than `max_frame_seconds` (1 s in the default scene) is a pause: no step is taken and the clock restarts. Hidden windows also restart the clock.
- `arrow_seconds` sets arrow length: speed times `arrow_seconds` times the viewport scale, so the tip is where the body would be after 20,000 simulated seconds in the default scene. Arrows are drawn in the body's colour.
- The `[viewer]` settings live only in the scene file, with no defaults in the code. Both programs require every key except the optional `viewport`, so `scene.toml` must give all the required ones.
- `ash` uses its default `loaded` feature, so `libvulkan` is opened at run time and the build needs no Vulkan SDK.
- Every `unsafe` block has a `// SAFETY:` comment. The renderer waits for device idle before destroying anything, and it destroys the surface before the window.
- Debug builds enable `VK_LAYER_KHRONOS_validation` when it is installed.
- Unit tests go in a `#[cfg(test)] mod tests` at the bottom of each module.
