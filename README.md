# gravity
A simple physics simulation to observe the effect of Newtonian gravity on a multi-body simulation

By default, it places 3 stationary masses in a 1 x 1 meter space and
simulates Newtonian gravity to accelerate them toward each other.  The simulation
takes 100-millisecond steps, integrated with the 4th-order Runge-Kutta method, and
runs for 100,000 steps.  It prints the position and velocity of the objects every
1,000 steps.

Using this, I was able to observe the velocities change direction over time,
implying that 3 bodies, placed in an asymetric pattern, is enough to introduce
angular momentum.

## Build and run

With Nix, run `nix-shell` first to get `cargo`, `rustc`, `clippy` and `rustfmt`.

```sh
cargo run --release
```

This reads `scene.toml` in the working directory. To simulate another scene, pass its path:

```sh
cargo run --release -- path/to/scene.toml
```

## Scene files

A scene is a TOML file with one `[[body]]` table per body. `scene.toml` is the default scene.

```toml
[[body]]
mass = 1.0
position = [-0.5, 0.0]
color = "#E69F00"
```

- `mass`: kilograms, above zero.
- `position`: `[x, y]` in metres. No two bodies may share a position.
- `color`: `"#RRGGBB"` in sRGB. Only the viewer uses it.

Every key is required, and bodies start at rest. The reader is built in and supports only the TOML
that a scene needs: comments, `[[body]]` tables, decimal numbers, strings without escapes, and
arrays on one line. It reports anything else as an error with its line number.

## Viewer

`gravity-viewer` shows the same scene in a window, drawn with Vulkan.

```sh
cargo run -p gravity-viewer --release
```

It also reads `scene.toml` by default. Add `-- path/to/scene.toml` to show another scene.

It needs a Vulkan 1.2 driver with the Vulkan memory model, installed on the machine. The Vulkan
loader is opened at run time, so building needs no Vulkan SDK. On Linux, `nix-shell` puts the
loader and the Wayland and X11 libraries on `LD_LIBRARY_PATH`.

Options:

- `--dpi <number>`: the display's physical pixels per inch. Without it, the viewer assumes
  96 dpi times the window's scale factor, because winit cannot report the true density, so the
  dots may not be exactly 4 mm. Pass the panel's true density to make them exact. The value must
  be finite and greater than zero.
- `--help`: print the options.

What it shows:

- Each body is a dot 4 mm across, in its colour from the scene file.
- Each body has a fine arrow for its velocity. The arrow starts at the dot's rim and points in
  the direction of travel.
- The simulation advances at 1,500 simulated seconds per real second. In the default scene, two of the
  bodies pass close to each other at about 77,000 simulated seconds, 51 real seconds in, and
  the first body leaves the fixed view after about 83 real seconds.
- An arrow's tip is where the body would be after 20,000 simulated seconds at its present
  velocity, which is about 13 real seconds at this rate.
- A gap of more than one real second between frames, such as a hidden window, is a pause: the
  simulation does not advance across it.
- The view is fitted to the bodies' starting positions, so the positions fill 90% of the window
  along the tighter axis. The view does not follow the bodies as they move.

Close the window or press Escape to exit.

## Test

```sh
cargo test
```

To test the whole workspace, including the viewer:

```sh
cargo test --workspace
```

## Modules

The `gravity` library and binary:

- `entity`: the `Entity` body (mass, position, velocity).
- `physics`: the gravitational constant and the pairwise accelerations.
- `integrator`: the 4th-order Runge-Kutta step that advances all entities.
- `simulation`: the `Simulation` that steps all entities through the integrator.
- `scene_file`: the reader for TOML scene files.
- `format`: number and entity formatting, six significant digits.
- `main.rs`: the binary, which prints the state of a scene's bodies.

The `gravity-viewer` package in `viewer/`:

- `main.rs`: the window and event loop, the time scale and the command-line options.
- `renderer.rs`: the Vulkan renderer, which draws a vertex list each frame.
- `scene.rs`: the triangles for the dots and velocity arrows.
- `viewport.rs`: the mapping from metres to pixels and to Vulkan coordinates.
- `shader/`: the shader crate, written with rust-gpu. Its compiled output is `src/shader.spv`,
  which is committed so that a normal build needs only stable Rust. After any shader change,
  regenerate it and commit `src/shader.spv`:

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
