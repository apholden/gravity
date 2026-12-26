# gravity

A simulation of bodies under mutual gravity in 2D. The bodies come from a TOML scene file, and
their gravity is either Newtonian or, to first post-Newtonian order, general relativity. The
motion is integrated with the 4th-order Runge-Kutta method. The `gravity` command prints the
positions and velocities of the bodies, and `gravity-viewer` draws them in a window, with Vulkan.

The scenes are described in [Scenes](#scenes), and the file format in [Scene files](#scene-files).
A scene can use [General relativity](#general-relativity) instead of Newtonian gravity, and the
[Viewer](#viewer) section describes the window.

## Build and run

With Nix, run `nix-shell` first to get `cargo`, `rustc`, `clippy` and `rustfmt`.

```sh
cargo run --release
```

This reads `scene.toml` in the working directory. To simulate another scene, pass its path:

```sh
cargo run --release -- path/to/scene.toml
```

The build targets the `x86-64-v3` CPU level (`.cargo/config.toml`), which enables AVX2 and FMA for
the SIMD code. The binaries need a CPU with those, roughly Intel Haswell (2013) or AMD Excavator
(2015) and later, and crash with an illegal instruction on older ones. A `RUSTFLAGS` environment
variable overrides this setting.

## Scenes

To simulate a scene with `gravity`, or show it in the viewer, pass its path:

```sh
cargo run --release -- path/to/scene.toml
cargo run -p gravity-viewer --release -- path/to/scene.toml
```

The settings in a scene file are described in [Scene files](#scene-files). The scenes that come
with the program are described below.

### Three bodies: `scene.toml`

The default scene, for both programs. It has three stationary masses, of 1, 1 and 2 kg, in a
1 x 1 metre space, which accelerate toward each other under Newtonian gravity.

`gravity` takes 100,000 steps of 100 ms, which is 10,000 simulated seconds, and prints the state
every 1,000 steps. In that time the bodies move only a few millimetres, so use the viewer to see
the later motion. At the scene's time scale of 1,500 simulated seconds per real second, two of the
bodies pass close to each other at about 77,000 simulated seconds, 51 real seconds in, and the
first body leaves the fixed view after about 83 real seconds.

Using this, I was able to observe the velocities change direction over time, implying that three
bodies, placed in an asymmetric pattern, are enough to produce rotation, even from rest. The bodies
turn about one another, while the total angular momentum of the system stays zero.

### Random grid: `grid.toml`

An 11x11 grid of 121 bodies, with one for each integer point from (-5, -5) to (5, 5). Each body's
x and y are offset from its point by a random amount from -0.5 to 0.5, and its mass is random from
0.5 to 5 kg. The offsets and masses were drawn once and are fixed in the file. The bodies start at
rest. The scene uses Newtonian gravity with a softening length of 0.1 m.

`gravity` runs 10,000 steps of 10 s, which is 100,000 simulated seconds, and prints every 100
steps. At 1,500 simulated seconds per real second, that takes about 67 real seconds in the viewer.
The trails span 5,000 simulated seconds, about 3.3 real seconds of path.

### Relativistic grid: `relativity-grid.toml`

A 51x51 grid of 2,601 bodies, with one for each integer point from (-25, -25) to (25, 25), spaced
1,000,000 m apart and centred on the origin. Each x and y is offset from its grid point by up to
0.3 of the spacing, and each mass is random and uniform from 5e28 to 5e29 kg. The offsets and
masses were drawn once, from a fixed seed, and are fixed in the file. The bodies start at rest and
collapse under their mutual gravity, with the first post-Newtonian correction from
[General relativity](#general-relativity).

The grid is about 5e7 m across. The softening length is 1e6 m, and the time step is 1 ms. The
`gravity` run is 500 steps, or 0.5 s of simulated time, which is the first part of the collapse,
and it prints every 250 steps. The peak speed reaches about 0.3 c at about 0.5 s, and the run stops
there. At such speeds the first-order correction is only an approximation. In the viewer, the
scene takes one step per frame at a time scale of 0.022, so the run takes about 22 real seconds.

### Orbit precession: `precession.toml`

Two equal bodies of about 1.4 solar masses, like neutron stars, are on elongated orbits about their
centre of mass. They start 1,100 km apart at their farthest points. Under general relativity, the
long axis of the orbits turns about 10.5 degrees per orbit, counterclockwise, the direction the
bodies travel. An orbit takes about 0.188 simulated seconds, which is about 4.7 real seconds in the
viewer, so a quarter turn takes about 40 real seconds. The program does not print the angle, so view
the scene to see it:

```sh
cargo run -p gravity-viewer --release -- precession.toml
```

The trails show the turning. Each trail spans four orbits, so the four loops that it draws are
offset from one another by the turn of the long axis.

Set `gravity` to `"newtonian"` in that file and the axis stays still, so the turning comes from the
correction alone. The bodies reach about 8% of the speed of light at closest approach, so this
first-order correction is an approximation there; higher orders, which are left out, would change
the angle somewhat.

## Scene files

A scene is a TOML file. It has a `[physics]` table for both programs, a `[cli]` table for the
`gravity` binary, a `[viewer]` table for `gravity-viewer`, and one `[[body]]` table per body. The
scenes that come with the program are described in [Scenes](#scenes).

```toml
[[body]]
mass = 1.0
position = [-0.5, 0.0]
color = "#E69F00"
```

- `mass`: kilograms, above zero.
- `position`: `[x, y]` in metres. No two bodies may share a position, and each number
  must fit in a 32-bit float (about 3.4e38).
- `velocity`: optional, `[v_x, v_y]` in metres per second. Zero when omitted.
- `color`: `"#RRGGBB"` in sRGB. Only the viewer uses it.

A body with no `velocity` starts at rest. The settings are below. The "Default scene" column gives
the values in `scene.toml`, which you can change.

`[physics]`, read by both programs:

| Key                | Meaning                                                                | Default scene |
| ------------------ | ---------------------------------------------------------------------- | ------------- |
| `gravity`          | The law of gravity: `"newtonian"` or `"general-relativity"`.           | `"newtonian"` |
| `softening_length` | Distance near or below which gravity is softened, in metres. Zero, for no softening, or above. | `0.001` |

Softening stops bodies that nearly collide from being flung away at false speeds, which happens
when the pull grows too fast for the time step to follow.

### General relativity

General relativity has no exact solution for several bodies, so `gravity = "general-relativity"`
adds its leading correction, the first post-Newtonian order, to the Newtonian pull. It uses the
Einstein-Infeld-Hoffmann equations, which are also used for the orbits of the planets. They give
effects such as the precession of orbits. They do not give black holes or gravitational waves, and
they hold only while speeds are far below the speed of light `c` and distances are far above
`G * m / c^2` (about 1.5 km for the Sun).

The correction is about `G * m / (c^2 * r)` of the pull, or `v^2 / c^2` if that is larger. For the
kilogram masses in `scene.toml` and `grid.toml` that is about 1e-27 to 1e-24, too small to change
the output. It shows in scenes with masses like those of stars, such as the one in
[Orbit precession](#orbit-precession-precessiontoml). It also matters as the grid in
[Relativistic grid](#relativistic-grid-relativity-gridtoml) collapses.

### Program settings

`[cli]`, read by `gravity`:

| Key               | Meaning                                                                | Default scene |
| ----------------- | ---------------------------------------------------------------------- | ------------- |
| `total_steps`     | Steps to simulate.                                                     | `100_000`     |
| `steps_per_print` | Print once every this many steps, plus the initial and final states. Above zero. | `1_000`       |
| `time_step`       | Simulated seconds per Runge-Kutta step. Above zero.                    | `0.1`         |

`[viewer]`, read by `gravity-viewer`:

| Key                    | Meaning                                                                                  | Default scene      |
| ---------------------- | ---------------------------------------------------------------------------------------- | ------------------ |
| `time_scale`           | Simulated seconds per real second.                                                       | `1_500.0`          |
| `max_frame_seconds`    | Longest real gap between frames that is simulated, in seconds. A longer gap is a pause.  | `1.0`              |
| `window_size`          | Initial width and height, in logical pixels, each from 1 to 16384.                       | `[1280.0, 720.0]`  |
| `background`           | Colour the window is cleared to, as `"#RRGGBB"` in sRGB.                                 | `"#191921"`        |
| `dot_diameter_mm`      | Diameter of a body's dot, in millimetres.                                                | `4.0`              |
| `arrow_seconds`        | Simulated seconds that a velocity arrow spans in length.                                 | `20_000.0`         |
| `arrow_shaft_width_mm` | Width of an arrow's shaft, in millimetres.                                               | `0.3`              |
| `arrow_head_length_mm` | Length of an arrow's head, in millimetres.                                               | `1.5`              |
| `arrow_head_width_mm`  | Width of an arrow's head, in millimetres.                                                | `1.2`              |
| `trail_seconds`        | Simulated seconds that a trail spans, fading to the background. Zero for no trails.      | `30_000.0`         |
| `trail_width_mm`       | Width of a trail, in millimetres.                                                        | `0.5`              |
| `viewport`             | Optional region to show, as `{ min = [x, y], max = [x, y] }` in metres. Without it, the view is fitted to the bodies' starting positions. | none |

Both programs require every section and key except a body's `velocity` and the viewer's
`viewport`, and unknown keys are errors. The code has no defaults for these settings, so the file
must give every required key.

## Viewer

`gravity-viewer` shows the same scene in a window, drawn with Vulkan.

```sh
cargo run -p gravity-viewer --release
```

It also reads `scene.toml` by default. Add `-- path/to/scene.toml` to show another scene.

It needs a GPU and driver that meet the [GPU requirements](#gpu-requirements). The Vulkan loader is
opened at run time, so building needs no Vulkan SDK. On Linux, `nix-shell` puts the loader and the
Wayland and X11 libraries on `LD_LIBRARY_PATH`.

### GPU requirements

Only the viewer uses the GPU. The `gravity` binary, and the simulation inside the viewer, run on the
CPU.

The viewer uses a device only if it has all of these:

| Requirement                 | Why                                                                          |
| --------------------------- | ---------------------------------------------------------------------------- |
| Vulkan 1.2                  | The shaders are compiled for it.                                             |
| `vulkanMemoryModel` feature | The compiled shaders declare the Vulkan memory model. Optional in Vulkan 1.2, required in 1.3. |
| `tessellationShader` feature | The trails, dots and arrows are all built by tessellation shaders, with no fallback. Optional in every Vulkan version. |
| `VK_KHR_swapchain`, a graphics queue, and a queue that can present to the window | To draw to the window. |

So a driver for Vulkan 1.3 or later needs only `tessellationShader` checked. Desktop GPUs have
had tessellation hardware since the days of Direct3D 11, so on an old desktop GPU the driver's Vulkan
version or the memory model is more likely to be what is missing. Some mobile GPUs lack tessellation.

By their source code, these drivers meet the version and feature requirements:

| Driver                  | GPUs                                                                             |
| ----------------------- | -------------------------------------------------------------------------------- |
| Mesa RADV (Linux)       | AMD GCN (most of Radeon HD 7000) and later.                                      |
| Mesa ANV (Linux)        | Intel Skylake (6th generation Core) and later.                                   |
| Mesa NVK (Linux)        | NVIDIA Maxwell (GeForce GTX 750 and 900 series) and later. Kepler has tessellation but not the memory model. |
| MoltenVK 1.3.0 or later (macOS) | Macs that can run it. Earlier versions lack the memory model.            |

Only Mesa's software driver, llvmpipe, has been tried for this list: it runs the viewer without a
GPU. For other drivers, including the vendors' own for Windows and Linux, check with
`vulkaninfo`, from the Vulkan tools:

```sh
vulkaninfo | grep -E "apiVersion|deviceName|tessellationShader |vulkanMemoryModel "
```

`apiVersion` must be 1.2 or later and both features `true`. If no device qualifies, the viewer exits
with an error that lists what it needs. If several do, it prefers a discrete GPU, then an integrated
one.

The limits that Vulkan guarantees are enough for the shaders: tessellation levels stay below 64 and
the push constants within 128 bytes. The GPU's other limits matter only in these cases:

- **Many bodies:** each body takes up to about 16 KiB of storage buffer when its trail is full, so
  the 2,601 bodies of `relativity-grid.toml` take up to about 43 MB, in each of two buffers. The
  buffers grow in powers of two, so allow 64 MiB each. Vulkan guarantees a `maxStorageBufferRange` of
  only 128 MiB, about 8,100 bodies with full trails. Beyond the device's limit the viewer stops with
  an error.
- **Large windows:** the window must fit the device's largest image, framebuffer and viewport.
- **Antialiasing:** the viewer uses 4x multisampling, which Vulkan guarantees for ordinary colour
  formats, or the most that the device has if it lacks 4x.

### Options

- `--dpi <number>`: the display's physical pixels per inch. Without it, the viewer assumes
  96 dpi times the window's scale factor, because winit cannot report the true density, so the
  dots may not be exactly `dot_diameter_mm`. Pass the panel's true density to make them exact.
  The value must be from 1 to 100000.
- `--help`: print the options.

### What it shows

- Each body is a dot `dot_diameter_mm` across (4 mm in the default scene), in its colour from the
  scene file.
- Each body has a fine arrow for its velocity. The arrow starts at the dot's rim and points in
  the direction of travel.
- Each body has a trail behind it: its path over the last `trail_seconds` simulated seconds (30,000
  in the default scene, about 20 real seconds), `trail_width_mm` wide, fading from the body's colour
  to the background. The trails are drawn under the dots and arrows.
- The simulation advances at `time_scale` simulated seconds per real second (1,500 in the default
  scene).
- An arrow's tip is where the body would be after `arrow_seconds` simulated seconds (20,000 in the
  default scene) at its present velocity, which is about 13 real seconds at the default rate.
- A gap between frames longer than `max_frame_seconds` (one real second in the default scene),
  such as a hidden window, is a pause: the simulation does not advance across it.
- Without a `viewport` setting, the view is fitted to the bodies' starting positions, so the
  positions fill 90% of the window along the tighter axis.
- With `viewport`, the region from `min` to `max` (lower left to upper right, in metres) is centred
  and fills the window along the tighter axis, so the other axis shows more than the region. The
  scale is the same on both axes.
- Neither view follows the bodies as they move.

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
- `physics`: the physical constants and the accelerations under each law of gravity.
- `integrator`: the 4th-order Runge-Kutta step that advances all entities.
- `simulation`: the `Simulation` that steps all entities through the integrator.
- `message`: prints errors, with control characters escaped.
- `scene_file`: the reader for TOML scene files: the `[cli]` and `[viewer]` settings and the bodies.
- `format`: number and entity formatting, six significant digits.
- `main.rs`: the binary, which prints the state of a scene's bodies with the `[cli]` settings.

The `gravity-viewer` package in `viewer/`:

- `main.rs`: the window and event loop, the `[viewer]` settings and the command-line options.
- `renderer.rs`: the Vulkan renderer, which sends the bodies to the GPU and draws them each frame.
- `scene.rs`: the data that the GPU is sent each frame, in model coordinates.
- `trails.rs`: the recent positions of the bodies, which the trails are drawn from.
- `viewport.rs`: the region that the window shows, and its scale.
- `shader/`: the shader crate, written with rust-gpu. Its modules are `common`, which has the
  parameters, the fragment shader and the conversions to pixels that all shapes share; `buffer`,
  which reads the storage buffer; and `trails`, `dots` and `arrows`, one for each shape, with its
  vertex and tessellation shaders. Its compiled output is `src/shader.spv`, which is committed so
  that a normal build needs only stable Rust. After any shader change, regenerate it and commit
  `src/shader.spv`:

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
