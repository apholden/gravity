# src

Dependency direction: `entity` <- `physics` <- `integrator` <- `simulation`; `format` and `scene_file` depend on `entity`, and `scene_file` on `physics` for `Gravity`.

- `entity.rs`: `Entity` (fixed mass, public position and velocity).
- `physics.rs`: `G`, `C` and `Gravity`, the law that the scene file selects. `Gravity::accelerations` calls one of two functions. `relativistic_accelerations` adds the first post-Newtonian (Einstein-Infeld-Hoffmann) correction, which also depends on the velocities. `accelerations` returns the Newtonian acceleration of each body from the masses, the given positions and the softening length. It computes four bodies per SIMD vector with `wide`, and from `PARALLEL_MIN_BODIES` bodies up it runs the groups on `rayon`; both laws share this pattern.
- `integrator.rs`: `rk4_step`, which advances all entities by one 4th-order Runge-Kutta step using `Gravity::accelerations` at each stage's positions and velocities.
- `simulation.rs`: `Simulation::step`, which calls `rk4_step`, and `Simulation::is_finite`, which `main.rs` checks after each step so that it stops with an error rather than print NaN.
- `scene_file.rs`: `load` and `parse`, which read a TOML scene file into a `Scene` with `physics` (the `[physics]` settings, which both programs use), `cli` (the `[cli]` settings), `viewer` (the `[viewer]` settings) and `bodies` (each body's mass, position, velocity and colour). `main.rs` and the viewer both use it.
- `message.rs`: `report`, which both programs use to print errors. It escapes control characters, because messages quote text from scene files, and never panics. Do not print errors with `eprintln!`.
- `format.rs`: `format_real`, and `Display` for `Entity` and `EntityList`.
- `main.rs` is thin: it reads the `[cli]` settings and the bodies from the scene file, and uses the `gravity` library crate. It holds no settings.

Invariants:

- The order and values of the bodies in the root `scene.toml` are part of the printed output, so change them only with the output. The values in its `[physics]` and `[cli]` sections are part of the printed output too, so change them only with the output.
- `scene_file` parses with the `toml` and `serde` crates. Every section and key is required except a body's `velocity` and the `[viewer]` key `viewport`, and unknown keys are errors.
- The settings live only in the scene file. The code has no defaults for them.
- `scene_file` rejects masses that are not finite and above zero and bodies that share a position, because `accelerations` would divide by zero.
- `scene_file` rejects files over 64 MiB, a `window_size` side outside 1 to 16384, and positions and viewport corners beyond `f32::MAX`, which the viewer could not send to the GPU.
- The package forbids `unsafe` code, in the root `Cargo.toml`.
- A `softening_length` of zero must give bit-for-bit the unsoftened result, so that the default output does not change.

- Floating-point operation order affects the printed output, and no test checks the full output. Do not use `mul_add`, `hypot` or `powi`, or reorder arithmetic, unless a change in output is intended.
- `rk4_step` evaluates four stages in order (k1 at the current state, then k2 and k3 at the midpoints, then k4 at the endpoint). The final combination is `y0 + dt * SIXTH * (k1 + 2*k2 + 2*k3 + k4)`, summed left to right.
- `accelerations` and `relativistic_accelerations` give each body its own sum over all the other bodies, with `j` from 0 up, skipping `j == i`. Each body's sum depends only on its own inputs, so the result does not depend on the thread count. The order is part of the output. Do not pair the bodies up again, or sum in another order, unless a change in output is intended.
- The SIMD code computes the Newtonian term as `(G * m_j / s) * (dx / sqrt(s))` where `s = dx^2 + dy^2 + softening^2`, rather than `atan2` and `cos`/`sin`. Its output can differ from the scalar form in the last digits.
- `PARALLEL_MIN_BODIES` in `physics.rs` sets when rayon is used. It was measured with serial and parallel timings (see its doc comment); change it only with new measurements.
- `.cargo/config.toml` sets `target-cpu=x86-64-v3` for x86_64, so the binaries need AVX2 and FMA. The README states this requirement; keep them in step.
- `format_real` renders six significant digits, without trailing zeros, in scientific notation when the exponent is below -4 or at least 6.
- In rustdoc, link the module as [`mod@format`], because `format` is also a macro.
- Unit tests go in a `#[cfg(test)] mod tests` at the bottom of each module.
