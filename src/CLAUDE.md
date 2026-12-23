# src

Dependency direction: `entity` <- `physics` <- `integrator` <- `simulation`; `format` depends on `entity`.

- `entity.rs`: `Entity` (fixed mass, public position and velocity).
- `physics.rs`: `G` and `accelerations`, which returns the pairwise gravitational acceleration of each body from the masses and the given positions.
- `integrator.rs`: `rk4_step`, which advances all entities by one 4th-order Runge-Kutta step using `physics::accelerations`.
- `simulation.rs`: `Simulation::step`, which calls `rk4_step`, and `three_bodies`, the initial state that `main.rs` and the viewer both use.
- `format.rs`: `format_real`, and `Display` for `Entity` and `EntityList`.
- `main.rs` is thin: it holds the constants and uses the `gravity` library crate.

Invariants:

- `three_bodies` returns the initial bodies. Its order and values are part of the printed output, so change them only with the output.

- Floating-point operation order affects the printed output, and no test checks the full output. Do not use `mul_add`, `hypot` or `powi`, or reorder arithmetic, unless a change in output is intended.
- `rk4_step` evaluates four stages in order (k1 at the current state, then k2 and k3 at the midpoints, then k4 at the endpoint). The final combination is `y0 + dt * SIXTH * (k1 + 2*k2 + 2*k3 + k4)`, summed left to right.
- `accelerations` visits each pair once, with the outer index `i` from 0 up and the inner `j` over the entities before it. The order is part of the output.
- `format_real` renders six significant digits, without trailing zeros, in scientific notation when the exponent is below -4 or at least 6.
- In rustdoc, link the module as [`mod@format`], because `format` is also a macro.
- Unit tests go in a `#[cfg(test)] mod tests` at the bottom of each module.
