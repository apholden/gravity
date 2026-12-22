# src

Dependency direction: `entity` <- `physics` <- `simulation`; `format` depends on `entity`.

- `entity.rs`: `Entity` (fixed mass, public position, velocity and acceleration) and `update(dt)`.
- `physics.rs`: `G`, `attraction` (a non-negative magnitude) and `add_force` (applies the force as accelerations, F/m, to both bodies).
- `simulation.rs`: `Simulation::step`, which applies all pairwise forces, then updates every body.
- `format.rs`: `format_real`, and `Display` for `Entity` and `EntityList`.
- `main.rs` is thin: it holds the constants and uses the `gravity` library crate.
- `entity.rs` rustdoc links to `physics::add_force`. That is a doc link only, not a code dependency.

Invariants:

- Floating-point operation order determines the golden output. Do not use `mul_add`, `hypot` or `powi`, and do not reorder arithmetic.
- `Entity::update` updates velocity before position (semi-implicit Euler).
- `add_force` adds to accelerations. `Entity::update` resets them to zero.
- `Simulation::step` visits each pair once, with `outer` from 0 up and `inner` over the entities before it. The order is part of the output.
- `format_real` mimics C++ `ostream` default `%g` with six significant digits.
- In rustdoc, link the module as [`mod@format`], because `format` is also a macro.
- Unit tests go in a `#[cfg(test)] mod tests` at the bottom of each module.
