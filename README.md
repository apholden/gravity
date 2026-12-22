# gravity
A simple physics simulation to observe the effect of Newtonian gravity on a multi-body simulation

In its current form, it places 3 stationary masses in a 2 x 1 meter space and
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

## Test

```sh
cargo test
```

## Modules

- `entity`: the `Entity` body (mass, position, velocity).
- `physics`: the gravitational constant and the pairwise accelerations.
- `integrator`: the 4th-order Runge-Kutta step that advances all entities.
- `simulation`: the `Simulation` that steps all entities through the integrator.
- `format`: output formatting matching C++ default stream output (`%g`).
- `main.rs`: the binary, which sets up the three bodies and prints their state.

The simulation uses `f64`, and its printed output matches the original 50-digit C++ version.
