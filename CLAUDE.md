# gravity

Simulates the bodies in a TOML scene file (three by default) under mutual Newtonian gravity in 2D. It prints their state every 1,000 of 100,000 steps of 0.1 s, integrated with 4th-order Runge-Kutta.

## Commands

- `cargo run --release`: run the simulation of `scene.toml` and print to stdout. Add `-- <file>` for another scene.
- `cargo run -p gravity-viewer --release`: run the Vulkan viewer in a window. See `viewer/CLAUDE.md`.
- `cargo test`: unit tests of the `gravity` package. `cargo test --workspace` runs every package.
- One test: `cargo test <name>`, a substring filter, e.g. `cargo test lone_body_stays_at_rest`.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all --check`

## Layout

- `src/`: library modules and the thin binary. See `src/CLAUDE.md`.
- `scene.toml`: the default scene, which both binaries read from the working directory at run time.
- `viewer/`: the `gravity-viewer` workspace member, a window that draws the bodies with Vulkan. See `viewer/CLAUDE.md`.
- `.github/workflows/ci.yml`: runs the formatting check, clippy and the unit tests on every pull request.
- `.vscode/`: build, test and debug configuration. See `.vscode/CLAUDE.md`.

## Key facts

- No dependencies in the `gravity` package: its `[dependencies]` is empty. Use `f64` and `std` only.
- The `gravity-viewer` package in `viewer/` may use crates. The root `Cargo.toml` is the workspace, and the root package stays the default member.
