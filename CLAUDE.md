# gravity

Simulates the bodies in a TOML scene file (three by default) under mutual gravity in 2D, Newtonian or (to first post-Newtonian order) general relativity, integrated with 4th-order Runge-Kutta. The default scene prints their state every 1,000 of 100,000 steps of 0.1 s; these values are settings in its `[cli]` section, as the viewer's are in `[viewer]`.

## Commands

- `cargo run --release`: run the simulation of `scene.toml` and print to stdout. Add `-- <file>` for another scene.
- `cargo run -p gravity-viewer --release`: run the Vulkan viewer in a window. See `viewer/CLAUDE.md`.
- `cargo test`: unit tests of the `gravity` package. `cargo test --workspace` runs every package.
- One test: `cargo test <name>`, a substring filter, e.g. `cargo test lone_body_stays_at_rest`.
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all --check`

## Layout

- `src/`: library modules and the thin binary. See `src/CLAUDE.md`.
- `scene.toml`: the default scene and its settings, which both binaries read from the working directory at run time.
- `grid.toml`: another scene, an 11x11 grid of 121 bodies with random masses and offsets.
- `relativity-grid.toml`: another scene, a 51x51 grid of 2,601 bodies collapsing under general relativity.
- `precession.toml`: another scene, two bodies on orbits under general relativity, which shows the precession of the orbit's long axis. View it in the viewer.
- `viewer/`: the `gravity-viewer` workspace member, a window that draws the bodies with Vulkan. See `viewer/CLAUDE.md`.
- `.github/workflows/ci.yml`: runs the formatting check, clippy, the unit tests and `cargo audit` on every pull request, and rebuilds the shader to check that `viewer/src/shader.spv` matches its source. The audit also runs weekly.
- `.github/dependabot.yml`: monthly pull requests that update the crates and the pinned actions.
- `.vscode/`: build, test and debug configuration. See `.vscode/CLAUDE.md`.

## Key facts

- Any package may use crates. Prefer an established library over rewriting what it does.
- The settings live only in the scene file: `[physics]` for both programs, `[cli]` for `gravity` and `[viewer]` for `gravity-viewer`. The code has no defaults for them, and both programs require every key except the optional `[viewer]` `viewport`. Change `scene.toml`, not the code.
- The root `Cargo.toml` is the workspace, and the root package stays the default member.

## Subagents

- Use Haiku subagents to do the work by default: pass `model: "haiku"` when starting an agent.
