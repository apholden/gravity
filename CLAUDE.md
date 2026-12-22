# gravity

Simulates three bodies under mutual Newtonian gravity in 2D. It prints their state every 1,000 of 100,000 steps of 0.1 s, integrated with 4th-order Runge-Kutta.

## Commands

- `cargo run --release`: run the simulation and print to stdout.
- `cargo test`: unit tests plus the golden test.
- One test: `cargo test <name>`, a substring filter, e.g. `cargo test lone_body_stays_at_rest`.
- `cargo clippy --all-targets -- -D warnings`
- `cargo fmt --check`

## Layout

- `src/`: library modules and the thin binary. See `src/CLAUDE.md`.
- `tests/`: the golden integration test. See `tests/CLAUDE.md`.
- `tests/fixtures/`: the reference output. See `tests/fixtures/CLAUDE.md`.
- `.vscode/`: build, test and debug configuration. See `.vscode/CLAUDE.md`.

## Key facts

- No dependencies: `[dependencies]` is empty. Use `f64` and `std` only.
- Printed output must stay byte-identical to `tests/fixtures/expected_output.txt`, unless a behaviour change is intended.
