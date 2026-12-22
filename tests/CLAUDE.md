# tests

- `golden.rs` runs the real `gravity` binary (via `CARGO_BIN_EXE_gravity`) for all 1,000,000 steps. It takes under a second and compares stdout exactly with `fixtures/expected_output.txt`.
- Unit tests belong in `src/`, not here.
- If the golden test fails unexpectedly, fix the code, not the fixture.
