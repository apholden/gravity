# tests/fixtures

- `expected_output.txt` is 102 lines captured from the C++ RK4 program (branch `claude/runge-kutta-integration-fd5IU`, commit `f8f3c4c`), which used Boost `cpp_dec_float_50` arithmetic with 50-digit decimals.
- Do not hand-edit it.
- Regenerate only for an intentional behaviour change: `cargo run --release > tests/fixtures/expected_output.txt`.
- After regenerating, the file is no longer a C++ capture. Say so in the commit message.
