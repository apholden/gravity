# tests/fixtures

- `expected_output.txt` is 102 lines captured from the original C++ program, which used Boost `cpp_dec_float_50` arithmetic.
- Do not hand-edit it.
- Regenerate only for an intentional behaviour change: `cargo run --release > tests/fixtures/expected_output.txt`.
- After regenerating, the file is no longer a C++ capture. Say so in the commit message.
