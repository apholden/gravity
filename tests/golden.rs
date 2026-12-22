//! Checks the program's output against output captured from the original C++ program.

use std::process::Command;

#[test]
fn output_matches_reference_output() {
    let output = Command::new(env!("CARGO_BIN_EXE_gravity"))
        .output()
        .expect("failed to run the gravity binary");

    assert!(
        output.status.success(),
        "gravity exited with {}",
        output.status
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout is not valid UTF-8");
    assert_eq!(stdout, include_str!("fixtures/expected_output.txt"));
}
