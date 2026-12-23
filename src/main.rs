//! Simulates the bodies in a scene file under mutual gravity and prints their state as the
//! simulation runs.

use std::io::{self, Write};
use std::process::ExitCode;

use gravity::format::EntityList;
use gravity::scene_file;
use gravity::simulation::Simulation;

const TOTAL_STEPS: usize = 100_000;
const STEPS_PER_PRINT: usize = TOTAL_STEPS / 100;
const TIME_STEP: f64 = 0.1;

const USAGE: &str = "Usage: gravity [scene.toml]";

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .unwrap_or_else(|| scene_file::DEFAULT_PATH.into());
    if args.next().is_some() || path.to_string_lossy().starts_with('-') {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }

    let entities = match scene_file::load(path) {
        Ok(bodies) => bodies.into_iter().map(|body| body.entity).collect(),
        Err(message) => {
            eprintln!("gravity: {message}");
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match run(Simulation::new(entities, TIME_STEP)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("gravity: could not write the output: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Runs `simulation` for [`TOTAL_STEPS`], printing its state as it goes.
fn run(mut simulation: Simulation) -> io::Result<()> {
    let stdout = io::stdout();
    let mut out = stdout.lock();

    writeln!(out, "{}", EntityList(simulation.entities()))?;

    for step in 0..TOTAL_STEPS {
        simulation.step();
        if step % STEPS_PER_PRINT == 0 {
            writeln!(out, "{}", EntityList(simulation.entities()))?;
        }
    }

    writeln!(out, "{}", EntityList(simulation.entities()))?;
    out.flush()
}
