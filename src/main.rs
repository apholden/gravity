//! Simulates the bodies in a scene file under mutual gravity and prints their state as the
//! simulation runs.

use std::io::{self, Write};
use std::process::ExitCode;

use gravity::format::EntityList;
use gravity::scene_file::{self, CliSettings};
use gravity::simulation::Simulation;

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

    let scene = match scene_file::load(path) {
        Ok(scene) => scene,
        Err(message) => {
            eprintln!("gravity: {message}");
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let cli = scene.cli;
    let entities = scene.bodies.into_iter().map(|body| body.entity).collect();
    match run(
        Simulation::new(
            entities,
            cli.time_step,
            scene.physics.gravity,
            scene.physics.softening_length,
        ),
        &cli,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("gravity: could not write the output: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Runs `simulation` for `settings.total_steps`, printing its state as it goes.
fn run(mut simulation: Simulation, settings: &CliSettings) -> io::Result<()> {
    let stdout = io::stdout();
    let mut out = stdout.lock();

    writeln!(out, "{}", EntityList(simulation.entities()))?;

    for step in 0..settings.total_steps {
        simulation.step();
        if step % settings.steps_per_print == 0 {
            writeln!(out, "{}", EntityList(simulation.entities()))?;
        }
    }

    writeln!(out, "{}", EntityList(simulation.entities()))?;
    out.flush()
}
