//! Simulates the bodies in a scene file under mutual gravity and prints their state as the
//! simulation runs.

use std::fmt::{self, Display};
use std::io::{self, Write};
use std::process::ExitCode;

use gravity::format::EntityList;
use gravity::message::report;
use gravity::scene_file::{self, CliSettings};
use gravity::simulation::Simulation;

const USAGE: &str = "Usage: gravity [scene.toml]";

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .unwrap_or_else(|| scene_file::DEFAULT_PATH.into());
    if args.next().is_some() || path.to_string_lossy().starts_with('-') {
        let _ = writeln!(io::stderr(), "{USAGE}");
        return ExitCode::from(2);
    }

    let scene = match scene_file::load(path) {
        Ok(scene) => scene,
        Err(message) => {
            report("gravity", message);
            let _ = writeln!(io::stderr(), "{USAGE}");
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
            report("gravity", error);
            ExitCode::FAILURE
        }
    }
}

/// Why [`run`] stopped before the end of the simulation.
#[derive(Debug)]
enum RunError {
    /// The output could not be written.
    Io(io::Error),
    /// A position or velocity became infinite or NaN during the 1-based step `step`.
    Broke { step: usize },
}

impl Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunError::Io(error) => write!(f, "could not write the output: {error}"),
            RunError::Broke { step } => write!(
                f,
                "the simulation broke down at step {step}: a position or velocity is no longer \
                 finite. Try a smaller time_step or a larger softening_length"
            ),
        }
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RunError::Io(error) => Some(error),
            RunError::Broke { .. } => None,
        }
    }
}

impl From<io::Error> for RunError {
    fn from(error: io::Error) -> Self {
        RunError::Io(error)
    }
}

/// Runs `simulation` for `settings.total_steps`, printing its state as it goes.
///
/// The state is checked after each step, and the run stops with [`RunError::Broke`] before the
/// bad state is printed. The output printed so far is flushed first.
fn run(mut simulation: Simulation, settings: &CliSettings) -> Result<(), RunError> {
    let stdout = io::stdout();
    let mut out = stdout.lock();

    writeln!(out, "{}", EntityList(simulation.entities()))?;

    for step in 0..settings.total_steps {
        simulation.step();
        if !simulation.is_finite() {
            out.flush()?;
            return Err(RunError::Broke { step: step + 1 });
        }
        if step % settings.steps_per_print == 0 {
            writeln!(out, "{}", EntityList(simulation.entities()))?;
        }
    }

    writeln!(out, "{}", EntityList(simulation.entities()))?;
    out.flush()?;
    Ok(())
}
