//! Simulates three bodies under mutual gravity and prints their state as the simulation runs.

use std::io::{self, Write};

use gravity::format::EntityList;
use gravity::simulation::{three_bodies, Simulation};

const TOTAL_STEPS: usize = 100_000;
const STEPS_PER_PRINT: usize = TOTAL_STEPS / 100;
const TIME_STEP: f64 = 0.1;

fn main() -> io::Result<()> {
    let mut simulation = Simulation::new(three_bodies(), TIME_STEP);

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
