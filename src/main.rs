//! Simulates three bodies under mutual gravity and prints their state as the simulation runs.

use std::io::{self, Write};

use gravity::entity::Entity;
use gravity::format::EntityList;
use gravity::simulation::Simulation;

const TOTAL_STEPS: usize = 1_000_000;
const STEPS_PER_PRINT: usize = TOTAL_STEPS / 100;
const TIME_STEP: f64 = 0.01;

fn main() -> io::Result<()> {
    let entities = vec![
        Entity::new(1.0, -1.0, 0.0),
        Entity::new(1.0, 1.0, 0.0),
        Entity::new(2.0, 1.0, 1.0),
    ];
    let mut simulation = Simulation::new(entities, TIME_STEP);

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
