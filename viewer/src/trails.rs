//! Keeps the recent positions of the bodies, so that the scene can draw a fading trail behind each.

use std::collections::VecDeque;

use gravity::entity::Entity;

/// The most samples that are kept for a trail, which bounds the work per frame.
///
/// A new sample is kept only when at least `seconds / MAX_SAMPLES` has passed since the last one.
const MAX_SAMPLES: usize = 1024;

/// The positions of all bodies at one simulated time.
#[derive(Debug, Clone, PartialEq)]
struct Sample {
    /// The simulated time of the sample, in seconds since the start.
    time: f64,
    /// Each body's x and y in metres, in the same order as the bodies.
    positions: Vec<(f64, f64)>,
}

/// One kept sample, as the scene draws it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailSample<'a> {
    /// Simulated seconds before the current time.
    pub age: f64,
    /// Each body's x and y in metres.
    pub positions: &'a [(f64, f64)],
}

/// The recent positions of all bodies, for drawing trails.
///
/// Samples are kept for `seconds` of simulated time. The oldest kept sample may be older than that,
/// so that a trail spans the full length.
#[derive(Debug, Clone, PartialEq)]
pub struct Trails {
    /// The simulated seconds that a trail spans.
    seconds: f64,
    /// The current simulated time, in seconds since the start.
    now: f64,
    /// The kept samples, oldest first.
    samples: VecDeque<Sample>,
}

fn positions_of(entities: &[Entity]) -> Vec<(f64, f64)> {
    entities.iter().map(|e| (e.x, e.y)).collect()
}

impl Trails {
    /// Empty trails that span `seconds` of simulated time. Zero records nothing.
    pub fn new(seconds: f64) -> Self {
        Self {
            seconds,
            now: 0.0,
            samples: VecDeque::new(),
        }
    }

    /// Clears the trails and records the bodies' positions at time zero.
    pub fn start(&mut self, entities: &[Entity]) {
        self.samples.clear();
        self.now = 0.0;
        if self.seconds > 0.0 {
            self.samples.push_back(Sample {
                time: 0.0,
                positions: positions_of(entities),
            });
        }
    }

    /// Advances the time by `dt` seconds, after a simulation step, and records the bodies'
    /// positions unless the last kept sample is too recent. Samples that the trail no longer
    /// needs are dropped.
    pub fn advance(&mut self, dt: f64, entities: &[Entity]) {
        if self.seconds <= 0.0 {
            return;
        }
        self.now += dt;

        let min_gap = self.seconds / MAX_SAMPLES as f64;
        let due = self
            .samples
            .back()
            .is_none_or(|last| self.now - last.time >= min_gap);
        if due {
            self.samples.push_back(Sample {
                time: self.now,
                positions: positions_of(entities),
            });
        }

        // Keep the oldest sample once it is past the limit, so that the trail reaches the full
        // length: drop the front only while the second-oldest is already at the limit.
        while self.samples.len() >= 2 && self.now - self.samples[1].time >= self.seconds {
            self.samples.pop_front();
        }
    }

    /// The kept samples, oldest first, each with its age in simulated seconds. The iterator runs
    /// from either end, so the caller can take the newest first with `rev`.
    pub fn samples(&self) -> impl DoubleEndedIterator<Item = TrailSample<'_>> + ExactSizeIterator {
        self.samples.iter().map(|sample| TrailSample {
            age: self.now - sample.time,
            positions: &sample.positions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bodies(x: f64) -> Vec<Entity> {
        vec![Entity::new(1.0, x, 0.0), Entity::new(1.0, -x, 1.0)]
    }

    /// The number of kept samples.
    fn count(trails: &Trails) -> usize {
        trails.samples().count()
    }

    #[test]
    fn zero_seconds_records_nothing() {
        let mut trails = Trails::new(0.0);
        trails.start(&bodies(1.0));
        for _ in 0..10 {
            trails.advance(1.0, &bodies(2.0));
        }
        assert_eq!(count(&trails), 0);
    }

    #[test]
    fn start_records_the_initial_positions_at_age_zero() {
        let mut trails = Trails::new(10.0);
        trails.start(&bodies(1.0));

        let samples: Vec<_> = trails.samples().collect();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].age, 0.0);
        assert_eq!(samples[0].positions, [(1.0, 0.0), (-1.0, 1.0)]);
    }

    #[test]
    fn advance_records_positions_with_their_ages() {
        let mut trails = Trails::new(10.0);
        trails.start(&bodies(1.0));
        trails.advance(1.0, &bodies(2.0));
        trails.advance(1.0, &bodies(3.0));

        let ages: Vec<f64> = trails.samples().map(|s| s.age).collect();
        assert_eq!(ages, [2.0, 1.0, 0.0]);
    }

    #[test]
    fn old_samples_are_dropped_but_the_oldest_kept_reaches_the_limit() {
        let mut trails = Trails::new(3.0);
        trails.start(&bodies(0.0));
        for step in 1..=10 {
            trails.advance(1.0, &bodies(f64::from(step)));
        }

        let ages: Vec<f64> = trails.samples().map(|s| s.age).collect();
        // The second-oldest is always inside the limit, and the oldest is at or beyond it.
        assert_eq!(ages, [3.0, 2.0, 1.0, 0.0]);
        assert!(trails.samples().nth(1).is_some_and(|s| s.age < 3.0));
    }

    #[test]
    fn thinning_bounds_the_sample_count_for_tiny_steps() {
        let mut trails = Trails::new(100.0);
        trails.start(&bodies(0.0));
        for _ in 0..200_000 {
            trails.advance(1e-3, &bodies(0.0));
        }

        assert!(count(&trails) <= MAX_SAMPLES + 2, "{}", count(&trails));
        assert!(count(&trails) > MAX_SAMPLES / 2, "{}", count(&trails));
    }

    #[test]
    fn start_clears_the_samples_and_the_clock() {
        let mut trails = Trails::new(10.0);
        trails.start(&bodies(0.0));
        trails.advance(1.0, &bodies(1.0));
        trails.advance(1.0, &bodies(2.0));

        trails.start(&bodies(5.0));

        let samples: Vec<_> = trails.samples().collect();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].age, 0.0);
        assert_eq!(samples[0].positions, [(5.0, 0.0), (-5.0, 1.0)]);
    }
}
