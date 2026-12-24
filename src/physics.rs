//! The gravitational acceleration between bodies.

use rayon::prelude::*;
use serde::Deserialize;
use wide::f64x4;

use crate::entity::Entity;

/// The gravitational constant, in m^3 kg^-1 s^-2.
pub const G: f64 = 6.67430e-11;

/// The speed of light in a vacuum, in m s^-1.
pub const C: f64 = 299_792_458.0;

/// The number of bodies in a SIMD vector. Each lane computes the acceleration of one body.
const LANES: usize = 4;

/// The number of bodies from which the groups of `LANES` bodies run on rayon's thread pool. Below
/// it they run on the calling thread, which is faster for a few bodies.
///
/// Measured on a 22-thread machine, release build, `accelerations` (serial, then parallel, in
/// microseconds): 96 bodies 18 and 29, 128 bodies 32 and 32, 256 bodies 128 and 69, 512 bodies 506
/// and 170. `relativistic_accelerations`: 128 bodies 83 and 94, 256 bodies 334 and 153. The two
/// cross between 128 and 256 bodies; 192 is between them and was not timed itself.
const PARALLEL_MIN_BODIES: usize = 192;

/// The law of gravity that the bodies follow.
///
/// A scene file names it in kebab case: `"newtonian"` or `"general-relativity"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Gravity {
    /// Newton's law of universal gravitation: see [`accelerations`].
    Newtonian,
    /// General relativity to first post-Newtonian order: see [`relativistic_accelerations`].
    GeneralRelativity,
}

impl Gravity {
    /// Computes the acceleration of every entity under this law, at the given positions and
    /// velocities.
    ///
    /// Newtonian gravity ignores the velocities.
    ///
    /// # Panics
    ///
    /// Panics if `entities`, `positions` and, for general relativity, `velocities` have different
    /// lengths.
    pub fn accelerations(
        self,
        entities: &[Entity],
        positions: &[(f64, f64)],
        velocities: &[(f64, f64)],
        softening_length: f64,
    ) -> Vec<(f64, f64)> {
        match self {
            Self::Newtonian => accelerations(entities, positions, softening_length),
            Self::GeneralRelativity => {
                relativistic_accelerations(entities, positions, velocities, softening_length)
            }
        }
    }
}

/// Computes the Newtonian gravitational acceleration of every entity at the given positions.
///
/// The entities supply only their masses. Their own positions are ignored, so the caller can
/// evaluate the accelerations at trial positions, as the Runge-Kutta integrator does.
///
/// Each pair of entities attracts with Newton's law of universal gravitation,
///
/// ```text
/// F = G * m_i * m_j / r^2
/// ```
///
/// softened at short range as described below, which is split into components along the line
/// joining the pair. Each body's acceleration is its component divided by its own mass (Newton's
/// second law), so the two accelerations of a pair are equal and opposite in momentum:
/// `m_i * a_i + m_j * a_j = 0`. Each body sums the pulls of all the others, in index order.
///
/// `softening_length` is the Plummer softening length `s`, in metres. It replaces `1 / r^2` with
/// `r / (r^2 + s^2)^(3/2)`, so the pull of a pair stays finite and falls to zero as the bodies meet,
/// and is almost unchanged when `r` is much longer than `s`. Zero gives exactly Newton's law.
///
/// Returns one `(a_x, a_y)` pair per entity, in the same order as `entities`.
///
/// # Panics
///
/// Panics if `entities` and `positions` have different lengths.
pub fn accelerations(
    entities: &[Entity],
    positions: &[(f64, f64)],
    softening_length: f64,
) -> Vec<(f64, f64)> {
    assert_eq!(
        entities.len(),
        positions.len(),
        "one position is needed per entity"
    );

    newtonian_accelerations(
        &Bodies::new(entities, positions),
        softening_length * softening_length,
    )
}

/// Computes the acceleration of every entity under general relativity, to first post-Newtonian
/// order, at the given positions and velocities.
///
/// General relativity has no exact solution for several bodies. This adds its leading correction,
/// of order `1 / c^2`, to the Newtonian [`accelerations`], with the Einstein-Infeld-Hoffmann
/// equations for point masses in harmonic coordinates. For body `i`, with `x = x_i - x_j`,
/// `r = |x|`, `a_j` the Newtonian acceleration of body `j`, and `U_i` the sum of `G * m_k / r_ik`
/// over the bodies `k` other than `i`, the correction is `1 / c^2` times the sum over `j` of
///
/// ```text
/// G * m_j / r^3 * ( (x . (4 v_i - 3 v_j)) * (v_i - v_j) - x * B ) + 7/2 * G * m_j / r * a_j
///
/// B = v_i^2 + 2 v_j^2 - 4 v_i . v_j - 3/2 (x . v_j)^2 / r^2 - 4 U_i - U_j - 1/2 x . a_j
/// ```
///
/// It holds while speeds are far below [`C`] and distances are far above `G * m / c^2`. It gives
/// effects such as the precession of orbits, but not black holes or the energy lost to
/// gravitational waves, which is of order `1 / c^5`.
///
/// Softening replaces every `r` above with `sqrt(r^2 + s^2)`, which matches the Newtonian
/// softening and keeps the total momentum conserved to first post-Newtonian order.
///
/// # Panics
///
/// Panics if `entities`, `positions` and `velocities` have different lengths.
pub fn relativistic_accelerations(
    entities: &[Entity],
    positions: &[(f64, f64)],
    velocities: &[(f64, f64)],
    softening_length: f64,
) -> Vec<(f64, f64)> {
    assert_eq!(
        entities.len(),
        velocities.len(),
        "one velocity is needed per entity"
    );

    let newtonian = accelerations(entities, positions, softening_length);
    let bodies = Bodies::new(entities, positions);
    let velocity = Components::new(velocities);
    let newtonian_components = Components::new(&newtonian);
    let softening_squared = softening_length * softening_length;

    let mut potentials = vec![0.0; entities.len()];
    for_each_chunk(&mut potentials, |start, out| {
        potential_lanes(start, &bodies, softening_squared, out);
    });

    let mut acc = vec![(0.0, 0.0); entities.len()];
    for_each_chunk(&mut acc, |start, out| {
        relativistic_lanes(
            start,
            &bodies,
            &velocity,
            &newtonian_components,
            &potentials,
            softening_squared,
            out,
        );
    });
    acc
}

/// The masses and positions of the bodies. Each SIMD lane loads its values from the separate
/// arrays of [`Components`], so they are contiguous in memory.
struct Bodies {
    position: Components,
    mass: Vec<f64>,
}

impl Bodies {
    fn new(entities: &[Entity], positions: &[(f64, f64)]) -> Self {
        Self {
            position: Components::new(positions),
            mass: entities.iter().map(Entity::mass).collect(),
        }
    }
}

/// Two-dimensional vectors, one array per component.
struct Components {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Components {
    fn new(vectors: &[(f64, f64)]) -> Self {
        Self {
            x: vectors.iter().map(|v| v.0).collect(),
            y: vectors.iter().map(|v| v.1).collect(),
        }
    }
}

/// The Newtonian accelerations of the bodies, with the softening length squared.
fn newtonian_accelerations(bodies: &Bodies, softening_squared: f64) -> Vec<(f64, f64)> {
    let mut acc = vec![(0.0, 0.0); bodies.mass.len()];
    for_each_chunk(&mut acc, |start, out| {
        newtonian_lanes(start, bodies, softening_squared, out);
    });
    acc
}

/// Runs `chunk_fn` on each group of `LANES` consecutive values of `out`, with the index of the
/// group's first body. From `PARALLEL_MIN_BODIES` bodies up, the groups run on rayon's thread
/// pool. Each group reads only the bodies, so the results do not depend on the thread count.
fn for_each_chunk<T: Send>(out: &mut [T], chunk_fn: impl Fn(usize, &mut [T]) + Sync) {
    if out.len() >= PARALLEL_MIN_BODIES {
        out.par_chunks_mut(LANES)
            .enumerate()
            .for_each(|(group, chunk)| chunk_fn(group * LANES, chunk));
    } else {
        out.chunks_mut(LANES)
            .enumerate()
            .for_each(|(group, chunk)| chunk_fn(group * LANES, chunk));
    }
}

/// The values of `values` for the lanes `start..start + LANES`. Lanes past the end hold zero.
fn load(values: &[f64], start: usize) -> f64x4 {
    f64x4::from_array(std::array::from_fn(|lane| {
        values.get(start + lane).copied().unwrap_or(0.0)
    }))
}

/// The index of each lane's body, as a float, to compare with the index of another body.
fn lane_indices(start: usize) -> f64x4 {
    f64x4::from_array(std::array::from_fn(|lane| (start + lane) as f64))
}

/// Writes the Newtonian accelerations of the bodies `start..` to `out`, which holds up to `LANES`
/// of them. Each body sums over all the others in index order.
fn newtonian_lanes(start: usize, bodies: &Bodies, softening_squared: f64, out: &mut [(f64, f64)]) {
    let zero = f64x4::splat(0.0);
    let softening_squared = f64x4::splat(softening_squared);
    let index = lane_indices(start);
    let x_i = load(&bodies.position.x, start);
    let y_i = load(&bodies.position.y, start);
    let (mut a_x, mut a_y) = (zero, zero);

    for j in 0..bodies.mass.len() {
        let dx = x_i - f64x4::splat(bodies.position.x[j]);
        let dy = y_i - f64x4::splat(bodies.position.y[j]);
        let softened = dx * dx + dy * dy + softening_squared;
        let root = softened.sqrt();
        let pull = f64x4::splat(G * bodies.mass[j]) / softened;
        // A body does not pull on itself, so its own lane keeps zero.
        let itself = index.simd_eq(f64x4::splat(j as f64));
        a_x -= itself.select(zero, pull * (dx / root));
        a_y -= itself.select(zero, pull * (dy / root));
    }

    let (a_x, a_y) = (a_x.to_array(), a_y.to_array());
    for (lane, acc) in out.iter_mut().enumerate() {
        *acc = (a_x[lane], a_y[lane]);
    }
}

/// Writes `U_i`, the sum of `G * m_k / r_ik` over the bodies `k` other than body `i`, for the
/// bodies `start..` to `out`, which holds up to `LANES` of them. The distances are softened as in
/// [`relativistic_accelerations`].
fn potential_lanes(start: usize, bodies: &Bodies, softening_squared: f64, out: &mut [f64]) {
    let zero = f64x4::splat(0.0);
    let softening_squared = f64x4::splat(softening_squared);
    let index = lane_indices(start);
    let x_i = load(&bodies.position.x, start);
    let y_i = load(&bodies.position.y, start);
    let mut sum = zero;

    for j in 0..bodies.mass.len() {
        let dx = x_i - f64x4::splat(bodies.position.x[j]);
        let dy = y_i - f64x4::splat(bodies.position.y[j]);
        let r_squared = dx * dx + dy * dy + softening_squared;
        let potential = f64x4::splat(G * bodies.mass[j]) / r_squared.sqrt();
        let itself = index.simd_eq(f64x4::splat(j as f64));
        sum += itself.select(zero, potential);
    }

    let sum = sum.to_array();
    for (lane, potential) in out.iter_mut().enumerate() {
        *potential = sum[lane];
    }
}

/// Writes the relativistic accelerations of the bodies `start..` to `out`, which holds up to
/// `LANES` of them: the Newtonian `newtonian` plus the correction of [`relativistic_accelerations`].
/// `potentials` holds `U_i` for every body.
fn relativistic_lanes(
    start: usize,
    bodies: &Bodies,
    velocity: &Components,
    newtonian: &Components,
    potentials: &[f64],
    softening_squared: f64,
    out: &mut [(f64, f64)],
) {
    let zero = f64x4::splat(0.0);
    let softening_squared = f64x4::splat(softening_squared);
    let index = lane_indices(start);
    let x_i = load(&bodies.position.x, start);
    let y_i = load(&bodies.position.y, start);
    let v_i_x = load(&velocity.x, start);
    let v_i_y = load(&velocity.y, start);
    let potential_i = load(potentials, start);
    let v_i_squared = v_i_x * v_i_x + v_i_y * v_i_y;
    let (mut c_x, mut c_y) = (zero, zero);

    for (j, &potential_j) in potentials.iter().enumerate() {
        let dx = x_i - f64x4::splat(bodies.position.x[j]);
        let dy = y_i - f64x4::splat(bodies.position.y[j]);
        let v_j_x = f64x4::splat(velocity.x[j]);
        let v_j_y = f64x4::splat(velocity.y[j]);
        let a_j_x = f64x4::splat(newtonian.x[j]);
        let a_j_y = f64x4::splat(newtonian.y[j]);

        let x_dot_v_j = dx * v_j_x + dy * v_j_y;
        let r_squared = dx * dx + dy * dy + softening_squared;
        let potential = f64x4::splat(G * bodies.mass[j]) / r_squared.sqrt();
        let pull = potential / r_squared;

        let v_j_squared = v_j_x * v_j_x + v_j_y * v_j_y;
        let v_i_dot_v_j = v_i_x * v_j_x + v_i_y * v_j_y;
        let bracket = v_i_squared + f64x4::splat(2.0) * v_j_squared
            - f64x4::splat(4.0) * v_i_dot_v_j
            - f64x4::splat(1.5) * x_dot_v_j * x_dot_v_j / r_squared
            - f64x4::splat(4.0) * potential_i
            - f64x4::splat(potential_j)
            - f64x4::splat(0.5) * (dx * a_j_x + dy * a_j_y);
        let along_velocity =
            f64x4::splat(4.0) * (dx * v_i_x + dy * v_i_y) - f64x4::splat(3.0) * x_dot_v_j;

        let term_x = pull * (along_velocity * (v_i_x - v_j_x) - dx * bracket)
            + f64x4::splat(3.5) * potential * a_j_x;
        let term_y = pull * (along_velocity * (v_i_y - v_j_y) - dy * bracket)
            + f64x4::splat(3.5) * potential * a_j_y;
        // A body does not act on itself, so its own lane keeps zero.
        let itself = index.simd_eq(f64x4::splat(j as f64));
        c_x += itself.select(zero, term_x);
        c_y += itself.select(zero, term_y);
    }

    let light_speed_squared = f64x4::splat(C * C);
    let a_x = load(&newtonian.x, start) + c_x / light_speed_squared;
    let a_y = load(&newtonian.y, start) + c_y / light_speed_squared;
    let (a_x, a_y) = (a_x.to_array(), a_y.to_array());
    for (lane, acc) in out.iter_mut().enumerate() {
        *acc = (a_x[lane], a_y[lane]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts that `actual` is within a relative tolerance of `expected`.
    fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
        let error = ((actual - expected) / expected).abs();
        assert!(
            error <= tolerance,
            "expected {expected}, got {actual} (relative error {error})"
        );
    }

    /// Asserts that `actual` is within an absolute tolerance of `expected`.
    fn assert_near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    /// Accelerations of two unit-mass entities at `p1` and `p2`, with the entities placed at the
    /// same positions as the arguments.
    fn pull_unit(p1: (f64, f64), p2: (f64, f64)) -> [(f64, f64); 2] {
        let entities = [Entity::new(1.0, p1.0, p1.1), Entity::new(1.0, p2.0, p2.1)];
        let positions = [p1, p2];
        let acc = accelerations(&entities, &positions, 0.0);
        [acc[0], acc[1]]
    }

    #[test]
    fn known_value() {
        // Masses 1 and 2 at distance 5 (a 3-4-5 triangle). Body 0 is pulled toward body 1 by
        // G * 2 / 25 = 5.33944e-12, along (3, 4) / 5. Body 1 is pulled toward body 0 by
        // G * 1 / 25 = 2.66972e-12, along (-3, -4) / 5.
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(2.0, 3.0, 4.0)];
        let positions = [(0.0, 0.0), (3.0, 4.0)];
        let acc = accelerations(&entities, &positions, 0.0);

        assert_relative(acc[0].0, 5.33944e-12 * 0.6, 1e-12);
        assert_relative(acc[0].1, 5.33944e-12 * 0.8, 1e-12);
        assert_relative(acc[1].0, -2.66972e-12 * 0.6, 1e-12);
        assert_relative(acc[1].1, -2.66972e-12 * 0.8, 1e-12);
    }

    #[test]
    fn magnitude_is_inverse_square() {
        // A body at distance d from a mass 1 is accelerated by G / d^2.
        let mass = Entity::new(1.0, 0.0, 0.0);
        let magnitude = |d: f64| {
            let entities = [Entity::new(1.0, 0.0, 0.0), mass.clone()];
            let positions = [(0.0, 0.0), (d, 0.0)];
            let acc = accelerations(&entities, &positions, 0.0);
            acc[1].0.hypot(acc[1].1)
        };

        let near = magnitude(1.0);
        // Doubling the distance quarters the acceleration.
        assert_relative(magnitude(2.0), near / 4.0, 1e-12);
        // Tripling the distance divides the acceleration by nine.
        assert_relative(magnitude(3.0), near / 9.0, 1e-12);
        assert_relative(near, G, 1e-12);
    }

    #[test]
    fn pulls_along_positive_x() {
        // Body 0 sits to the right of body 1, so body 0 is pulled in -x and body 1 in +x.
        let [a0, a1] = pull_unit((1.0, 0.0), (0.0, 0.0));

        assert_near(a0.0, -G, 1e-20);
        assert_near(a0.1, 0.0, 1e-20);
        assert_near(a1.0, G, 1e-20);
        assert_near(a1.1, 0.0, 1e-20);
    }

    #[test]
    fn pulls_along_negative_x() {
        let [a0, a1] = pull_unit((-1.0, 0.0), (0.0, 0.0));

        assert_near(a0.0, G, 1e-20);
        assert_near(a0.1, 0.0, 1e-20);
        assert_near(a1.0, -G, 1e-20);
        assert_near(a1.1, 0.0, 1e-20);
    }

    #[test]
    fn pulls_along_positive_y() {
        let [a0, a1] = pull_unit((0.0, 1.0), (0.0, 0.0));

        assert_near(a0.0, 0.0, 1e-20);
        assert_near(a0.1, -G, 1e-20);
        assert_near(a1.0, 0.0, 1e-20);
        assert_near(a1.1, G, 1e-20);
    }

    #[test]
    fn pulls_along_negative_y() {
        let [a0, a1] = pull_unit((0.0, -1.0), (0.0, 0.0));

        assert_near(a0.0, 0.0, 1e-20);
        assert_near(a0.1, G, 1e-20);
        assert_near(a1.0, 0.0, 1e-20);
        assert_near(a1.1, -G, 1e-20);
    }

    #[test]
    fn pulls_along_diagonal() {
        // Body 0 at (1, 1) relative to body 1 at the origin. Each component of the
        // acceleration is G / 2 / sqrt(2) = G * FRAC_1_SQRT_2 / 2, directed toward the origin.
        let [a0, a1] = pull_unit((1.0, 1.0), (0.0, 0.0));
        let component = G / 2.0 * std::f64::consts::FRAC_1_SQRT_2;

        assert_relative(a0.0, -component, 1e-12);
        assert_relative(a0.1, -component, 1e-12);
        assert_relative(a1.0, component, 1e-12);
        assert_relative(a1.1, component, 1e-12);
    }

    #[test]
    fn acceleration_is_inversely_proportional_to_mass() {
        // Equal and opposite forces, so |a_1| * m_1 = |a_2| * m_2. With masses 1 and 4 the
        // lighter body accelerates four times as hard.
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(4.0, 1.0, 0.0)];
        let positions = [(0.0, 0.0), (1.0, 0.0)];
        let acc = accelerations(&entities, &positions, 0.0);

        // Body 0 (mass 1) is pulled by body 1 (mass 4): G * 4 / 1 = 4G.
        assert_relative(acc[0].0, 4.0 * G, 1e-12);
        // Body 1 (mass 4) is pulled by body 0 (mass 1): G * 1 / 1 = G.
        assert_relative(acc[1].0, -G, 1e-12);
        // Momentum of the pair is equal and opposite.
        assert_relative(
            acc[0].0 * entities[0].mass(),
            -(acc[1].0 * entities[1].mass()),
            1e-12,
        );
    }

    #[test]
    fn momentum_is_conserved() {
        // The sum of m * a over all bodies is zero for any configuration.
        let entities = [
            Entity::new(2.0, 1.5, -0.5),
            Entity::new(5.0, -2.0, 3.0),
            Entity::new(0.7, 0.3, 0.9),
        ];
        let positions = [(1.5, -0.5), (-2.0, 3.0), (0.3, 0.9)];
        let acc = accelerations(&entities, &positions, 0.0);

        let p_x: f64 = entities.iter().zip(&acc).map(|(e, a)| e.mass() * a.0).sum();
        let p_y: f64 = entities.iter().zip(&acc).map(|(e, a)| e.mass() * a.1).sum();
        let scale: f64 = entities
            .iter()
            .zip(&acc)
            .map(|(e, a)| e.mass() * (a.0.abs() + a.1.abs()))
            .sum();
        assert!(scale > 0.0);
        assert_near(p_x, 0.0, 1e-12 * scale);
        assert_near(p_y, 0.0, 1e-12 * scale);
    }

    #[test]
    fn superposition_over_three_bodies() {
        // The acceleration of each body from three bodies is the sum of its accelerations from
        // each of the other two bodies taken alone.
        let entities = [
            Entity::new(1.0, 0.0, 0.0),
            Entity::new(2.0, 1.0, 0.0),
            Entity::new(3.0, 0.0, 1.5),
        ];
        let positions = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.5)];
        let all = accelerations(&entities, &positions, 0.0);

        let pair = |i: usize, j: usize| {
            let es = [entities[i].clone(), entities[j].clone()];
            let ps = [positions[i], positions[j]];
            accelerations(&es, &ps, 0.0)
        };
        let from_01 = pair(0, 1);
        let from_02 = pair(0, 2);
        let from_12 = pair(1, 2);

        // Body 0 gets its contributions from pairs (0, 1) and (0, 2).
        assert_relative(all[0].0, from_01[0].0 + from_02[0].0, 1e-12);
        assert_relative(all[0].1, from_01[0].1 + from_02[0].1, 1e-12);
        // Body 1 from pairs (0, 1) and (1, 2).
        assert_near(all[1].0, from_01[1].0 + from_12[0].0, 1e-12 * G);
        assert_near(all[1].1, from_01[1].1 + from_12[0].1, 1e-12 * G);
        // Body 2 from pairs (0, 2) and (1, 2).
        assert_near(all[2].0, from_02[1].0 + from_12[1].0, 1e-12 * G);
        assert_near(all[2].1, from_02[1].1 + from_12[1].1, 1e-12 * G);
    }

    #[test]
    fn uses_supplied_positions_not_entity_positions() {
        // The entities sit far away, but the supplied positions put the bodies one unit apart.
        let entities = [Entity::new(1.0, 100.0, 100.0), Entity::new(1.0, -50.0, 7.0)];
        let positions = [(1.0, 0.0), (0.0, 0.0)];
        let acc = accelerations(&entities, &positions, 0.0);

        assert_near(acc[0].0, -G, 1e-20);
        assert_near(acc[0].1, 0.0, 1e-20);
        assert_near(acc[1].0, G, 1e-20);
        assert_near(acc[1].1, 0.0, 1e-20);
    }

    /// The pull on a unit mass at distance `r` from another, with softening length `s`.
    fn softened_pull(r: f64, s: f64) -> f64 {
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(1.0, r, 0.0)];
        accelerations(&entities, &[(0.0, 0.0), (r, 0.0)], s)[0].0
    }

    #[test]
    fn softening_follows_the_plummer_law() {
        // r = 3 and s = 4 give r^2 + s^2 = 25, so the pull is G * 3 / 125.
        assert_relative(softened_pull(3.0, 4.0), G * 3.0 / 125.0, 1e-12);
    }

    #[test]
    fn softening_limits_the_pull_only_at_short_range() {
        // Far away, the pull is Newton's. Close in, it falls towards zero instead of growing.
        assert_relative(softened_pull(1_000.0, 0.1), G / 1e6, 1e-7);
        assert_relative(softened_pull(1e-6, 0.1), G * 1e-6 / 1e-3, 1e-7);
    }

    #[test]
    fn softened_bodies_at_one_point_do_not_pull() {
        assert_eq!(softened_pull(0.0, 0.1), 0.0);
    }

    #[test]
    fn lone_body_has_no_acceleration() {
        let entities = [Entity::new(3.0, 1.0, 2.0)];
        let acc = accelerations(&entities, &[(1.0, 2.0)], 0.0);

        assert_eq!(acc, vec![(0.0, 0.0)]);
    }

    #[test]
    fn empty_system_has_no_accelerations() {
        assert!(accelerations(&[], &[], 0.0).is_empty());
    }

    #[test]
    fn relativity_matches_the_two_body_equation_at_rest() {
        // At rest, the relative acceleration of two bodies of total mass M and symmetric mass
        // ratio nu is -G M / r^2 * (1 - (4 + 2 nu) G M / (c^2 r)). Here G M / c^2 = 0.004 and
        // nu = 3/16.
        let mass = |length: f64| length * C * C / G;
        let entities = [
            Entity::new(mass(0.001), 0.0, 0.0),
            Entity::new(mass(0.003), 2.0, 0.0),
        ];
        let acc = relativistic_accelerations(
            &entities,
            &[(0.0, 0.0), (2.0, 0.0)],
            &[(0.0, 0.0), (0.0, 0.0)],
            0.0,
        );

        let newton = 0.004 * C * C / 4.0;
        let factor = 1.0 - (4.0 + 2.0 * 3.0 / 16.0) * 0.004 / 2.0;
        assert_relative(acc[0].0 - acc[1].0, newton * factor, 1e-12);
    }

    #[test]
    fn relativity_is_newtonian_for_light_slow_bodies() {
        // G m / (c^2 r) is about 1e-27 here, far below the precision of an f64.
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(2.0, 3.0, 4.0)];
        let positions = [(0.0, 0.0), (3.0, 4.0)];
        let velocities = [(1e-5, 0.0), (0.0, -1e-5)];

        assert_eq!(
            relativistic_accelerations(&entities, &positions, &velocities, 0.0),
            accelerations(&entities, &positions, 0.0)
        );
    }

    #[test]
    fn relativity_leaves_a_lone_body_and_an_empty_system_unaccelerated() {
        let entities = [Entity::new(3.0, 1.0, 2.0)];
        let acc = relativistic_accelerations(&entities, &[(1.0, 2.0)], &[(5.0, 6.0)], 0.0);

        assert_eq!(acc, vec![(0.0, 0.0)]);
        assert!(relativistic_accelerations(&[], &[], &[], 0.0).is_empty());
    }

    #[test]
    #[should_panic(expected = "one velocity is needed per entity")]
    fn relativity_needs_a_velocity_per_entity() {
        let entities = [Entity::new(1.0, 0.0, 0.0)];
        relativistic_accelerations(&entities, &[(0.0, 0.0)], &[], 0.0);
    }

    #[test]
    #[should_panic(expected = "one position is needed per entity")]
    fn mismatched_lengths_panic() {
        let entities = [Entity::new(1.0, 0.0, 0.0), Entity::new(1.0, 1.0, 0.0)];
        accelerations(&entities, &[(0.0, 0.0)], 0.0);
    }

    /// The dot product of two vectors.
    fn dot(a: (f64, f64), b: (f64, f64)) -> f64 {
        a.0 * b.0 + a.1 * b.1
    }

    /// The Newtonian accelerations, computed body by body in a plain loop: the reference for the
    /// SIMD code.
    fn reference_newtonian(
        entities: &[Entity],
        positions: &[(f64, f64)],
        softening_length: f64,
    ) -> Vec<(f64, f64)> {
        let softening_squared = softening_length * softening_length;
        (0..entities.len())
            .map(|i| {
                let mut acc = (0.0, 0.0);
                for j in (0..entities.len()).filter(|&j| j != i) {
                    let dx = positions[i].0 - positions[j].0;
                    let dy = positions[i].1 - positions[j].1;
                    let softened = dx * dx + dy * dy + softening_squared;
                    let pull = G * entities[j].mass() / softened;
                    acc.0 -= pull * (dx / softened.sqrt());
                    acc.1 -= pull * (dy / softened.sqrt());
                }
                acc
            })
            .collect()
    }

    /// The relativistic accelerations, computed body by body in a plain loop, from the formula
    /// in [`relativistic_accelerations`]: the reference for the SIMD code.
    fn reference_relativistic(
        entities: &[Entity],
        positions: &[(f64, f64)],
        velocities: &[(f64, f64)],
        softening_length: f64,
    ) -> Vec<(f64, f64)> {
        let newtonian = reference_newtonian(entities, positions, softening_length);
        let softening_squared = softening_length * softening_length;
        let n = entities.len();
        let separation = |i: usize, j: usize| {
            let x = (
                positions[i].0 - positions[j].0,
                positions[i].1 - positions[j].1,
            );
            (x, dot(x, x) + softening_squared)
        };

        let potentials: Vec<f64> = (0..n)
            .map(|i| {
                (0..n)
                    .filter(|&j| j != i)
                    .map(|j| G * entities[j].mass() / separation(i, j).1.sqrt())
                    .sum()
            })
            .collect();

        (0..n)
            .map(|i| {
                let v_i = velocities[i];
                let mut correction = (0.0, 0.0);
                for j in (0..n).filter(|&j| j != i) {
                    let (x, r_squared) = separation(i, j);
                    let v_j = velocities[j];
                    let a_j = newtonian[j];
                    let x_dot_v_j = dot(x, v_j);

                    let potential = G * entities[j].mass() / r_squared.sqrt();
                    let pull = potential / r_squared;
                    let bracket = dot(v_i, v_i) + 2.0 * dot(v_j, v_j)
                        - 4.0 * dot(v_i, v_j)
                        - 1.5 * x_dot_v_j * x_dot_v_j / r_squared
                        - 4.0 * potentials[i]
                        - potentials[j]
                        - 0.5 * dot(x, a_j);
                    let along_velocity = 4.0 * dot(x, v_i) - 3.0 * x_dot_v_j;

                    correction.0 += pull * (along_velocity * (v_i.0 - v_j.0) - x.0 * bracket)
                        + 3.5 * potential * a_j.0;
                    correction.1 += pull * (along_velocity * (v_i.1 - v_j.1) - x.1 * bracket)
                        + 3.5 * potential * a_j.1;
                }
                (
                    newtonian[i].0 + correction.0 / (C * C),
                    newtonian[i].1 + correction.1 / (C * C),
                )
            })
            .collect()
    }

    /// Pseudo-random numbers in `[0, 1)`, from a fixed linear congruential generator.
    struct Lcg(u64);

    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The entities, positions and velocities of a system.
    type System = (Vec<Entity>, Vec<(f64, f64)>, Vec<(f64, f64)>);

    /// A system of `n` bodies with masses of about `mass_scale`, positions in the square of side
    /// 2 around the origin, and velocities of up to `speed_scale` in each component.
    fn random_system(n: usize, mass_scale: f64, speed_scale: f64) -> System {
        let mut rng = Lcg(n as u64 + 1);
        let entities = (0..n)
            .map(|_| Entity::new(mass_scale * (0.5 + 1.5 * rng.unit()), 0.0, 0.0))
            .collect();
        let positions = (0..n)
            .map(|_| (2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0))
            .collect();
        let velocities = (0..n)
            .map(|_| {
                (
                    speed_scale * (2.0 * rng.unit() - 1.0),
                    speed_scale * (2.0 * rng.unit() - 1.0),
                )
            })
            .collect();
        (entities, positions, velocities)
    }

    /// Asserts that every component of `actual` is within `1e-9` of the largest component of
    /// `expected`, which allows for the different order of the floating-point operations.
    fn assert_matches(actual: &[(f64, f64)], expected: &[(f64, f64)]) {
        assert_eq!(actual.len(), expected.len());
        let scale = expected
            .iter()
            .flat_map(|a| [a.0.abs(), a.1.abs()])
            .fold(0.0, f64::max);
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a.0 - e.0).abs() <= 1e-9 * scale && (a.1 - e.1).abs() <= 1e-9 * scale,
                "expected {e:?}, got {a:?} (scale {scale})"
            );
        }
    }

    /// Body counts around the SIMD group size and the threshold for threads.
    fn sizes_around_chunks_and_threshold() -> Vec<usize> {
        let t = PARALLEL_MIN_BODIES;
        vec![
            0,
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            13,
            t.saturating_sub(1),
            t,
            t + 1,
            2 * t + 3,
        ]
    }

    #[test]
    fn newtonian_agrees_with_scalar_reference() {
        for n in sizes_around_chunks_and_threshold() {
            let (entities, positions, _) = random_system(n, 1.0, 0.0);
            for softening in [0.0, 0.05] {
                assert_matches(
                    &accelerations(&entities, &positions, softening),
                    &reference_newtonian(&entities, &positions, softening),
                );
            }
        }
    }

    #[test]
    fn relativity_agrees_with_scalar_reference() {
        // Masses of 0.01 * c^2 / G times a length of about 1, so that the correction matters, and
        // speeds up to about 0.05 c.
        for n in sizes_around_chunks_and_threshold() {
            let (entities, positions, velocities) = random_system(n, 0.01 * C * C / G, 0.05 * C);
            for softening in [0.0, 0.05] {
                assert_matches(
                    &relativistic_accelerations(&entities, &positions, &velocities, softening),
                    &reference_relativistic(&entities, &positions, &velocities, softening),
                );
            }
        }
    }

    #[test]
    fn thread_count_does_not_change_results() {
        // Enough bodies for the threaded path, which must not depend on the number of threads.
        let n = PARALLEL_MIN_BODIES + 3;
        let (entities, positions, velocities) = random_system(n, 0.01 * C * C / G, 0.05 * C);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    (
                        accelerations(&entities, &positions, 0.05),
                        relativistic_accelerations(&entities, &positions, &velocities, 0.05),
                    )
                })
        };

        assert_eq!(run(1), run(4));
    }
}
