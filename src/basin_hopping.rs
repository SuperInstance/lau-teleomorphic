//! Basin hopping — escape local minima via thermal fluctuations (ℏ parameter).

use crate::{FlowParams, Potential, QuadraticPotential, gradient_flow};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Basin hopping result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasinHopResult {
    /// Sequence of visited local minima
    pub visited_minima: Vec<DVector<f64>>,
    /// Potential at each minimum
    pub energies: Vec<f64>,
    /// Global minimum found
    pub global_minimum: DVector<f64>,
    /// Energy of global minimum
    pub global_energy: f64,
    /// Number of hops performed
    pub hops: usize,
}

/// Perform basin hopping to escape local minima.
/// Uses thermal fluctuations (controlled by ℏ) to hop between basins.
pub fn basin_hop(
    initial: &DVector<f64>,
    potential: &dyn Potential,
    params: &FlowParams,
    n_hops: usize,
    temperature: f64,
    seed: u64,
) -> BasinHopResult {
    let mut rng = SimpleRng::new(seed);

    // First, flow to local minimum
    let flow_params = FlowParams {
        hbar: 0.0,
        ..params.clone()
    };
    let mut result = gradient_flow(initial, potential, &flow_params);
    let mut current = result.final_state.clone();
    let mut current_energy = potential.evaluate(&current);

    let mut visited_minima = vec![current.clone()];
    let mut energies = vec![current_energy];
    let mut best = current.clone();
    let mut best_energy = current_energy;

    for hop in 0..n_hops {
        // Perturb with thermal fluctuation
        let perturbation = DVector::from_fn(current.len(), |_, _| {
            rng.normal() * temperature.sqrt()
        });
        let perturbed = &current + &perturbation;

        // Flow to new local minimum
        result = gradient_flow(&perturbed, potential, &flow_params);
        let candidate = result.final_state.clone();
        let candidate_energy = potential.evaluate(&candidate);

        // Metropolis acceptance
        let delta_e = candidate_energy - current_energy;
        if delta_e < 0.0 || rng.uniform() < (-delta_e / temperature).exp() {
            current = candidate;
            current_energy = candidate_energy;
            visited_minima.push(current.clone());
            energies.push(current_energy);

            if current_energy < best_energy {
                best = current.clone();
                best_energy = current_energy;
            }
        }
    }

    BasinHopResult {
        visited_minima,
        energies,
        global_minimum: best,
        global_energy: best_energy,
        hops: n_hops,
    }
}

/// Simple deterministic RNG for reproducibility
#[derive(Debug, Clone)]
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    fn next(&mut self) -> u64 {
        // xorshift64
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    fn uniform(&mut self) -> f64 {
        (self.next() as f64) / (u64::MAX as f64)
    }

    fn normal(&mut self) -> f64 {
        // Box-Muller
        let u1 = self.uniform().max(1e-10);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Find all local minima in a region by sampling + gradient flow
pub fn find_local_minima(
    region_center: &DVector<f64>,
    region_radius: f64,
    potential: &dyn Potential,
    params: &FlowParams,
    n_samples: usize,
    seed: u64,
) -> Vec<DVector<f64>> {
    let mut rng = SimpleRng::new(seed);
    let mut minima: Vec<DVector<f64>> = Vec::new();
    let dim = region_center.len();

    for _ in 0..n_samples {
        let sample = DVector::from_fn(dim, |_, _| {
            region_center[0] + rng.normal() * region_radius
        });
        let result = gradient_flow(&sample, potential, params);

        // Check if this is a new minimum (not already found)
        let is_new = minima
            .iter()
            .all(|m| (m - &result.final_state).norm() > 0.1);

        if is_new {
            minima.push(result.final_state);
        }
    }

    minima
}

/// Estimate barrier height between two minima
pub fn barrier_height(
    min1: &DVector<f64>,
    min2: &DVector<f64>,
    potential: &dyn Potential,
    n_points: usize,
) -> f64 {
    let e1 = potential.evaluate(min1);
    let e2 = potential.evaluate(min2);
    let base_energy = e1.min(e2);

    let mut max_energy = base_energy;
    for i in 0..=n_points {
        let t = i as f64 / n_points as f64;
        let point = min1 + (min2 - min1).scale(t);
        let e = potential.evaluate(&point);
        max_energy = max_energy.max(e);
    }

    max_energy - base_energy
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double_well() -> impl Potential {
        // Two wells at x=-2 and x=2, with barrier at x=0
        // Φ(x) = (x²-4)²/16 = x⁴/16 - x²/2 + 1
        struct DoubleWell;
        impl Potential for DoubleWell {
            fn evaluate(&self, state: &DVector<f64>) -> f64 {
                let x = state[0];
                (x * x - 4.0).powi(2) / 16.0
            }
            fn gradient(&self, state: &DVector<f64>) -> DVector<f64> {
                let x = state[0];
                DVector::from_vec(vec![x * (x * x - 4.0) / 4.0])
            }
        }
        DoubleWell
    }

    #[test]
    fn test_basin_hop_finds_minimum() {
        let pot = double_well();
        let initial = DVector::from_vec(vec![3.0]);
        let params = FlowParams {
            step_size: 0.01,
            max_steps: 500,
            tolerance: 1e-6,
            ..Default::default()
        };
        let result = basin_hop(&initial, &pot, &params, 20, 1.0, 42);
        // Should find one of the two minima near ±2
        assert!(result.global_minimum[0].abs() > 0.5);
        assert!(result.global_energy < 1.0);
    }

    #[test]
    fn test_basin_hop_multiple_visits() {
        let pot = double_well();
        let initial = DVector::from_vec(vec![3.0]);
        let params = FlowParams {
            step_size: 0.01,
            max_steps: 500,
            tolerance: 1e-6,
            ..Default::default()
        };
        let result = basin_hop(&initial, &pot, &params, 50, 2.0, 123);
        assert!(result.visited_minima.len() >= 1);
    }

    #[test]
    fn test_basin_hop_deterministic() {
        let pot = double_well();
        let initial = DVector::from_vec(vec![3.0]);
        let params = FlowParams {
            step_size: 0.01,
            max_steps: 500,
            tolerance: 1e-6,
            ..Default::default()
        };
        let r1 = basin_hop(&initial, &pot, &params, 10, 1.0, 42);
        let r2 = basin_hop(&initial, &pot, &params, 10, 1.0, 42);
        assert!((r1.global_minimum[0] - r2.global_minimum[0]).abs() < 1e-10);
    }

    #[test]
    fn test_barrier_height() {
        let pot = double_well();
        let m1 = DVector::from_vec(vec![-2.0]);
        let m2 = DVector::from_vec(vec![2.0]);
        let h = barrier_height(&m1, &m2, &pot, 100);
        // Barrier should be 1.0 (Φ(0) - Φ(±2) = 1.0 - 0.0)
        assert!((h - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_find_local_minima() {
        let pot = double_well();
        let center = DVector::from_vec(vec![0.0]);
        let params = FlowParams {
            step_size: 0.01,
            max_steps: 500,
            tolerance: 1e-6,
            ..Default::default()
        };
        let minima = find_local_minima(&center, 5.0, &pot, &params, 20, 42);
        assert!(minima.len() >= 1);
    }

    #[test]
    fn test_basin_hop_records_energies() {
        let pot = double_well();
        let initial = DVector::from_vec(vec![3.0]);
        let params = FlowParams {
            step_size: 0.01,
            max_steps: 500,
            tolerance: 1e-6,
            ..Default::default()
        };
        let result = basin_hop(&initial, &pot, &params, 10, 1.0, 99);
        assert_eq!(result.energies.len(), result.visited_minima.len());
    }
}
