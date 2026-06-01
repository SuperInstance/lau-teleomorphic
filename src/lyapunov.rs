//! Lyapunov stability analysis around attractors.

use crate::{Potential, gradient_flow, FlowParams};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Lyapunov function V(s) that decreases along trajectories
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LyapunovFunction {
    /// The potential Φ serves as the Lyapunov function
    pub center: DVector<f64>,
}

impl LyapunovFunction {
    pub fn new(center: DVector<f64>) -> Self {
        Self { center }
    }

    /// V(s) = Φ(s) - Φ(center) = Φ(s) (since ∇Φ(center)=0, Φ(center)=0 for quadratic centered)
    pub fn evaluate(&self, state: &DVector<f64>) -> f64 {
        (state - &self.center).norm_squared() * 0.5
    }

    /// ∇V(s) = s - center
    pub fn gradient(&self, state: &DVector<f64>) -> DVector<f64> {
        state - &self.center
    }

    /// Check Lyapunov stability: V decreases along trajectory
    pub fn is_stable(&self, trajectory: &[DVector<f64>]) -> bool {
        for i in 1..trajectory.len() {
            if self.evaluate(&trajectory[i]) > self.evaluate(&trajectory[i - 1]) + 1e-12 {
                return false;
            }
        }
        true
    }

    /// Compute the rate of decrease: dV/dt = ∇V · ẋ
    pub fn decay_rate(&self, state: &DVector<f64>, velocity: &DVector<f64>) -> f64 {
        self.gradient(state).dot(velocity)
    }
}

/// Result of a Lyapunov stability analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityResult {
    /// Is the attractor Lyapunov stable?
    pub is_stable: bool,
    /// Lyapunov exponents (eigenvalues of linearized dynamics)
    pub exponents: Vec<f64>,
    /// Estimated basin radius
    pub basin_radius: f64,
    /// Convergence rate (dominant eigenvalue)
    pub convergence_rate: f64,
}

/// Analyze stability of an attractor using Lyapunov theory
pub fn analyze_stability(
    attractor_center: &DVector<f64>,
    potential: &dyn Potential,
    perturbation: f64,
) -> StabilityResult {
    // Linearize around attractor: Jacobian = Hessian of Φ
    let hessian = potential.hessian(attractor_center);

    // Eigenvalues of Hessian = Lyapunov exponents (negated for stability)
    let eigenvalues = hessian.symmetric_eigenvalues();

    let exponents: Vec<f64> = eigenvalues.iter().map(|e| -*e).collect();

    // Stable if all exponents negative (all Hessian eigenvalues positive)
    let is_stable = eigenvalues.iter().all(|e| *e > 0.0);

    // Convergence rate = smallest Hessian eigenvalue (slowest direction)
    let convergence_rate = eigenvalues
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);

    // Estimate basin radius from Lyapunov function
    let basin_radius = if convergence_rate > 0.0 {
        perturbation * 10.0 / convergence_rate.sqrt()
    } else {
        0.0
    };

    StabilityResult {
        is_stable,
        exponents,
        basin_radius,
        convergence_rate,
    }
}

/// Verify Lyapunov stability by running trajectories from perturbed states
pub fn verify_stability(
    center: &DVector<f64>,
    potential: &dyn Potential,
    params: &FlowParams,
    n_perturbations: usize,
    perturbation_scale: f64,
) -> bool {
    let lyap = LyapunovFunction::new(center.clone());

    for i in 0..n_perturbations {
        let mut perturbed = center.clone();
        // Deterministic perturbation in each direction
        let dim = center.len();
        for d in 0..dim {
            let angle = (i * dim + d) as f64 * std::f64::consts::PI / (n_perturbations * dim) as f64;
            perturbed[d] += perturbation_scale * angle.cos();
        }

        let result = gradient_flow(&perturbed, potential, params);
        if !lyap.is_stable(&result.trajectory) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuadraticPotential;

    #[test]
    fn test_lyapunov_evaluate() {
        let lyap = LyapunovFunction::new(DVector::from_vec(vec![0.0, 0.0]));
        let val = lyap.evaluate(&DVector::from_vec(vec![3.0, 4.0]));
        assert!((val - 12.5).abs() < 1e-10);
    }

    #[test]
    fn test_lyapunov_gradient() {
        let lyap = LyapunovFunction::new(DVector::from_vec(vec![1.0, 2.0]));
        let grad = lyap.gradient(&DVector::from_vec(vec![4.0, 6.0]));
        assert!((grad[0] - 3.0).abs() < 1e-10);
        assert!((grad[1] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_lyapunov_stability_check() {
        let lyap = LyapunovFunction::new(DVector::from_vec(vec![0.0]));
        let decreasing = vec![
            DVector::from_vec(vec![5.0]),
            DVector::from_vec(vec![4.0]),
            DVector::from_vec(vec![3.0]),
        ];
        assert!(lyap.is_stable(&decreasing));

        let increasing = vec![
            DVector::from_vec(vec![3.0]),
            DVector::from_vec(vec![4.0]),
        ];
        assert!(!lyap.is_stable(&increasing));
    }

    #[test]
    fn test_lyapunov_decay_rate() {
        let lyap = LyapunovFunction::new(DVector::from_vec(vec![0.0]));
        let state = DVector::from_vec(vec![2.0]);
        let vel = DVector::from_vec(vec![-1.0]);
        let rate = lyap.decay_rate(&state, &vel);
        assert!(rate < 0.0); // V decreasing
    }

    #[test]
    fn test_stability_analysis() {
        let center = DVector::from_vec(vec![0.0, 0.0]);
        let pot = QuadraticPotential::isotropic(center.clone(), 2.0);
        let result = analyze_stability(&center, &pot, 0.1);
        assert!(result.is_stable);
        assert!(result.convergence_rate > 0.0);
    }

    #[test]
    fn test_stability_exponents() {
        let center = DVector::from_vec(vec![0.0]);
        let pot = QuadraticPotential::isotropic(center.clone(), 3.0);
        let result = analyze_stability(&center, &pot, 0.1);
        // All exponents should be negative for stable attractor
        assert!(result.exponents.iter().all(|e| *e < 0.0));
    }

    #[test]
    fn test_verify_stability() {
        let center = DVector::from_vec(vec![0.0, 0.0]);
        let pot = QuadraticPotential::isotropic(center.clone(), 1.0);
        let params = FlowParams {
            step_size: 0.1,
            max_steps: 200,
            tolerance: 1e-8,
            ..Default::default()
        };
        let stable = verify_stability(&center, &pot, &params, 3, 1.0);
        assert!(stable);
    }

    #[test]
    fn test_lyapunov_trajectory_stability() {
        let center = DVector::from_vec(vec![0.0]);
        let pot = QuadraticPotential::isotropic(center.clone(), 1.0);
        let initial = DVector::from_vec(vec![5.0]);
        let params = FlowParams {
            step_size: 0.1,
            max_steps: 200,
            tolerance: 1e-8,
            ..Default::default()
        };
        let result = gradient_flow(&initial, &pot, &params);
        let lyap = LyapunovFunction::new(center);
        assert!(lyap.is_stable(&result.trajectory));
    }
}
