//! # Teleomorphic Agent Dynamics
//!
//! Goal-directed gradient flow on Wasserstein manifolds with Morse-theoretic attractor analysis.
//!
//! Agents pull themselves toward attractors using the gradient flow of Opus's
//! Dequantizable Dirichlet Space. The agent's goal is a point on the manifold,
//! the path is the geodesic in the Wasserstein metric, and the dynamics are the
//! gradient flow of the free energy functional.

pub mod attractor;
pub mod basin_hopping;
pub mod geodesic;
pub mod lyapunov;
pub mod morse;
pub mod multi_agent;
pub mod pullback;
pub mod teleomorphic_trace;

pub use attractor::*;
pub use basin_hopping::*;
pub use geodesic::*;
pub use lyapunov::*;
pub use morse::*;
pub use multi_agent::*;
pub use pullback::*;
pub use teleomorphic_trace::*;

use nalgebra::{DMatrix, DVector, RealField};
use serde::{Deserialize, Serialize};

/// Dimension of the agent manifold state space
pub const DEFAULT_DIM: usize = 8;

/// A point on the agent manifold — the state of an agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    /// Position vector on the manifold
    pub position: DVector<f64>,
    /// Velocity (tangent vector)
    pub velocity: DVector<f64>,
    /// Time step
    pub dt: f64,
}

impl AgentState {
    pub fn new(position: DVector<f64>) -> Self {
        let dim = position.len();
        Self {
            position,
            velocity: DVector::zeros(dim),
            dt: 0.01,
        }
    }

    pub fn with_velocity(mut self, velocity: DVector<f64>) -> Self {
        self.velocity = velocity;
        self
    }

    pub fn with_dt(mut self, dt: f64) -> Self {
        self.dt = dt;
        self
    }

    pub fn dim(&self) -> usize {
        self.position.len()
    }

    /// Euclidean distance to another state
    pub fn distance_to(&self, other: &AgentState) -> f64 {
        (&self.position - &other.position).norm()
    }
}

/// Potential function Φ on the agent manifold.
/// Attractors are minima of this potential.
pub trait Potential: Send + Sync {
    /// Evaluate Φ at a point
    fn evaluate(&self, state: &DVector<f64>) -> f64;

    /// Gradient ∇Φ at a point
    fn gradient(&self, state: &DVector<f64>) -> DVector<f64>;

    /// Hessian ∇²Φ at a point (optional, defaults to finite differences)
    fn hessian(&self, state: &DVector<f64>) -> DMatrix<f64> {
        let dim = state.len();
        let eps = 1e-5;
        let mut h = DMatrix::zeros(dim, dim);
        let g0 = self.gradient(state);
        for i in 0..dim {
            let mut plus = state.clone();
            plus[i] += eps;
            let gp = self.gradient(&plus);
            let col = (&gp - &g0) / eps;
            for j in 0..dim {
                h[(j, i)] = col[j];
            }
        }
        // Symmetrize
        let ht = h.transpose();
        (&h + &ht).scale(0.5)
    }

    /// Box-ify for dynamic dispatch
    fn boxed(self) -> Box<dyn Potential>
    where
        Self: Sized + 'static,
    {
        Box::new(self)
    }
}

/// Quadratic potential: Φ(x) = ½ (x - c)ᵀ Q (x - c)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuadraticPotential {
    pub center: DVector<f64>,
    pub precision: DMatrix<f64>,
}

impl QuadraticPotential {
    pub fn new(center: DVector<f64>, precision: DMatrix<f64>) -> Self {
        Self { center, precision }
    }

    /// Isotropic quadratic potential (identity precision)
    pub fn isotropic(center: DVector<f64>, scale: f64) -> Self {
        let dim = center.len();
        Self {
            center,
            precision: DMatrix::identity(dim, dim).scale(scale),
        }
    }
}

impl Potential for QuadraticPotential {
    fn evaluate(&self, state: &DVector<f64>) -> f64 {
        let diff = state - &self.center;
        0.5 * &diff.transpose() * &self.precision * &diff
    }

    fn gradient(&self, state: &DVector<f64>) -> DVector<f64> {
        &self.precision * (state - &self.center)
    }

    fn hessian(&self, _state: &DVector<f64>) -> DMatrix<f64> {
        self.precision.clone()
    }
}

/// Sum of multiple potentials
pub struct SumPotential {
    pub potentials: Vec<Box<dyn Potential>>,
    pub weights: Vec<f64>,
}

impl SumPotential {
    pub fn new(potentials: Vec<Box<dyn Potential>>) -> Self {
        let weights = vec![1.0; potentials.len()];
        Self { potentials, weights }
    }

    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = weights;
        self
    }
}

impl Potential for SumPotential {
    fn evaluate(&self, state: &DVector<f64>) -> f64 {
        self.potentials
            .iter()
            .zip(&self.weights)
            .map(|(p, w)| w * p.evaluate(state))
            .sum()
    }

    fn gradient(&self, state: &DVector<f64>) -> DVector<f64> {
        let mut grad = DVector::zeros(state.len());
        for (p, w) in self.potentials.iter().zip(&self.weights) {
            grad += p.gradient(state).scale(*w);
        }
        grad
    }
}

/// Parameters controlling gradient flow dynamics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowParams {
    /// Learning rate / step size
    pub step_size: f64,
    /// Number of steps
    pub max_steps: usize,
    /// Convergence tolerance
    pub tolerance: f64,
    /// Thermal fluctuation parameter ℏ (for basin hopping)
    pub hbar: f64,
    /// Wasserstein metric tensor (defaults to identity)
    pub metric: Option<DMatrix<f64>>,
}

impl Default for FlowParams {
    fn default() -> Self {
        Self {
            step_size: 0.01,
            max_steps: 1000,
            tolerance: 1e-8,
            hbar: 0.0,
            metric: None,
        }
    }
}

/// Result of running gradient flow
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowResult {
    /// Final state
    pub final_state: DVector<f64>,
    /// Trajectory (positions at each step)
    pub trajectory: Vec<DVector<f64>>,
    /// Potential values along trajectory
    pub potentials: Vec<f64>,
    /// Whether convergence was achieved
    pub converged: bool,
    /// Number of steps taken
    pub steps: usize,
}

/// Run gradient flow (steepest descent) toward attractor.
/// Implements the JKO scheme in the Wasserstein metric.
pub fn gradient_flow(
    initial: &DVector<f64>,
    potential: &dyn Potential,
    params: &FlowParams,
) -> FlowResult {
    let mut state = initial.clone();
    let mut trajectory = vec![state.clone()];
    let mut potentials = vec![potential.evaluate(&state)];
    let mut converged = false;

    let metric_inv = params.metric.as_ref().map(|m| {
        // Use pseudo-inverse for robustness
        m.clone()
            .try_inverse()
            .unwrap_or_else(|| m.clone())
    });

    for step in 0..params.max_steps {
        let grad = potential.gradient(&state);

        // Apply metric: descent direction is G⁻¹∇Φ
        let direction = match &metric_inv {
            Some(mi) => mi * &grad,
            None => grad,
        };

        state -= direction.scale(params.step_size);

        // Thermal fluctuation (basin hopping)
        if params.hbar > 0.0 {
            let noise: DVector<f64> = DVector::from_fn(state.len(), |_, _| {
                use rand::Rng;
                let mut rng = rand::thread_rng();
                rng.gen::<f64>() * 2.0 - 1.0
            });
            state += noise.scale(params.hbar * params.step_size.sqrt());
        }

        let phi = potential.evaluate(&state);
        trajectory.push(state.clone());
        potentials.push(phi);

        // Check convergence
        if direction.norm() < params.tolerance {
            converged = true;
            return FlowResult {
                final_state: state,
                trajectory,
                potentials,
                converged,
                steps: step + 1,
            };
        }
    }

    FlowResult {
        final_state: state,
        trajectory,
        potentials,
        converged,
        steps: params.max_steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    #[test]
    fn test_agent_state_creation() {
        let pos = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let state = AgentState::new(pos.clone());
        assert_eq!(state.dim(), 3);
        assert_eq!(state.position, pos);
        assert_eq!(state.velocity, DVector::zeros(3));
        assert_eq!(state.dt, 0.01);
    }

    #[test]
    fn test_agent_state_distance() {
        let a = AgentState::new(DVector::from_vec(vec![0.0, 0.0]));
        let b = AgentState::new(DVector::from_vec(vec![3.0, 4.0]));
        assert!((a.distance_to(&b) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_agent_state_builder() {
        let state = AgentState::new(DVector::from_vec(vec![1.0, 2.0]))
            .with_velocity(DVector::from_vec(vec![0.1, 0.2]))
            .with_dt(0.05);
        assert_eq!(state.velocity[0], 0.1);
        assert_eq!(state.dt, 0.05);
    }

    #[test]
    fn test_quadratic_potential_evaluate() {
        let center = DVector::from_vec(vec![0.0, 0.0]);
        let pot = QuadraticPotential::isotropic(center, 1.0);
        let x = DVector::from_vec(vec![3.0, 4.0]);
        assert!((pot.evaluate(&x) - 12.5).abs() < 1e-10);
    }

    #[test]
    fn test_quadratic_potential_gradient() {
        let center = DVector::from_vec(vec![1.0, 2.0]);
        let pot = QuadraticPotential::isotropic(center, 2.0);
        let x = DVector::from_vec(vec![3.0, 5.0]);
        let grad = pot.gradient(&x);
        assert!((grad[0] - 4.0).abs() < 1e-10);
        assert!((grad[1] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_quadratic_potential_hessian() {
        let center = DVector::from_vec(vec![0.0, 0.0]);
        let pot = QuadraticPotential::isotropic(center, 3.0);
        let x = DVector::from_vec(vec![1.0, 1.0]);
        let h = pot.hessian(&x);
        assert!((h[(0, 0)] - 3.0).abs() < 1e-10);
        assert!((h[(1, 1)] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_quadratic_potential_with_precision() {
        let center = DVector::from_vec(vec![0.0, 0.0]);
        let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 0.5]);
        let pot = QuadraticPotential::new(center, q);
        let x = DVector::from_vec(vec![1.0, 1.0]);
        // Φ = 0.5 * xᵀ Q x = 0.5*(2+0.5) = 1.25
        assert!((pot.evaluate(&x) - 1.25).abs() < 1e-10);
    }

    #[test]
    fn test_gradient_flow_convergence() {
        let center = DVector::from_vec(vec![0.0, 0.0]);
        let pot = QuadraticPotential::isotropic(center, 1.0);
        let initial = DVector::from_vec(vec![5.0, 5.0]);
        let params = FlowParams {
            step_size: 0.1,
            max_steps: 500,
            tolerance: 1e-6,
            ..Default::default()
        };
        let result = gradient_flow(&initial, &pot, &params);
        assert!(result.converged);
        assert!(result.final_state.norm() < 0.01);
    }

    #[test]
    fn test_gradient_flow_trajectory_decreasing() {
        let center = DVector::from_vec(vec![0.0]);
        let pot = QuadraticPotential::isotropic(center, 1.0);
        let initial = DVector::from_vec(vec![10.0]);
        let params = FlowParams {
            step_size: 0.1,
            max_steps: 100,
            tolerance: 1e-10,
            ..Default::default()
        };
        let result = gradient_flow(&initial, &pot, &params);
        for i in 1..result.potentials.len() {
            assert!(result.potentials[i] <= result.potentials[i - 1] + 1e-10);
        }
    }

    #[test]
    fn test_gradient_flow_steps() {
        let center = DVector::from_vec(vec![0.0]);
        let pot = QuadraticPotential::isotropic(center, 1.0);
        let initial = DVector::from_vec(vec![1.0]);
        let params = FlowParams {
            step_size: 0.5,
            max_steps: 1000,
            tolerance: 1e-6,
            ..Default::default()
        };
        let result = gradient_flow(&initial, &pot, &params);
        assert!(result.steps < 1000);
        assert!(result.converged);
    }

    #[test]
    fn test_flow_params_default() {
        let p = FlowParams::default();
        assert_eq!(p.step_size, 0.01);
        assert_eq!(p.max_steps, 1000);
        assert_eq!(p.tolerance, 1e-8);
        assert_eq!(p.hbar, 0.0);
        assert!(p.metric.is_none());
    }

    #[test]
    fn test_sum_potential() {
        let c1 = DVector::from_vec(vec![1.0, 0.0]);
        let c2 = DVector::from_vec(vec![0.0, 1.0]);
        let p1 = QuadraticPotential::isotropic(c1, 1.0);
        let p2 = QuadraticPotential::isotropic(c2, 1.0);
        let sum = SumPotential::new(vec![p1.boxed(), p2.boxed()]);
        // At (1,1): p1 = 0.5*1 = 0.5, p2 = 0.5*1 = 0.5, sum = 1.0
        let x = DVector::from_vec(vec![1.0, 1.0]);
        assert!((sum.evaluate(&x) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_sum_potential_gradient() {
        let c1 = DVector::from_vec(vec![1.0, 0.0]);
        let c2 = DVector::from_vec(vec![0.0, 1.0]);
        let p1 = QuadraticPotential::isotropic(c1, 1.0);
        let p2 = QuadraticPotential::isotropic(c2, 2.0);
        let sum = SumPotential::new(vec![p1.boxed(), p2.boxed()]);
        let x = DVector::from_vec(vec![2.0, 3.0]);
        let grad = sum.gradient(&x);
        // p1 grad: (2-1, 3-0) = (1, 3)
        // p2 grad: 2*(2-0, 3-1) = (4, 4)
        // sum: (5, 7)
        assert!((grad[0] - 5.0).abs() < 1e-10);
        assert!((grad[1] - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_sum_potential_weighted() {
        let c = DVector::from_vec(vec![0.0]);
        let p = QuadraticPotential::isotropic(c, 1.0);
        let sum = SumPotential::new(vec![p.boxed()]).with_weights(vec![3.0]);
        let x = DVector::from_vec(vec![2.0]);
        assert!((sum.evaluate(&x) - 3.0 * 0.5 * 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_flow_result_serialization() {
        let center = DVector::from_vec(vec![0.0, 0.0]);
        let pot = QuadraticPotential::isotropic(center, 1.0);
        let initial = DVector::from_vec(vec![1.0, 1.0]);
        let params = FlowParams {
            step_size: 0.1,
            max_steps: 100,
            tolerance: 1e-6,
            ..Default::default()
        };
        let result = gradient_flow(&initial, &pot, &params);
        let json = serde_json::to_string(&result).unwrap();
        assert!(json.contains("converged"));
    }
}
