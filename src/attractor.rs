//! Attractor basins — goal states as minima of potential Φ on agent manifold.

use crate::{FlowParams, Potential, QuadraticPotential, gradient_flow};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// An attractor: a stable fixed point of the gradient flow
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attractor {
    /// Location of the attractor on the manifold
    pub center: DVector<f64>,
    /// Strength (precision of quadratic approximation)
    pub strength: f64,
    /// Radius of the basin of attraction
    pub basin_radius: f64,
    /// Label for identification
    pub label: String,
}

impl Attractor {
    pub fn new(center: DVector<f64>, strength: f64) -> Self {
        let basin_radius = 1.0 / strength.sqrt().max(1e-10);
        Self {
            center,
            strength,
            basin_radius,
            label: String::new(),
        }
    }

    pub fn with_basin_radius(mut self, r: f64) -> Self {
        self.basin_radius = r;
        self
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Build the quadratic potential for this attractor
    pub fn potential(&self) -> QuadraticPotential {
        let dim = self.center.len();
        QuadraticPotential::new(
            self.center.clone(),
            DMatrix::identity(dim, dim).scale(self.strength),
        )
    }

    /// Check if a state is within this attractor's basin
    pub fn contains(&self, state: &DVector<f64>) -> bool {
        (state - &self.center).norm() < self.basin_radius
    }

    /// Distance from state to attractor center
    pub fn distance(&self, state: &DVector<f64>) -> f64 {
        (state - &self.center).norm()
    }
}

/// A collection of attractors forming a landscape
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttractorLandscape {
    pub attractors: Vec<Attractor>,
}

impl AttractorLandscape {
    pub fn new(attractors: Vec<Attractor>) -> Self {
        Self { attractors }
    }

    /// Evaluate combined potential at a point
    pub fn evaluate(&self, state: &DVector<f64>) -> f64 {
        self.attractors
            .iter()
            .map(|a| a.potential().evaluate(state))
            .fold(f64::INFINITY, f64::min)
    }

    /// Find the nearest attractor to a given state
    pub fn nearest(&self, state: &DVector<f64>) -> (usize, f64) {
        self.attractors
            .iter()
            .enumerate()
            .map(|(i, a)| (i, a.distance(state)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap_or((0, f64::INFINITY))
    }

    /// Find which basin a state belongs to
    pub fn basin_of(&self, state: &DVector<f64>) -> Option<usize> {
        self.attractors
            .iter()
            .position(|a| a.contains(state))
    }

    /// Classify a state: return the index of the nearest attractor
    pub fn classify(&self, state: &DVector<f64>) -> usize {
        self.nearest(state).0
    }

    /// Combined potential as sum of Gaussians (softmin)
    pub fn combined_potential(&self, state: &DVector<f64>, beta: f64) -> f64 {
        let vals: Vec<f64> = self.attractors.iter().map(|a| a.potential().evaluate(state)).collect();
        let max_val = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = vals.iter().map(|v| (-beta * (v - max_val)).exp()).sum();
        max_val - (1.0 / beta) * sum.ln()
    }

    /// Gradient of combined potential
    pub fn combined_gradient(&self, state: &DVector<f64>, beta: f64) -> DVector<f64> {
        let vals: Vec<f64> = self.attractors.iter().map(|a| a.potential().evaluate(state)).collect();
        let grads: Vec<DVector<f64>> = self.attractors.iter().map(|a| a.potential().gradient(state)).collect();
        let max_val = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = vals.iter().map(|v| (-beta * (v - max_val)).exp()).collect();
        let w_sum: f64 = weights.iter().sum();
        let mut grad = DVector::zeros(state.len());
        for (g, w) in grads.iter().zip(&weights) {
            grad += g.scale(w / w_sum);
        }
        grad
    }

    /// Flow a state to its attractor
    pub fn flow_to_attractor(&self, state: &DVector<f64>, params: &FlowParams) -> crate::FlowResult {
        let (idx, _) = self.nearest(state);
        let pot = self.attractors[idx].potential();
        gradient_flow(state, &pot, params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_attractor_creation() {
        let a = Attractor::new(DVector::from_vec(vec![1.0, 2.0]), 2.0);
        assert_eq!(a.center[0], 1.0);
        assert_eq!(a.strength, 2.0);
    }

    #[test]
    fn test_attractor_contains() {
        let a = Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 1.0)
            .with_basin_radius(5.0);
        assert!(a.contains(&DVector::from_vec(vec![3.0, 4.0])));
        assert!(!a.contains(&DVector::from_vec(vec![4.0, 4.0])));
    }

    #[test]
    fn test_attractor_distance() {
        let a = Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 1.0);
        let d = a.distance(&DVector::from_vec(vec![3.0, 4.0]));
        assert!((d - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_attractor_potential() {
        let a = Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 2.0);
        let pot = a.potential();
        let x = DVector::from_vec(vec![1.0, 1.0]);
        // Φ = 0.5 * 2 * (1² + 1²) = 2.0
        assert!((pot.evaluate(&x) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_landscape_nearest() {
        let a1 = Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 1.0);
        let a2 = Attractor::new(DVector::from_vec(vec![10.0, 10.0]), 1.0);
        let landscape = AttractorLandscape::new(vec![a1, a2]);
        let state = DVector::from_vec(vec![1.0, 1.0]);
        assert_eq!(landscape.nearest(&state).0, 0);
    }

    #[test]
    fn test_landscape_basin_of() {
        let a1 = Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 1.0).with_basin_radius(3.0);
        let a2 = Attractor::new(DVector::from_vec(vec![10.0, 10.0]), 1.0).with_basin_radius(3.0);
        let landscape = AttractorLandscape::new(vec![a1, a2]);
        assert_eq!(landscape.basin_of(&DVector::from_vec(vec![1.0, 1.0])), Some(0));
        assert_eq!(landscape.basin_of(&DVector::from_vec(vec![9.0, 9.0])), Some(1));
        assert_eq!(landscape.basin_of(&DVector::from_vec(vec![5.0, 5.0])), None);
    }

    #[test]
    fn test_landscape_classify() {
        let a1 = Attractor::new(DVector::from_vec(vec![0.0]), 1.0);
        let a2 = Attractor::new(DVector::from_vec(vec![10.0]), 1.0);
        let landscape = AttractorLandscape::new(vec![a1, a2]);
        assert_eq!(landscape.classify(&DVector::from_vec(vec![2.0])), 0);
        assert_eq!(landscape.classify(&DVector::from_vec(vec![8.0])), 1);
    }

    #[test]
    fn test_landscape_combined_potential() {
        let a1 = Attractor::new(DVector::from_vec(vec![0.0]), 1.0);
        let a2 = Attractor::new(DVector::from_vec(vec![10.0]), 1.0);
        let landscape = AttractorLandscape::new(vec![a1, a2]);
        // At midpoint, combined potential should be roughly average
        let val = landscape.combined_potential(&DVector::from_vec(vec![5.0]), 1.0);
        assert!(val > 0.0);
        assert!(val < 100.0);
    }

    #[test]
    fn test_attractor_label() {
        let a = Attractor::new(DVector::from_vec(vec![0.0]), 1.0)
            .with_label("home");
        assert_eq!(a.label, "home");
    }
}
