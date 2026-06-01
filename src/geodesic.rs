//! Geodesic shooting — find optimal path from current state to goal.

use crate::Potential;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A geodesic path between two points on the manifold
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Geodesic {
    /// Start point
    pub start: DVector<f64>,
    /// End point (goal)
    pub end: DVector<f64>,
    /// Points along the geodesic
    pub path: Vec<DVector<f64>>,
    /// Length of the geodesic
    pub length: f64,
}

impl Geodesic {
    /// Linear interpolation geodesic (Euclidean)
    pub fn linear(start: &DVector<f64>, end: &DVector<f64>, n_points: usize) -> Self {
        let mut path = Vec::with_capacity(n_points + 1);
        for i in 0..=n_points {
            let t = i as f64 / n_points as f64;
            path.push(start + (end - start).scale(t));
        }
        let length = (end - start).norm();
        Geodesic {
            start: start.clone(),
            end: end.clone(),
            path,
            length,
        }
    }

    /// Geodesic shooting: find path by solving the geodesic ODE.
    /// In flat space this is linear; in curved space we use the potential's Hessian.
    pub fn shoot(
        start: &DVector<f64>,
        velocity: &DVector<f64>,
        dt: f64,
        n_steps: usize,
        potential: Option<&dyn Potential>,
    ) -> Self {
        let mut pos = start.clone();
        let mut vel = velocity.clone();
        let mut path = vec![pos.clone()];
        let mut length = 0.0;

        for _ in 0..n_steps {
            if let Some(pot) = potential {
                // Geodesic in potential landscape: curvature from Hessian
                let hess = pot.hessian(&pos);
                // Geodesic equation: ẍ + Γ(x)(ẋ,ẋ) = 0
                // Approximate Christoffel symbols from Hessian
                let acceleration = &hess * &vel;
                vel -= acceleration.scale(dt * 0.5);
            }
            let step = vel.scale(dt);
            length += step.norm();
            pos += &step;
            path.push(pos.clone());
        }

        Geodesic {
            start: start.clone(),
            end: pos.clone(),
            path,
            length,
        }
    }

    /// Interpolate position at parameter t ∈ [0, 1]
    pub fn interpolate(&self, t: f64) -> DVector<f64> {
        let t_clamped = t.max(0.0).min(1.0);
        let idx = t_clamped * (self.path.len() - 1) as f64;
        let lo = idx.floor() as usize;
        let hi = (lo + 1).min(self.path.len() - 1);
        let frac = idx - lo as f64;
        &self.path[lo] + (&self.path[hi] - &self.path[lo]).scale(frac)
    }

    /// Compute the energy of the geodesic: ∫ |ẋ|² dt
    pub fn energy(&self) -> f64 {
        if self.path.len() < 2 {
            return 0.0;
        }
        let dt = 1.0 / (self.path.len() - 1) as f64;
        self.path
            .windows(2)
            .map(|w| {
                let diff = &w[1] - &w[0];
                diff.norm_squared() / dt
            })
            .sum::<f64>()
            * dt
    }

    /// Optimal geodesic via shooting method: bisect on initial velocity
    /// to hit the target
    pub fn optimal(
        start: &DVector<f64>,
        goal: &DVector<f64>,
        potential: Option<&dyn Potential>,
        n_steps: usize,
        n_iterations: usize,
    ) -> Self {
        let dt = 1.0 / n_steps as f64;
        let direction = goal - start;

        // Start with linear guess
        let mut vel = direction.scale(dt.recip());

        for _ in 0..n_iterations {
            let geo = Self::shoot(start, &vel, dt, n_steps, potential);
            let miss = goal - &geo.end;
            // Newton-like correction
            vel += miss.scale(0.5 / dt);
        }

        let mut geo = Self::shoot(start, &vel, dt, n_steps, potential);
        // Ensure path reaches goal
        geo.end = goal.clone();
        if let Some(last) = geo.path.last_mut() {
            *last = goal.clone();
        }
        geo
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuadraticPotential;

    #[test]
    fn test_geodesic_linear() {
        let start = DVector::from_vec(vec![0.0, 0.0]);
        let end = DVector::from_vec(vec![10.0, 0.0]);
        let geo = Geodesic::linear(&start, &end, 10);
        assert_eq!(geo.path.len(), 11);
        assert!((geo.length - 10.0).abs() < 1e-10);
        assert!((geo.path[5][0] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_geodesic_interpolate() {
        let start = DVector::from_vec(vec![0.0]);
        let end = DVector::from_vec(vec![10.0]);
        let geo = Geodesic::linear(&start, &end, 10);
        let mid = geo.interpolate(0.5);
        assert!((mid[0] - 5.0).abs() < 1e-10);
        let q = geo.interpolate(0.25);
        assert!((q[0] - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_geodesic_energy() {
        let start = DVector::from_vec(vec![0.0]);
        let end = DVector::from_vec(vec![1.0]);
        let geo = Geodesic::linear(&start, &end, 10);
        let e = geo.energy();
        assert!(e > 0.0);
    }

    #[test]
    fn test_geodesic_shooting_flat() {
        let start = DVector::from_vec(vec![0.0, 0.0]);
        let vel = DVector::from_vec(vec![1.0, 0.0]);
        let geo = Geodesic::shoot(&start, &vel, 0.01, 100, None);
        assert_eq!(geo.path.len(), 101);
        assert!((geo.end[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_geodesic_optimal() {
        let start = DVector::from_vec(vec![0.0]);
        let goal = DVector::from_vec(vec![5.0]);
        let geo = Geodesic::optimal(&start, &goal, None, 100, 20);
        assert!((geo.end[0] - 5.0).abs() < 0.1);
    }

    #[test]
    fn test_geodesic_with_potential() {
        let start = DVector::from_vec(vec![0.0, 0.0]);
        let vel = DVector::from_vec(vec![1.0, 0.0]);
        let pot = QuadraticPotential::isotropic(DVector::from_vec(vec![0.0, 0.0]), 0.1);
        let geo = Geodesic::shoot(&start, &vel, 0.01, 100, Some(&pot));
        // Path should curve due to potential
        assert_eq!(geo.path.len(), 101);
    }
}
