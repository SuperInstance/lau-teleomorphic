//! Morse theory connection — attractors as critical points of Φ, indices = stability types.

use crate::{Potential, QuadraticPotential};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A critical point of the potential
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticalPoint {
    /// Location
    pub location: DVector<f64>,
    /// Morse index (number of negative eigenvalues of Hessian)
    pub index: usize,
    /// Potential value at critical point
    pub energy: f64,
    /// Eigenvalues of Hessian at this point
    pub hessian_eigenvalues: Vec<f64>,
    /// Type of critical point
    pub point_type: CriticalPointType,
}

/// Classification of critical points by Morse index
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CriticalPointType {
    /// Index 0: local minimum (attractor)
    Minimum,
    /// Index = dim - 1: local maximum (repeller)
    Maximum,
    /// Otherwise: saddle point
    Saddle,
}

impl CriticalPointType {
    pub fn from_index(index: usize, dim: usize) -> Self {
        if index == 0 {
            CriticalPointType::Minimum
        } else if index == dim {
            CriticalPointType::Maximum
        } else {
            CriticalPointType::Saddle
        }
    }
}

/// Morse theory analysis of a potential landscape
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorseAnalysis {
    /// Critical points found
    pub critical_points: Vec<CriticalPoint>,
    /// Morse polynomial: Σ t^index * count(index)
    pub morse_polynomial: Vec<usize>,
    /// Euler characteristic: Σ (-1)^index * count(index)
    pub euler_characteristic: i64,
}

/// Analyze a potential using Morse theory
pub fn analyze(potential: &dyn Potential, candidates: &[DVector<f64>]) -> MorseAnalysis {
    let dim = if candidates.is_empty() {
        1
    } else {
        candidates[0].len()
    };

    let mut critical_points = Vec::new();

    for candidate in candidates {
        let grad = potential.gradient(candidate);
        // Check if this is approximately a critical point
        if grad.norm() < 1.0 {
            let hessian = potential.hessian(candidate);
            let eigenvalues = hessian.symmetric_eigenvalues();
            let index = eigenvalues.iter().filter(|e| **e < -1e-10).count();

            let energy = potential.evaluate(candidate);
            let point_type = CriticalPointType::from_index(index, dim);

            critical_points.push(CriticalPoint {
                location: candidate.clone(),
                index,
                energy,
                hessian_eigenvalues: eigenvalues.iter().cloned().collect(),
                point_type,
            });
        }
    }

    // Compute Morse polynomial
    let max_index = critical_points.iter().map(|cp| cp.index).max().unwrap_or(0);
    let mut morse_polynomial = vec![0usize; max_index + 1];
    for cp in &critical_points {
        morse_polynomial[cp.index] += 1;
    }

    // Euler characteristic
    let euler_characteristic: i64 = critical_points
        .iter()
        .map(|cp| if cp.index % 2 == 0 { 1i64 } else { -1i64 })
        .sum();

    MorseAnalysis {
        critical_points,
        morse_polynomial,
        euler_characteristic,
    }
}

/// Find critical points by gradient flow from multiple starting points
pub fn find_critical_points(
    potential: &dyn Potential,
    starts: &[DVector<f64>],
    step_size: f64,
    max_steps: usize,
) -> Vec<CriticalPoint> {
    let dim = if starts.is_empty() {
        1
    } else {
        starts[0].len()
    };

    let mut found: Vec<CriticalPoint> = Vec::new();

    for start in starts {
        let mut state = start.clone();
        for _ in 0..max_steps {
            let grad = potential.gradient(&state);
            if grad.norm() < 1e-8 {
                break;
            }
            state -= grad.scale(step_size);
        }

        // Check if it's a new critical point
        let grad = potential.gradient(&state);
        if grad.norm() < 0.1 {
            let is_new = found
                .iter()
                .all(|cp| (cp.location - &state).norm() > 0.01);
            if is_new {
                let hessian = potential.hessian(&state);
                let eigenvalues = hessian.symmetric_eigenvalues();
                let index = eigenvalues.iter().filter(|e| **e < -1e-10).count();
                let energy = potential.evaluate(&state);
                let point_type = CriticalPointType::from_index(index, dim);

                found.push(CriticalPoint {
                    location: state,
                    index,
                    energy,
                    hessian_eigenvalues: eigenvalues.iter().cloned().collect(),
                    point_type,
                });
            }
        }
    }

    found
}

/// Compute the Morse-Smale graph (connections between critical points)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorseSmaleGraph {
    /// Edges between critical points
    pub edges: Vec<(usize, usize, f64)>, // (from_idx, to_idx, barrier_height)
}

impl MorseSmaleGraph {
    pub fn build(
        critical_points: &[CriticalPoint],
        potential: &dyn Potential,
        n_path_points: usize,
    ) -> Self {
        let mut edges = Vec::new();
        for i in 0..critical_points.len() {
            for j in (i + 1)..critical_points.len() {
                // Check if they differ by index 1
                if critical_points[i].index.abs_diff(critical_points[j].index) == 1 {
                    let barrier = super::basin_hopping::barrier_height(
                        &critical_points[i].location,
                        &critical_points[j].location,
                        potential,
                        n_path_points,
                    );
                    edges.push((i, j, barrier));
                }
            }
        }
        Self { edges }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double_well_1d() -> impl Potential {
        struct DW;
        impl Potential for DW {
            fn evaluate(&self, s: &DVector<f64>) -> f64 {
                let x = s[0];
                (x * x - 4.0).powi(2) / 16.0
            }
            fn gradient(&self, s: &DVector<f64>) -> DVector<f64> {
                let x = s[0];
                DVector::from_vec(vec![x * (x * x - 4.0) / 4.0])
            }
        }
        DW
    }

    #[test]
    fn test_critical_point_type() {
        assert_eq!(CriticalPointType::from_index(0, 2), CriticalPointType::Minimum);
        assert_eq!(CriticalPointType::from_index(2, 2), CriticalPointType::Maximum);
        assert_eq!(CriticalPointType::from_index(1, 2), CriticalPointType::Saddle);
    }

    #[test]
    fn test_morse_analysis_double_well() {
        let pot = double_well_1d();
        let candidates = vec![
            DVector::from_vec(vec![-2.0]),
            DVector::from_vec(vec![0.0]),
            DVector::from_vec(vec![2.0]),
        ];
        let analysis = analyze(&pot, &candidates);
        assert_eq!(analysis.critical_points.len(), 3);

        let minima: Vec<_> = analysis
            .critical_points
            .iter()
            .filter(|cp| cp.point_type == CriticalPointType::Minimum)
            .collect();
        assert_eq!(minima.len(), 2);
    }

    #[test]
    fn test_morse_polynomial() {
        let pot = double_well_1d();
        let candidates = vec![
            DVector::from_vec(vec![-2.0]),
            DVector::from_vec(vec![0.0]),
            DVector::from_vec(vec![2.0]),
        ];
        let analysis = analyze(&pot, &candidates);
        // 2 minima (index 0), 1 maximum (index 1)
        assert_eq!(analysis.morse_polynomial[0], 2);
        assert_eq!(analysis.morse_polynomial[1], 1);
    }

    #[test]
    fn test_euler_characteristic() {
        let pot = double_well_1d();
        let candidates = vec![
            DVector::from_vec(vec![-2.0]),
            DVector::from_vec(vec![0.0]),
            DVector::from_vec(vec![2.0]),
        ]);
        let analysis = analyze(&pot, &candidates);
        // χ = 2 - 1 = 1
        assert_eq!(analysis.euler_characteristic, 1);
    }

    #[test]
    fn test_find_critical_points() {
        let pot = double_well_1d();
        let starts = vec![
            DVector::from_vec(vec![-5.0]),
            DVector::from_vec(vec![0.5]),
            DVector::from_vec(vec![5.0]),
        ];
        let cps = find_critical_points(&pot, &starts, 0.01, 1000);
        assert!(cps.len() >= 2); // At least the two minima
    }

    #[test]
    fn test_morse_smale_graph() {
        let pot = double_well_1d();
        let cps = vec![
            CriticalPoint {
                location: DVector::from_vec(vec![-2.0]),
                index: 0,
                energy: 0.0,
                hessian_eigenvalues: vec![2.0],
                point_type: CriticalPointType::Minimum,
            },
            CriticalPoint {
                location: DVector::from_vec(vec![0.0]),
                index: 1,
                energy: 1.0,
                hessian_eigenvalues: vec![-2.0],
                point_type: CriticalPointType::Maximum,
            },
            CriticalPoint {
                location: DVector::from_vec(vec![2.0]),
                index: 0,
                energy: 0.0,
                hessian_eigenvalues: vec![2.0],
                point_type: CriticalPointType::Minimum,
            },
        ];
        let graph = MorseSmaleGraph::build(&cps, &pot, 100);
        // Should connect min(0)↔max(1) and max(1)↔min(2)
        assert_eq!(graph.edges.len(), 2);
    }

    #[test]
    fn test_quadratic_single_minimum() {
        let pot = QuadraticPotential::isotropic(DVector::from_vec(vec![0.0, 0.0]), 1.0);
        let candidates = vec![DVector::from_vec(vec![0.0, 0.0])];
        let analysis = analyze(&pot, &candidates);
        assert_eq!(analysis.critical_points.len(), 1);
        assert_eq!(analysis.critical_points[0].index, 0);
        assert_eq!(analysis.critical_points[0].point_type, CriticalPointType::Minimum);
    }
}
