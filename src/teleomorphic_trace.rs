//! Teleomorphic trace — agent leaves a trail that other agents follow.

use crate::{FlowParams, Potential, QuadraticPotential, gradient_flow};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A trace left by an agent — a trail of breadcrumbs
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trace {
    /// Points along the trace
    pub points: Vec<DVector<f64>>,
    /// Strength of the trace at each point (decays over time)
    pub strengths: Vec<f64>,
    /// Agent that left this trace
    pub agent_id: usize,
    /// Creation timestamp
    pub created_at: f64,
}

impl Trace {
    pub fn new(agent_id: usize) -> Self {
        Self {
            points: Vec::new(),
            strengths: Vec::new(),
            agent_id,
            created_at: 0.0,
        }
    }

    /// Add a point to the trace
    pub fn add_point(&mut self, point: DVector<f64>, strength: f64) {
        self.points.push(point);
        self.strengths.push(strength);
    }

    /// Decay all strengths
    pub fn decay(&mut self, factor: f64) {
        for s in &mut self.strengths {
            *s *= factor;
        }
    }

    /// Remove points with negligible strength
    pub fn prune(&mut self, threshold: f64) {
        let mut i = 0;
        while i < self.points.len() {
            if self.strengths[i] < threshold {
                self.points.remove(i);
                self.strengths.remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Compute the trace's attractive force on a state
    pub fn attraction(&self, state: &DVector<f64>, bandwidth: f64) -> DVector<f64> {
        let dim = state.len();
        let mut force = DVector::zeros(dim);
        let mut total_weight = 0.0;

        for (point, strength) in self.points.iter().zip(&self.strengths) {
            let diff = point - state;
            let dist_sq = diff.norm_squared();
            let weight = strength * (-dist_sq / (2.0 * bandwidth * bandwidth)).exp();
            force += diff.scale(weight);
            total_weight += weight;
        }

        if total_weight > 1e-15 {
            force.scale(1.0 / total_weight)
        } else {
            force
        }
    }

    /// Length of the trace
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether trace is empty
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Total strength remaining
    pub fn total_strength(&self) -> f64 {
        self.strengths.iter().sum()
    }
}

/// A trace field: collection of traces from multiple agents
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceField {
    /// All traces
    pub traces: Vec<Trace>,
    /// Trace decay rate per step
    pub decay_rate: f64,
    /// Bandwidth for trace attraction
    pub bandwidth: f64,
    /// Initial trace strength
    pub initial_strength: f64,
}

impl TraceField {
    pub fn new(decay_rate: f64, bandwidth: f64) -> Self {
        Self {
            traces: Vec::new(),
            decay_rate,
            bandwidth,
            initial_strength: 1.0,
        }
    }

    /// Record an agent's trajectory as a trace
    pub fn record_trajectory(
        &mut self,
        agent_id: usize,
        trajectory: &[DVector<f64>],
        sample_rate: usize,
    ) {
        let mut trace = Trace::new(agent_id);
        for (i, point) in trajectory.iter().enumerate() {
            if i % sample_rate == 0 {
                let strength = self.initial_strength * (1.0 - i as f64 / trajectory.len() as f64);
                trace.add_point(point.clone(), strength.max(0.1));
            }
        }
        self.traces.push(trace);
    }

    /// Decay all traces
    pub fn decay(&mut self) {
        for trace in &mut self.traces {
            trace.decay(self.decay_rate);
        }
    }

    /// Compute the combined attraction from all traces
    pub fn attraction(&self, state: &DVector<f64>) -> DVector<f64> {
        let mut force = DVector::zeros(state.len());
        for trace in &self.traces {
            force += trace.attraction(state, self.bandwidth);
        }
        force
    }

    /// Follow traces from a starting point
    pub fn follow_traces(
        &self,
        start: &DVector<f64>,
        n_steps: usize,
        step_size: f64,
        goal_potential: Option<&dyn Potential>,
    ) -> Vec<DVector<f64>> {
        let mut path = vec![start.clone()];
        let mut state = start.clone();

        for _ in 0..n_steps {
            let trace_force = self.attraction(&state);
            let goal_force = match goal_potential {
                Some(pot) => pot.gradient(&state).scale(-1.0),
                None => DVector::zeros(state.len()),
            };

            let combined = trace_force.scale(0.5) + goal_force.scale(0.5);
            state += combined.scale(step_size);
            path.push(state.clone());
        }

        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trace_creation() {
        let t = Trace::new(0);
        assert!(t.is_empty());
        assert_eq!(t.agent_id, 0);
    }

    #[test]
    fn test_trace_add_points() {
        let mut t = Trace::new(1);
        t.add_point(DVector::from_vec(vec![1.0, 0.0]), 1.0);
        t.add_point(DVector::from_vec(vec![2.0, 0.0]), 0.8);
        assert_eq!(t.len(), 2);
    }

    #[test]
    fn test_trace_decay() {
        let mut t = Trace::new(0);
        t.add_point(DVector::from_vec(vec![0.0]), 1.0);
        t.decay(0.5);
        assert!((t.strengths[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_trace_prune() {
        let mut t = Trace::new(0);
        t.add_point(DVector::from_vec(vec![0.0]), 0.5);
        t.add_point(DVector::from_vec(vec![1.0]), 0.001);
        t.prune(0.01);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn test_trace_attraction() {
        let mut t = Trace::new(0);
        t.add_point(DVector::from_vec(vec![10.0]), 1.0);
        let force = t.attraction(&DVector::from_vec(vec![9.0]), 2.0);
        assert!(force[0] > 0.0); // Pulled toward trace point
    }

    #[test]
    fn test_trace_total_strength() {
        let mut t = Trace::new(0);
        t.add_point(DVector::from_vec(vec![0.0]), 0.5);
        t.add_point(DVector::from_vec(vec![1.0]), 0.3);
        assert!((t.total_strength() - 0.8).abs() < 1e-10);
    }

    #[test]
    fn test_trace_field_record() {
        let mut field = TraceField::new(0.99, 2.0);
        let traj = vec![
            DVector::from_vec(vec![0.0]),
            DVector::from_vec(vec![1.0]),
            DVector::from_vec(vec![2.0]),
        ];
        field.record_trajectory(0, &traj, 1);
        assert_eq!(field.traces.len(), 1);
        assert!(!field.traces[0].is_empty());
    }

    #[test]
    fn test_trace_field_decay() {
        let mut field = TraceField::new(0.5, 2.0);
        let traj = vec![DVector::from_vec(vec![0.0])];
        field.record_trajectory(0, &traj, 1);
        let before = field.traces[0].total_strength();
        field.decay();
        let after = field.traces[0].total_strength();
        assert!(after < before);
    }

    #[test]
    fn test_trace_field_attraction() {
        let mut field = TraceField::new(0.99, 5.0);
        let traj = vec![DVector::from_vec(vec![10.0, 0.0])];
        field.record_trajectory(0, &traj, 1);
        let force = field.attraction(&DVector::from_vec(vec![0.0, 0.0]));
        // Should be pulled toward trace
        assert!(force.norm() > 0.0);
    }

    #[test]
    fn test_follow_traces() {
        let mut field = TraceField::new(0.99, 3.0);
        // Create a trace path going right
        let traj: Vec<DVector<f64>> = (0..10).map(|i| DVector::from_vec(vec![i as f64])).collect();
        field.record_trajectory(0, &traj, 1);

        let path = field.follow_traces(&DVector::from_vec(vec![0.0]), 20, 0.1, None);
        assert_eq!(path.len(), 21);
    }
}
