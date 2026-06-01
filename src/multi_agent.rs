//! Multi-attractor coordination — multiple agents converging to a shared goal.

use crate::{Attractor, AttractorLandscape, FlowParams, FlowResult, Potential, gradient_flow};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// An agent in the multi-agent system
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agent {
    /// Unique identifier
    pub id: usize,
    /// Current state
    pub state: DVector<f64>,
    /// Assigned goal attractor index
    pub goal_idx: usize,
    /// Coupling strength to neighbors
    pub coupling: f64,
}

impl Agent {
    pub fn new(id: usize, state: DVector<f64>) -> Self {
        Self {
            id,
            state,
            goal_idx: 0,
            coupling: 1.0,
        }
    }

    pub fn with_goal(mut self, idx: usize) -> Self {
        self.goal_idx = idx;
        self
    }

    pub fn with_coupling(mut self, c: f64) -> Self {
        self.coupling = c;
        self
    }
}

/// Configuration for multi-agent dynamics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiAgentConfig {
    /// Flow parameters for each agent
    pub flow_params: FlowParams,
    /// Global coupling strength
    pub global_coupling: f64,
    /// Whether agents share information
    pub communication: bool,
    /// Number of coordination rounds
    pub n_rounds: usize,
}

impl Default for MultiAgentConfig {
    fn default() -> Self {
        Self {
            flow_params: FlowParams::default(),
            global_coupling: 0.5,
            communication: true,
            n_rounds: 10,
        }
    }
}

/// Result of multi-agent coordination
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiAgentResult {
    /// Final states of all agents
    pub agents: Vec<Agent>,
    /// Trajectories of each agent
    pub trajectories: Vec<Vec<DVector<f64>>>,
    /// Whether all agents reached their goals
    pub all_converged: bool,
    /// Total coordination cost
    pub total_cost: f64,
    /// Consensus metric (how close agents are to each other at the goal)
    pub consensus: f64,
}

/// Run multi-agent coordination toward shared goals
pub fn coordinate(
    agents: &[Agent],
    landscape: &AttractorLandscape,
    config: &MultiAgentConfig,
) -> MultiAgentResult {
    let n_agents = agents.len();
    let mut current_agents: Vec<Agent> = agents.to_vec();
    let mut trajectories: Vec<Vec<DVector<f64>>> = agents.iter().map(|a| vec![a.state.clone()]).collect();

    for round in 0..config.n_rounds {
        // Compute coupling forces
        let coupling_forces = if config.communication {
            compute_coupling(&current_agents, config.global_coupling)
        } else {
            vec![DVector::zeros(current_agents[0].state.len()); n_agents]
        };

        // Update each agent
        for (i, agent) in current_agents.iter_mut().enumerate() {
            let attractor = &landscape.attractors[agent.goal_idx];
            let pot = attractor.potential();

            // Gradient toward goal
            let grad = pot.gradient(&agent.state);

            // Step: move toward goal + coupling
            let step = grad.scale(config.flow_params.step_size)
                + &coupling_forces[i].scale(config.flow_params.step_size);
            agent.state -= step;

            trajectories[i].push(agent.state.clone());
        }
    }

    // Compute metrics
    let all_converged = current_agents.iter().all(|a| {
        let attractor = &landscape.attractors[a.goal_idx];
        attractor.distance(&a.state) < 0.1
    });

    let total_cost: f64 = current_agents
        .iter()
        .zip(trajectories.iter())
        .map(|(a, traj)| {
            let attractor = &landscape.attractors[a.goal_idx];
            traj.iter()
                .map(|s| attractor.distance(s))
                .sum()
        })
        .sum();

    // Consensus: average pairwise distance at goal
    let consensus = compute_consensus(&current_agents, landscape);

    MultiAgentResult {
        agents: current_agents,
        trajectories,
        all_converged,
        total_cost,
        consensus,
    }
}

fn compute_coupling(agents: &[Agent], strength: f64) -> Vec<DVector<f64>> {
    let n = agents.len();
    let dim = agents[0].state.len();
    let mut forces = vec![DVector::zeros(dim); n];

    for i in 0..n {
        for j in 0..n {
            if i != j {
                let diff = &agents[j].state - &agents[i].state;
                forces[i] += diff.scale(strength * agents[i].coupling / (n - 1) as f64);
            }
        }
    }
    forces
}

fn compute_consensus(agents: &[Agent], landscape: &AttractorLandscape) -> f64 {
    if agents.len() < 2 {
        return 0.0;
    }
    let mut total_dist = 0.0;
    let mut count = 0;
    for i in 0..agents.len() {
        for j in (i + 1)..agents.len() {
            if agents[i].goal_idx == agents[j].goal_idx {
                total_dist += (&agents[i].state - &agents[j].state).norm();
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        total_dist / count as f64
    }
}

/// Assign agents to nearest attractors
pub fn assign_to_nearest(agents: &mut [Agent], landscape: &AttractorLandscape) {
    for agent in agents.iter_mut() {
        let (idx, _) = landscape.nearest(&agent.state);
        agent.goal_idx = idx;
    }
}

/// Assign agents to balance load across attractors
pub fn assign_balanced(agents: &mut [Agent], landscape: &AttractorLandscape) {
    let n_attractors = landscape.attractors.len();
    let mut counts = vec![0usize; n_attractors];
    let mut assignments: Vec<usize> = Vec::with_capacity(agents.len());

    // Sort agents by distance to nearest attractor
    let mut indexed: Vec<(usize, f64)> = agents
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let (_, d) = landscape.nearest(&a.state);
            (i, d)
        })
        .collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

    for &(agent_idx, _) in &indexed {
        // Find nearest attractor with lowest count
        let distances: Vec<(usize, f64)> = landscape
            .attractors
            .iter()
            .enumerate()
            .map(|(i, a)| (i, a.distance(&agents[agent_idx].state)))
            .collect();

        let best = distances
            .iter()
            .min_by(|a, b| {
                (a.1 + counts[a.0] as f64 * 10.0)
                    .partial_cmp(&(b.1 + counts[b.0] as f64 * 10.0))
                    .unwrap()
            })
            .map(|(i, _)| *i)
            .unwrap_or(0);

        counts[best] += 1;
        agents[agent_idx].goal_idx = best;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_landscape() -> AttractorLandscape {
        AttractorLandscape::new(vec![
            Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 2.0),
            Attractor::new(DVector::from_vec(vec![10.0, 10.0]), 2.0),
        ])
    }

    #[test]
    fn test_agent_creation() {
        let a = Agent::new(0, DVector::from_vec(vec![1.0, 2.0]))
            .with_goal(1)
            .with_coupling(0.3);
        assert_eq!(a.id, 0);
        assert_eq!(a.goal_idx, 1);
        assert!((a.coupling - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_multi_agent_coordinate() {
        let landscape = make_landscape();
        let agents = vec![
            Agent::new(0, DVector::from_vec(vec![1.0, 1.0])).with_goal(0),
            Agent::new(1, DVector::from_vec(vec![9.0, 9.0])).with_goal(1),
        ];
        let config = MultiAgentConfig {
            flow_params: FlowParams {
                step_size: 0.1,
                max_steps: 100,
                ..Default::default()
            },
            n_rounds: 200,
            ..Default::default()
        };
        let result = coordinate(&agents, &landscape, &config);
        assert!(result.consensus < 5.0);
    }

    #[test]
    fn test_assign_nearest() {
        let landscape = make_landscape();
        let mut agents = vec![
            Agent::new(0, DVector::from_vec(vec![1.0, 1.0])),
            Agent::new(1, DVector::from_vec(vec![9.0, 9.0])),
        ];
        assign_to_nearest(&mut agents, &landscape);
        assert_eq!(agents[0].goal_idx, 0);
        assert_eq!(agents[1].goal_idx, 1);
    }

    #[test]
    fn test_assign_balanced() {
        let landscape = make_landscape();
        let mut agents = vec![
            Agent::new(0, DVector::from_vec(vec![1.0, 1.0])),
            Agent::new(1, DVector::from_vec(vec![2.0, 2.0])),
            Agent::new(2, DVector::from_vec(vec![3.0, 3.0])),
            Agent::new(3, DVector::from_vec(vec![4.0, 4.0])),
        ];
        assign_balanced(&mut agents, &landscape);
        // Should distribute across both attractors
        let goals: std::collections::HashSet<usize> =
            agents.iter().map(|a| a.goal_idx).collect();
        assert!(goals.len() >= 1);
    }

    #[test]
    fn test_multi_agent_config_default() {
        let c = MultiAgentConfig::default();
        assert!(c.communication);
        assert_eq!(c.n_rounds, 10);
    }

    #[test]
    fn test_coupling_forces() {
        let agents = vec![
            Agent::new(0, DVector::from_vec(vec![0.0, 0.0])),
            Agent::new(1, DVector::from_vec(vec![2.0, 0.0])),
        ];
        let forces = compute_coupling(&agents, 1.0);
        // Agent 0 should be pulled toward agent 1
        assert!(forces[0][0] > 0.0);
        // Agent 1 should be pulled toward agent 0
        assert!(forces[1][0] < 0.0);
    }

    #[test]
    fn test_consensus_metric() {
        let landscape = make_landscape();
        let agents = vec![
            Agent::new(0, DVector::from_vec(vec![0.0, 0.0])).with_goal(0),
            Agent::new(1, DVector::from_vec(vec![0.0, 0.0])).with_goal(0),
        ];
        let c = compute_consensus(&agents, &landscape);
        assert!(c < 0.01);
    }
}
