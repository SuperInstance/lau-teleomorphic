# lau-teleomorphic

Teleomorphic agent dynamics — goal-directed gradient flow on Wasserstein manifolds with Morse-theoretic attractor analysis.

Agents pull themselves toward attractors using gradient flow of a potential function on a Riemannian manifold. The agent's goal is a point on the manifold, the path is a geodesic in the Wasserstein metric, and the dynamics are the gradient flow of the free energy functional. Includes Lyapunov stability analysis, Morse theory for attractor classification, basin hopping for global optimization, multi-agent coordination, and teleomorphic traces (breadcrumb trails for agent swarms).

**68 tests · nalgebra + serde**

---

## What This Does

`lau-teleomorphic` provides the mathematical machinery for agents that move through state space toward goals:

- **Potential functions** define the landscape — attractors are minima.
- **Gradient flow** moves agents downhill toward attractors (JKO scheme).
- **Geodesic shooting** finds optimal paths between states.
- **Morse theory** classifies critical points (minima, maxima, saddles) and computes the Morse-Smale graph.
- **Lyapunov analysis** proves stability of attractors.
- **Basin hopping** escapes local minima via thermal fluctuations.
- **Multi-agent coordination** distributes agents across attractors with coupling.
- **Teleomorphic traces** let agents leave trails that others follow.

---

## Key Idea

**An agent's dynamics are gradient flow on a potential landscape.**

Define a potential Φ(x). The agent moves via `dx/dt = -∇Φ(x)`. Attractors are minima of Φ. The Morse index (number of negative Hessian eigenvalues) classifies each critical point. Lyapunov theory proves convergence. Basin hopping finds the global minimum. Multi-agent coordination adds coupling forces between agents on the same landscape.

This is the mathematical core: dynamical systems → Morse theory → agent coordination.

---

## Install

```toml
[dependencies]
lau-teleomorphic = { git = "https://github.com/SuperInstance/lau-teleomorphic" }
```

Requires Rust 2021 edition. Dependencies: `nalgebra`, `serde`, `serde_json`.

---

## Quick Start

### Gradient Flow to an Attractor

```rust
use lau_teleomorphic::*;
use nalgebra::DVector;

// Define a quadratic attractor at the origin
let attractor = Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 2.0)
    .with_label("origin");

// Start from a distant point
let initial = DVector::from_vec(vec![5.0, 5.0]);

// Flow toward the attractor
let result = gradient_flow(
    &initial,
    &attractor.potential(),
    &FlowParams {
        step_size: 0.1,
        max_steps: 500,
        tolerance: 1e-6,
        ..Default::default()
    },
);

println!("Converged: {} in {} steps", result.converged, result.steps);
// Converged: true in ~50 steps
```

### Multi-Attractor Landscape

```rust
let landscape = AttractorLandscape::new(vec![
    Attractor::new(DVector::from_vec(vec![0.0, 0.0]), 2.0).with_label("home"),
    Attractor::new(DVector::from_vec(vec![10.0, 10.0]), 2.0).with_label("work"),
]);

// Classify a point
let idx = landscape.classify(&DVector::from_vec(vec![1.0, 1.0]));
// idx = 0 (nearest "home")

// Flow to nearest attractor
let result = landscape.flow_to_attractor(
    &DVector::from_vec(vec![3.0, 2.0]),
    &FlowParams::default(),
);
```

### Morse Theory Analysis

```rust
// Analyze critical points of a potential
let analysis = morse::analyze(&pot, &candidate_points);
for cp in &analysis.critical_points {
    println!("{:?} at index {} (energy={:.3})", cp.point_type, cp.index, cp.energy);
}
println!("Euler characteristic: {}", analysis.euler_characteristic);
```

### Basin Hopping (Global Optimization)

```rust
let result = basin_hop(
    &initial,
    &pot,
    &FlowParams::default(),
    20,     // n_hops
    1.0,    // temperature
    42,     // seed (deterministic)
);
println!("Global minimum energy: {:.4}", result.global_energy);
```

### Multi-Agent Coordination

```rust
let mut agents = vec![
    Agent::new(0, DVector::from_vec(vec![1.0, 1.0])),
    Agent::new(1, DVector::from_vec(vec![9.0, 9.0])),
];
assign_to_nearest(&mut agents, &landscape);

let result = coordinate(&agents, &landscape, &MultiAgentConfig {
    flow_params: FlowParams { step_size: 0.1, ..Default::default() },
    n_rounds: 200,
    global_coupling: 0.5,
    communication: true,
});
println!("All converged: {}, Consensus: {:.3}", result.all_converged, result.consensus);
```

### Teleomorphic Traces

```rust
let mut field = TraceField::new(0.99, 3.0);  // decay_rate, bandwidth
field.record_trajectory(0, &trajectory, 1);  // agent_id, path, sample_rate

// Follow traces from a starting point
let path = field.follow_traces(&start, 20, 0.1, Some(&goal_potential));
```

---

## API Reference

### Core Types

| Type | Description |
|------|-------------|
| `AgentState` | Position + velocity on the manifold |
| `Potential` (trait) | Evaluate Φ, ∇Φ, ∇²Φ at a point |
| `QuadraticPotential` | Φ(x) = ½(x-c)ᵀQ(x-c) |
| `SumPotential` | Weighted sum of potentials |
| `FlowParams` | Step size, max steps, tolerance, thermal noise ℏ |
| `FlowResult` | Final state, trajectory, potential values, convergence |
| `gradient_flow()` | Steepest descent in Wasserstein metric |

### Attractor Module

| Type/Function | Description |
|---------------|-------------|
| `Attractor` | Center, strength, basin radius, label |
| `AttractorLandscape` | Collection of attractors with nearest/basin/classify queries |
| `combined_potential()` | Softmin over attractor potentials |
| `flow_to_attractor()` | Flow a state to its nearest attractor |

### Geodesic Module

| Type/Function | Description |
|---------------|-------------|
| `Geodesic` | Path between two points with interpolation |
| `Geodesic::linear()` | Straight-line geodesic (flat space) |
| `Geodesic::shoot()` | Geodesic ODE integration (curved space) |
| `Geodesic::optimal()` | Bisect on initial velocity to hit target |
| `energy()` | Geodesic energy ∫|ẋ|² dt |

### Lyapunov Module

| Type/Function | Description |
|---------------|-------------|
| `LyapunovFunction` | V(s) = ½‖s-c‖², decreases along trajectories |
| `analyze_stability()` | Eigenvalues of Hessian → Lyapunov exponents |
| `verify_stability()` | Perturb and check all trajectories converge |

### Morse Module

| Type/Function | Description |
|---------------|-------------|
| `CriticalPoint` | Location, Morse index, energy, eigenvalues, type |
| `CriticalPointType` | Minimum (index=0), Maximum (index=dim), Saddle |
| `MorseAnalysis` | Critical points, Morse polynomial, Euler characteristic |
| `find_critical_points()` | Gradient descent from multiple starts |
| `MorseSmaleGraph` | Edges between critical points with barrier heights |

### Basin Hopping Module

| Type/Function | Description |
|---------------|-------------|
| `basin_hop()` | Metropolis sampling + gradient flow |
| `find_local_minima()` | Sample region + flow each to local minimum |
| `barrier_height()` | Max energy along linear path between minima |

### Multi-Agent Module

| Type/Function | Description |
|---------------|-------------|
| `Agent` | State, goal attractor index, coupling strength |
| `MultiAgentConfig` | Flow params, coupling, communication, rounds |
| `coordinate()` | Run multi-agent dynamics with coupling forces |
| `assign_to_nearest()` | Assign each agent to nearest attractor |
| `assign_balanced()` | Distribute agents evenly across attractors |

### Teleomorphic Trace Module

| Type/Function | Description |
|---------------|-------------|
| `Trace` | Breadcrumb trail with decaying strengths |
| `TraceField` | Collection of traces with attraction computation |
| `follow_traces()` | Follow trail + optional goal potential |

---

## How It Works

### Gradient Flow (JKO Scheme)

The core loop implements steepest descent with an optional Riemannian metric:

```
x_{n+1} = x_n - α G⁻¹ ∇Φ(x_n) + noise(ℏ)

where:
  α = step_size
  G = metric tensor (identity if None)
  ℏ = thermal fluctuation parameter
```

Convergence is checked by `‖G⁻¹∇Φ(x)‖ < tolerance`.

### Potential Functions

The `Potential` trait requires `evaluate` and `gradient`. Hessian defaults to finite differences but can be overridden (e.g., `QuadraticPotential` returns the constant precision matrix).

### Attractor Basins

Each attractor has a quadratic approximation: Φ(x) ≈ ½·strength·‖x-center‖². Basin membership is checked by distance to center < basin_radius. The landscape combines attractors using a softmin: `Φ_combined(x) ≈ -1/β · ln(Σ exp(-β·Φ_i(x)))`.

### Morse Theory

Critical points are found by gradient descent from candidate locations. The Hessian eigenvalues determine the Morse index: count of negative eigenvalues. Index 0 = minimum (attractor), index = dim = maximum (repeller), otherwise saddle. The Morse polynomial is `M(t) = Σ n_k · t^k` where n_k is the count of index-k critical points. The Euler characteristic is `χ = Σ (-1)^k · n_k`.

### Basin Hopping

Uses Metropolis criterion: accept uphill moves with probability `exp(-ΔE/T)`. Temperature controls exploration vs exploitation. Deterministic RNG (xorshift64) ensures reproducibility.

### Geodesic Shooting

Solves the geodesic ODE: `ẍ + Γ(x)(ẋ,ẋ) = 0`, where Christoffel symbols are approximated from the potential Hessian. The `optimal()` method uses bisection on initial velocity to hit the target.

---

## The Math

### Gradient Flow as Wasserstein Gradient

The JKO (Jordan–Kinderlehrer–Otto) scheme discretizes the Wasserstein gradient flow:

```
x_{n+1} = argmin_y { Φ(y)/2 + W₂²(x_n, y) / (2α) }
```

In the quadratic case, this reduces to the explicit Euler step `x_{n+1} = x_n - α·∇Φ(x_n)`.

### Morse Theory

For a potential Φ on an n-dimensional manifold:

- **Critical points**: ∇Φ = 0
- **Morse index**: number of negative eigenvalues of Hessian ∇²Φ
- **Morse inequalities**: The Morse polynomial M(t) bounds the Betti numbers
- **Euler characteristic**: χ = Σ(-1)^k · μ_k where μ_k = number of index-k critical points

### Lyapunov Stability

A Lyapunov function V satisfies:
1. V(x*) = 0 at the equilibrium x*
2. V(x) > 0 for x ≠ x*
3. dV/dt < 0 along trajectories

For gradient flow, Φ itself is a Lyapunov function since dΦ/dt = -‖∇Φ‖² ≤ 0.

### Teleomorphic Traces

Agent i leaves a trace `{(p_j, s_j)}` where p_j are positions and s_j are decaying strengths. The attraction force on a state x is a kernel-weighted average:

```
F(x) = Σ_j s_j · (p_j - x) · K(p_j - x, σ)

where K(d, σ) = exp(-‖d‖² / (2σ²))
```

---

## License

MIT
