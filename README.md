# SS-QAOA: Topology-Guided Seam-Stabilized QAOA for Power Grid Optimization

**NSF Quantum+X Grand Research Challenge — Track A (Energy)**  
**Principal Investigator:** Robert Burks (Independent Researcher)

## Overview
**Seam-Stabilized QAOA (SS-QAOA)** is a topology-guided hybrid quantum-classical optimization algorithm built for multi-bus power grid unit commitment and non-planar transmission congestion. By partitioning power networks into 3-bus microgrid triads mapped onto heavy-hex superconducting hardware, SS-QAOA couples two mathematical mechanisms:

1. **Conserved 3+1 Barycentric Simplex & Tier 2 Meta-Topology:** Maps bitstring parity and energy statistics across coupled 3-bus triads onto a scale-invariant simplex (`E + B + C + O = 1.0000`, with structural Seam invariant `O = 0.0001`), tracking cross-triad divergence (`Meta-λ`) from sparse shots without state tomography.
2. **Chiral Phase-Twisted Triad Echoes (`T = πφ/3`):** Injects post-routing chiral echo sequences (`X → Rz(θ) → X → Rz(−θ)`) parameterized by the irrational Triple Attractor constant `T = πφ/3 ≈ 1.6933 rad` (`φ = (1 + √5) / 2`) between entangling cost-mixer layers, adding zero two-qubit gates and zero extra shots.

## Live 156-Qubit Hardware Validation (`ibm_kingston` Heron r2)
All hardware benchmarks were executed on `ibm_kingston` (4,096 shots per circuit) against exact enumeration, greedy local search, unstabilized QAOA, and basis-native XY4 Dynamical Decoupling:

* **9-Bus Heavy-Hex Microgrid QAOA (`dcfcatdorb1c738v1m90`):** Achieved **0.6709** approximation ratio (vs. `0.6629` XY4 DD and `0.6703` Raw QAOA) and **-3.8302** mean energy with **1,297 total gates** (63.0% fewer than XY4 DD's 3,510 gates), **0 added `cz` gates**, **15.7% lower `Meta-λ` divergence**, and **2.37x faster compilation** (`114.1 ms` vs. `270.4 ms`).
* **Frustrated-Loop Grid vs. Classical Heuristic (`dcfc6cd97ukc738tmoqg`):** Sampled the exact global optimum (**-8.26**) on non-planar congested loops where greedy local search stalled at **-6.16** (`0.9003` ratio), using **79% fewer total gates** than XY4 DD (`1,300` vs. `6,780`).
* **15-Qubit Chiral Phase Mechanism Ablation (`dcfcgg197ukc738tn44g`):** Confirmed non-zero chiral twists (`θ = π/2` and `θ = πφ/3`) cut inter-triad `Meta-λ` divergence by **57.3%–60.0%** and lifted mean W-triad fidelity by **+4.91% to +5.65%**, whereas zero-angle echoes (`θ = 0`) yielded `+0.87%`.
* **21-Qubit Corner-to-Corner Mirror Scaling (`dcfeafgm0k8s738nn77g`):** Outperformed both Raw QAOA and XY4 DD across mirror depths `d ∈ {4, 8, 12}` (`80` to `240` `cz` gates), delivering **+18.02% exact 21Q recovery over XY4 DD** at `d=8` (`0.4622` vs. `0.3916`) with **52.2% lower `Meta-λ` divergence** and **12.1x faster compilation** at `d=12`.

## Quickstart & Verification
```bash
pip install -e .
python -m unittest discover -s tests -v
