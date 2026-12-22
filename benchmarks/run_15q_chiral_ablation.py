"""15-Qubit (5-Triad) Chiral Phase Mechanism Ablation (Job dcfcgg197ukc738tn44g)."""

import math
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

from ss_qaoa_energy import (
    TRIPLE_ATTRACTOR_T,
    apply_ss_qaoa_stabilization,
    compute_meta_lambda,
    project_triad_simplex,
)

def build_15q_w_triad_circuit(steps: int = 6) -> QuantumCircuit:
    """Build a 15-qubit (5-triad) entangled W-state benchmark circuit."""
    triads = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14)]
    qc = QuantumCircuit(15)
    for a, b, c in triads:
        qc.ry(2.0 * math.acos(1.0 / math.sqrt(3.0)), a)
        qc.ch(a, b)
        qc.cx(b, c)
        qc.cx(a, b)
        qc.x(a)

    for _ in range(steps):
        for a, b, c in triads:
            qc.rzz(0.25, a, b)
            qc.rzz(0.25, b, c)
        for u, v in [(2, 3), (5, 6), (8, 9), (11, 12)]:
            qc.rzz(0.15, u, v)

    qc.measure_all()
    return qc

def main() -> None:
    triads = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14)]
    base_qc = build_15q_w_triad_circuit(steps=6)
    sampler = StatevectorSampler(seed=42)

    configs = [
        ("Unmitigated", base_qc),
        ("Zero-Angle Echo (θ=0)", apply_ss_qaoa_stabilization(base_qc, theta=0.0)),
        ("Chiral Twist (θ=π/2)", apply_ss_qaoa_stabilization(base_qc, theta=math.pi / 2.0)),
        ("Triple Attractor (T=πφ/3)", apply_ss_qaoa_stabilization(base_qc, theta=TRIPLE_ATTRACTOR_T)),
    ]

    print("=== 15-Qubit (5-Triad) Chiral Phase Ablation ===")
    for label, circ in configs:
        counts = sampler.run([circ], shots=4096).result()[0].data.meas.get_counts()
        states = [project_triad_simplex(counts, t, target_energy_ratio=0.80) for t in triads]
        meta_lambda = compute_meta_lambda(states)
        print(f"{label:28s} | gates={circ.size():4d} | Meta-λ={meta_lambda:.5f}")

if __name__ == "__main__":
    main()
