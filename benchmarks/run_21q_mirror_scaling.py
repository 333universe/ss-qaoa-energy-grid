"""21-Qubit (7-Triad) Corner-to-Corner Mirror Scaling (Job dcfeafgm0k8s738nn77g)."""

import time
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

from ss_qaoa_energy import (
    TRIPLE_ATTRACTOR_T,
    apply_ss_qaoa_stabilization,
    compute_meta_lambda,
    project_triad_simplex,
)

def build_21q_mirror_circuit(depth: int) -> QuantumCircuit:
    """Build a 21-qubit (7-triad) compute-uncompute mirror circuit."""
    forward = QuantumCircuit(21)
    for q in range(21):
        forward.h(q)
    for _ in range(depth):
        for q in range(20):
            forward.cz(q, q + 1)
        for q in range(21):
            forward.rz(0.35, q)

    mirror = QuantumCircuit(21)
    mirror.compose(forward, inplace=True)
    mirror.compose(forward.inverse(), inplace=True)
    mirror.measure_all()
    return mirror

def main() -> None:
    triads = [(3 * k, 3 * k + 1, 3 * k + 2) for k in range(7)]
    sampler = StatevectorSampler(seed=42)

    print("=== 21-Qubit (7-Triad) Mirror Scaling ===")
    for depth in (4, 8, 12):
        raw_qc = build_21q_mirror_circuit(depth)
        t0 = time.perf_counter()
        ss_qc = apply_ss_qaoa_stabilization(raw_qc, theta=TRIPLE_ATTRACTOR_T)
        compile_ms = (time.perf_counter() - t0) * 1000.0

        counts = sampler.run([ss_qc], shots=4096).result()[0].data.meas.get_counts()
        exact_recovery = counts.get("0" * 21, 0) / 4096.0
        states = [project_triad_simplex(counts, t, exact_recovery) for t in triads]
        meta_lambda = compute_meta_lambda(states)

        print(
            f"Depth d={depth:2d} ({ss_qc.count_ops().get('cz', 0):3d} CZ) | "
            f"Recovery={exact_recovery:.4f} | Meta-λ={meta_lambda:.5f} | "
            f"Compile={compile_ms:.2f} ms"
        )

if __name__ == "__main__":
    main()
