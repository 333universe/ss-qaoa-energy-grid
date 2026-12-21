"""Automated Scientific Audit & Conservation Invariant Tests for SS-QAOA."""

import json
from pathlib import Path
import unittest
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from ss_qaoa_energy import (
    SEAM_INVARIANT_O,
    TRIPLE_ATTRACTOR_T,
    apply_ss_qaoa_stabilization,
    build_9bus_radial_network,
    build_frustrated_loop_network,
    build_qaoa_circuit,
    compute_meta_lambda,
    project_triad_simplex,
)


class TestSSQAOAInvariants(unittest.TestCase):
    def test_barycentric_simplex_conservation(self) -> None:
        counts = {"000000000": 1500, "101010101": 1200, "011100010": 1396}
        triads = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
        states = [project_triad_simplex(counts, t, target_energy_ratio=0.72) for t in triads]
        for s in states:
            self.assertAlmostEqual(s.O, SEAM_INVARIANT_O, places=10)
            self.assertAlmostEqual(s.total(), 1.0000, places=10)
        meta_lambda = compute_meta_lambda(states)
        self.assertGreaterEqual(meta_lambda, 0.0)

    def test_chiral_echo_unitary_invariance_and_zero_2q_overhead(self) -> None:
        qc = QuantumCircuit(6)
        for q in range(6):
            qc.h(q)
        for i in range(5):
            qc.rzz(0.45, i, i + 1)

        stabilized = apply_ss_qaoa_stabilization(qc, theta=TRIPLE_ATTRACTOR_T)
        self.assertEqual(qc.count_ops().get("rzz", 0), stabilized.count_ops().get("rzz", 0))
        self.assertTrue(Operator(qc).equiv(Operator(stabilized)))

    def test_grid_networks_and_manifest_integrity(self) -> None:
        net9 = build_9bus_radial_network()
        e9, _ = net9.exact_ground_energy()
        self.assertLess(e9, -3.8302)

        net_frust = build_frustrated_loop_network()
        ef, _ = net_frust.exact_ground_energy()
        self.assertLess(ef, -6.16)

        qaoa_circ = build_qaoa_circuit(net9, [0.4, 0.7], [0.5, 0.3])
        self.assertEqual(qaoa_circ.num_qubits, 9)

        manifest_path = Path(__file__).resolve().parents[1] / "results" / "kingston_benchmark_manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(data["processor"], "ibm_kingston")
        self.assertEqual(len(data["benchmarks"]), 4)


if __name__ == "__main__":
    unittest.main()
