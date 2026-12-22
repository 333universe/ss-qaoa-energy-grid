"""
Adaptive Meta-λ-Guided Chiral Echo Compiler & Tie-Line Router
Repository: 333universe/ss-qaoa-energy-grid (Phase 2a)
NSF Quantum+X Grand Research Challenge — Track A (Energy, #23779)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.providers import BackendV2
from qiskit.transpiler import PassManager, TransformationPass

from ss_qaoa_energy.ieee_partitioner import MicrogridTriad, PartitionedGrid

# Triple Attractor phase constant T = π * φ / 3 ≈ 1.693297 rad
PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
TRIPLE_ATTRACTOR_T: float = math.pi * PHI / 3.0
SEAM_INVARIANT_O: float = 0.0001


@dataclass
class TriadSimplexState:
    """Conserved 3+1 barycentric simplex coordinates (E + B + C + O = 1.0000) for one triad."""
    triad_id: int
    buses: Tuple[int, ...]
    E: float  # Equilibrium (ground/target switching alignment)
    B: float  # Boundary tension (frustrated/congested tie-line shear)
    C: float  # Complexity (parity entropy across triad states)
    O: float = SEAM_INVARIANT_O
    local_lambda: float = 0.0
    in_shock: bool = False


@dataclass
class GridSimplexTelemetry:
    """Tier 2 Meta-Topology telemetry across all microgrid triads from sparse shots."""
    triad_states: List[TriadSimplexState]
    meta_lambda: float
    mean_E: float
    mean_B: float
    mean_C: float
    shocked_triad_ids: List[int]


@dataclass
class EchoCompilationReport:
    """Telemetry and gate-overhead metrics returned by AdaptiveEchoRouter."""
    compiled_circuit: QuantumCircuit
    compile_time_ms: float
    total_gates: int
    two_qubit_gates: int
    injected_chiral_echoes: int
    triad_echo_intervals: Dict[int, int]  # triad_id -> layer cadence (1=every layer, 2=every 2nd, 0=none)
    meta_lambda_snapshot: float


def compute_triad_simplex_telemetry(
    counts: Dict[str, int],
    grid: PartitionedGrid,
    reference_E: float = 1.0 / 3.0,
    shock_threshold: float = 0.12,
) -> GridSimplexTelemetry:
    """
    Projects raw Qiskit measurement bitstrings onto the conserved 3+1 simplex
    (E + B + C + O = 1.0000, O = 0.0001) per 3-bus triad and computes Tier 2
    Meta-λ cross-triad divergence without full state tomography.

    Note: Qiskit bitstrings are ordered little-endian (q_{N-1} ... q_0).
    """
    total_shots = sum(counts.values())
    if total_shots == 0:
        raise ValueError("Measurement counts dictionary is empty.")

    n_qubits = grid.graph.number_of_nodes()
    scalable_mass = 1.0 - SEAM_INVARIANT_O  # 0.9999

    triad_states: List[TriadSimplexState] = []
    shocked_ids: List[int] = []

    for triad in grid.triads:
        k = len(triad.buses)
        local_hist: Dict[Tuple[int, ...], int] = {}
        congested_violations = 0.0

        for bitstring, freq in counts.items():
            # Clean spaces if present and reverse for q_0 -> index 0
            clean_bits = bitstring.replace(" ", "")
            if len(clean_bits) < n_qubits:
                clean_bits = clean_bits.zfill(n_qubits)
            q_bits = clean_bits[::-1]

            sub_state = tuple(int(q_bits[b]) for b in triad.buses)
            local_hist[sub_state] = local_hist.get(sub_state, 0) + freq

            # Evaluate boundary tension B from frustrated internal & incident tie-lines
            for b in triad.buses:
                for nbr in grid.graph.neighbors(b):
                    edge_data = grid.graph.edges[b, nbr]
                    is_frustrated = edge_data.get("frustrated", False)
                    x_b = int(q_bits[b])
                    x_nbr = int(q_bits[nbr])
                    # Frustrated branches penalize aligned states (x_b == x_nbr)
                    if is_frustrated and x_b == x_nbr:
                        congested_violations += freq * abs(edge_data.get("weight", 1.0))

        # 1. Equilibrium E: single-excitation W-parity & low-energy switching sector
        w_sector_shots = sum(
            freq for state, freq in local_hist.items() if sum(state) == 1
        )
        raw_E = w_sector_shots / total_shots

        # 2. Boundary Tension B: normalized frustrated tie-line shear
        max_incident = max(1.0, float(len(triad.internal_edges) + triad.boundary_tie_degree) * total_shots)
        raw_B = min(1.0, congested_violations / max_incident)

        # 3. Complexity C: normalized Shannon entropy of local triad bitstrings
        max_entropy = max(1e-9, float(k) * math.log(2.0))
        entropy = 0.0
        for freq in local_hist.values():
            p = freq / total_shots
            if p > 0.0:
                entropy -= p * math.log(p)
        raw_C = min(1.0, entropy / max_entropy)

        # Project onto conserved 3+1 barycentric simplex: E + B + C = 0.9999, O = 0.0001
        norm = raw_E + raw_B + raw_C
        if norm <= 1e-12:
            E = B = C = scalable_mass / 3.0
        else:
            E = scalable_mass * (raw_E / norm)
            B = scalable_mass * (raw_B / norm)
            C = scalable_mass * (raw_C / norm)

        # Local divergence λ_k from equilibrium core
        local_lambda = math.sqrt(
            (E - reference_E) ** 2 + (B - (scalable_mass - reference_E) / 2.0) ** 2
        )
        in_shock = local_lambda > shock_threshold
        if in_shock:
            shocked_ids.append(triad.triad_id)

        triad_states.append(
            TriadSimplexState(
                triad_id=triad.triad_id,
                buses=triad.buses,
                E=E,
                B=B,
                C=C,
                O=SEAM_INVARIANT_O,
                local_lambda=local_lambda,
                in_shock=in_shock,
            )
        )

    # Tier 2 Meta-λ: cross-triad barycentric dispersion across the grid
    E_vals = np.array([s.E for s in triad_states], dtype=np.float64)
    B_vals = np.array([s.B for s in triad_states], dtype=np.float64)
    C_vals = np.array([s.C for s in triad_states], dtype=np.float64)

    meta_lambda = float(
        np.sqrt(np.var(E_vals) + np.var(B_vals) + np.var(C_vals))
    )

    return GridSimplexTelemetry(
        triad_states=triad_states,
        meta_lambda=meta_lambda,
        mean_E=float(np.mean(E_vals)),
        mean_B=float(np.mean(B_vals)),
        mean_C=float(np.mean(C_vals)),
        shocked_triad_ids=shocked_ids,
    )


class AdaptiveChiralEchoPass(TransformationPass):
    """
    Post-routing Qiskit TransformationPass that injects chiral phase-twisted
    triad echoes:
        X -> Rz(T) -> X -> Rz(-T),   T = π * φ / 3 ≈ 1.693297 rad
    on active triad qubits between entangling 2Q layers, modulated per triad
    by Meta-λ and boundary congestion cadence. Adds 0 two-qubit gates.
    """

    def __init__(
        self,
        triads: Sequence[MicrogridTriad],
        triad_echo_intervals: Dict[int, int],
        theta: float = TRIPLE_ATTRACTOR_T,
    ) -> None:
        super().__init__()
        self.triads = list(triads)
        self.triad_echo_intervals = dict(triad_echo_intervals)
        self.theta = float(theta)
        self.injected_echo_count = 0

        self.qubit_to_triad: Dict[int, int] = {}
        for t in self.triads:
            for b in t.buses:
                self.qubit_to_triad[b] = t.triad_id

    def _build_chiral_echo_subdag(self, qubit) -> DAGCircuit:
        """Constructs X -> Rz(θ) -> X -> Rz(-θ) (exact noiseless identity)."""
        sub = QuantumCircuit(1)
        sub.x(0)
        sub.rz(self.theta, 0)
        sub.x(0)
        sub.rz(-self.theta, 0)
        return circuit_to_dag(sub)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        self.injected_echo_count = 0
        two_qubit_ops = {"cz", "rzz", "cx", "ecr"}

        # Walk topological layers; inject chiral echoes immediately after active 2Q layers
        layer_idx = 0
        for layer in dag.layers():
            subdag = layer["graph"]
            active_2q_qubits = set()

            for node in subdag.op_nodes():
                if node.name in two_qubit_ops and len(node.qargs) == 2:
                    for qarg in node.qargs:
                        active_2q_qubits.add(qarg)

            if not active_2q_qubits:
                continue

            layer_idx += 1
            for qarg in active_2q_qubits:
                q_idx = dag.find_bit(qarg).index
                t_id = self.qubit_to_triad.get(q_idx)
                if t_id is None:
                    continue

                cadence = self.triad_echo_intervals.get(t_id, 0)
                if cadence > 0 and (layer_idx % cadence == 0):
                    echo_dag = self._build_chiral_echo_subdag(qarg)
                    # Insert after the 2Q node acting on qarg in this layer
                    for node in subdag.op_nodes():
                        if node.name in two_qubit_ops and qarg in node.qargs:
                            dag.substitute_node_with_dag(
                                node,
                                self._wrap_node_with_echo(dag, node, qarg),
                            )
                            self.injected_echo_count += 1
                            break

        return dag

    def _wrap_node_with_echo(
        self, parent_dag: DAGCircuit, node: DAGOpNode, target_qarg
    ) -> DAGCircuit:
        """Replaces a 2Q gate node with [original 2Q gate] + [chiral echo on target_qarg]."""
        wrapper = QuantumCircuit(2)
        q0_global = parent_dag.find_bit(node.qargs[0]).index
        target_global = parent_dag.find_bit(target_qarg).index
        local_target = 0 if q0_global == target_global else 1

        wrapper.append(node.op, [0, 1])
        wrapper.x(local_target)
        wrapper.rz(self.theta, local_target)
        wrapper.x(local_target)
        wrapper.rz(-self.theta, local_target)
        return circuit_to_dag(wrapper)


class AdaptiveEchoRouter:
    """
    Compiles parameterized SS-QAOA circuits for heavy-hex backends (ibm_kingston),
    dynamically allocating chiral echo density to congested tie-lines and high-Meta-λ
    triads while skipping low-drift equilibrium triads to save gate depth.
    """

    def __init__(
        self,
        theta: float = TRIPLE_ATTRACTOR_T,
        high_drift_threshold: float = 0.14,
        moderate_drift_threshold: float = 0.06,
        use_seam_engine_if_available: bool = False,
    ) -> None:
        self.theta = theta
        self.high_drift_threshold = high_drift_threshold
        self.moderate_drift_threshold = moderate_drift_threshold
        self.use_seam_engine_if_available = use_seam_engine_if_available

    def compute_echo_allocation(
        self,
        grid: PartitionedGrid,
        telemetry: Optional[GridSimplexTelemetry] = None,
    ) -> Dict[int, int]:
        """
        Determines per-triad chiral echo cadence:
          - cadence = 1: inject echo after every active 2Q layer (high Meta-λ / congested tie-line)
          - cadence = 2: inject echo every 2nd active 2Q layer (moderate drift)
          - cadence = 0: skip echo (equilibrium core, saves single-qubit gates)
        """
        allocation: Dict[int, int] = {}

        if telemetry is None:
            # Cold-start heuristic before first QPU/simulator shot batch:
            # Prioritize triads with frustrated internal branches or high tie-line degree
            for triad in grid.triads:
                if len(triad.congested_internal_edges) > 0 or triad.boundary_tie_degree >= 4:
                    allocation[triad.triad_id] = 1
                elif triad.boundary_tie_degree >= 2:
                    allocation[triad.triad_id] = 2
                else:
                    allocation[triad.triad_id] = 0
            return allocation

        # Closed-loop adaptive allocation driven by live (E, B, C, O) & Meta-λ telemetry
        global_boost = 1.25 if telemetry.meta_lambda > 0.10 else 1.0
        for state in telemetry.triad_states:
            triad = grid.triads[state.triad_id]
            tie_factor = 1.0 + 0.1 * triad.boundary_tie_degree
            effective_drift = state.local_lambda * global_boost * tie_factor

            if state.in_shock or effective_drift >= self.high_drift_threshold:
                allocation[state.triad_id] = 1
            elif effective_drift >= self.moderate_drift_threshold:
                allocation[state.triad_id] = 2
            else:
                allocation[state.triad_id] = 0

        return allocation

    def build_qaoa_ansatz(
        self,
        grid: PartitionedGrid,
        gammas: Sequence[float],
        betas: Sequence[float],
    ) -> QuantumCircuit:
        """
        Constructs a p-layer QAOA circuit ordered by non-overlapping active
        entangling layers so chiral echoes align cleanly with active 2Q blocks.
        """
        if len(gammas) != len(betas):
            raise ValueError("gammas and betas must have identical QAOA depth p.")

        n = grid.graph.number_of_nodes()
        qc = QuantumCircuit(n, n)
        qc.h(range(n))

        for gamma, beta in zip(gammas, betas):
            # Single-qubit Z bias terms
            for i in range(n):
                if abs(grid.ising_h[i]) > 1e-12:
                    qc.rz(2.0 * float(gamma) * float(grid.ising_h[i]), i)

            # Active entangling layers (intra-triad + bridging tie-lines)
            for layer in grid.active_entangling_layers:
                for u, v in layer:
                    j_uv = grid.ising_J.get((u, v), grid.ising_J.get((v, u), 0.0))
                    if abs(j_uv) > 1e-12:
                        qc.rzz(2.0 * float(gamma) * float(j_uv), u, v)

            # Transverse-field mixer layer
            for i in range(n):
                qc.rx(2.0 * float(beta), i)

        qc.measure(range(n), range(n))
        return qc

    def compile_adaptive_circuit(
        self,
        grid: PartitionedGrid,
        gammas: Sequence[float],
        betas: Sequence[float],
        telemetry: Optional[GridSimplexTelemetry] = None,
        backend: Optional[BackendV2] = None,
        optimization_level: int = 1,
    ) -> EchoCompilationReport:
        """
        Transpiles the QAOA circuit onto the target heavy-hex backend (or basis gates)
        and runs the post-routing AdaptiveChiralEchoPass (or SeamCoherenceStabilizerPass).
        """
        t0 = time.perf_counter()
        raw_qc = self.build_qaoa_ansatz(grid, gammas, betas)
        echo_allocation = self.compute_echo_allocation(grid, telemetry)

        # 1. Hardware routing & basis translation
        if backend is not None:
            routed_qc = transpile(
                raw_qc,
                backend=backend,
                optimization_level=optimization_level,
            )
        else:
            routed_qc = transpile(
                raw_qc,
                basis_gates=["cz", "rz", "sx", "x"],
                optimization_level=optimization_level,
            )

        # 2. Post-routing chiral echo injection (0 added 2Q gates)
        injected_count = 0
        if self.use_seam_engine_if_available:
            try:
                from topological_seam_engine import SeamCoherenceStabilizerPass

                pm = PassManager([SeamCoherenceStabilizerPass(triad_size=3, echo_interval=1)])
                final_qc = pm.run(routed_qc)
            except ImportError:
                echo_pass = AdaptiveChiralEchoPass(
                    triads=grid.triads,
                    triad_echo_intervals=echo_allocation,
                    theta=self.theta,
                )
                final_qc = PassManager([echo_pass]).run(routed_qc)
                injected_count = echo_pass.injected_echo_count
        else:
            echo_pass = AdaptiveChiralEchoPass(
                triads=grid.triads,
                triad_echo_intervals=echo_allocation,
                theta=self.theta,
            )
            final_qc = PassManager([echo_pass]).run(routed_qc)
            injected_count = echo_pass.injected_echo_count

        compile_ms = (time.perf_counter() - t0) * 1000.0
        ops = final_qc.count_ops()
        two_q = sum(ops.get(g, 0) for g in ("cz", "rzz", "cx", "ecr"))
        total_g = sum(ops.values()) - ops.get("measure", 0) - ops.get("barrier", 0)

        return EchoCompilationReport(
            compiled_circuit=final_qc,
            compile_time_ms=compile_ms,
            total_gates=total_g,
            two_qubit_gates=two_q,
            injected_chiral_echoes=injected_count,
            triad_echo_intervals=echo_allocation,
            meta_lambda_snapshot=telemetry.meta_lambda if telemetry else -1.0,
        )
