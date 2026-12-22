"""
End-to-End IEEE 57-Bus & 118-Bus Benchmark:
SS-QAOA (Meta-λ Adaptive Chiral Echoes) vs. Fortet-Linearized HiGHS MILP & Greedy Search
Repository: 333universe/ss-qaoa-energy-grid (Phase 2a)
NSF Quantum+X Grand Research Challenge — Track A (Energy, #23779)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ss_qaoa_energy.adaptive_echo_router import AdaptiveEchoRouter
from ss_qaoa_energy.closed_loop_optimizer import ClosedLoopSSQAOAOptimizer
from ss_qaoa_energy.ieee_partitioner import HeavyHexTriadPartitioner, PartitionedGrid


@dataclass
class MILPBenchmarkResult:
    """Output metrics from Fortet-linearized HiGHS MILP solver."""
    grid_name: str
    num_binary_vars: int
    num_fortet_aux_vars: int
    num_constraints: int
    objective_value: float
    mip_gap: float
    status: int
    message: str
    build_time_s: float
    solve_time_s: float
    total_wall_time_s: float
    solution_bitstring: str


@dataclass
class EndToEndComparisonRow:
    """Unified Phase 2a benchmark comparison row for NSF reporting."""
    grid_name: str
    num_buses: int
    num_triads: int
    bridging_tie_lines: int
    milp_energy: float
    milp_mip_gap: float
    milp_wall_time_s: float
    greedy_energy: float
    greedy_wall_time_s: float
    ss_qaoa_best_energy: float
    ss_qaoa_mean_energy: float
    ss_qaoa_optimality_gap_pct: float
    ss_qaoa_partition_time_s: float
    ss_qaoa_compile_time_s: float
    ss_qaoa_exec_time_s: float
    ss_qaoa_total_wall_time_s: float
    ss_qaoa_final_meta_lambda: float
    ss_qaoa_total_shots: int


def solve_fortet_milp_highs(
    grid: PartitionedGrid,
    time_limit_s: float = 60.0,
    mip_rel_gap: float = 1e-4,
) -> MILPBenchmarkResult:
    """
    Exact Fortet linearization of E(x) = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j
    solved via HiGHS MILP:
        y_ij <= x_i
        y_ij <= x_j
        y_ij >= x_i + x_j - 1
        x_i in {0, 1}, y_ij in [0, 1]
    """
    t0 = time.perf_counter()
    Q = grid.qubo_matrix
    n = Q.shape[0]

    # Symmetrize off-diagonal quadratic weights: q_pair = Q[i, j] + Q[j, i]
    pairs: List[Tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            q_pair = float(Q[i, j] + Q[j, i])
            if abs(q_pair) > 1e-12:
                pairs.append((i, j, q_pair))

    m = len(pairs)
    total_vars = n + m

    # Objective vector c: linear Q_ii on x_i, quadratic q_pair on y_ij
    c = np.zeros(total_vars, dtype=np.float64)
    for i in range(n):
        c[i] = float(Q[i, i])
    for idx, (_, _, q_pair) in enumerate(pairs):
        c[n + idx] = q_pair

    # Integrality: 1 for x_i (binary), 0 for y_ij (continuous in [0, 1], automatically integral at vertices)
    integrality = np.zeros(total_vars, dtype=np.int32)
    integrality[:n] = 1

    lb = np.zeros(total_vars, dtype=np.float64)
    ub = np.ones(total_vars, dtype=np.float64)
    bounds = Bounds(lb=lb, ub=ub)

    # 3 Fortet constraints per quadratic pair
    num_constraints = 3 * m
    A = lil_matrix((num_constraints, total_vars), dtype=np.float64)
    con_lb = np.full(num_constraints, -np.inf, dtype=np.float64)
    con_ub = np.zeros(num_constraints, dtype=np.float64)

    for idx, (i, j, _) in enumerate(pairs):
        y_col = n + idx
        r0 = 3 * idx
        r1 = r0 + 1
        r2 = r0 + 2

        # 1) y_ij - x_i <= 0
        A[r0, y_col] = 1.0
        A[r0, i] = -1.0
        con_ub[r0] = 0.0

        # 2) y_ij - x_j <= 0
        A[r1, y_col] = 1.0
        A[r1, j] = -1.0
        con_ub[r1] = 0.0

        # 3) y_ij - x_i - x_j >= -1  <=>  -y_ij + x_i + x_j <= 1
        A[r2, y_col] = -1.0
        A[r2, i] = 1.0
        A[r2, j] = 1.0
        con_ub[r2] = 1.0

    constraint = LinearConstraint(A.tocsc(), lb=con_lb, ub=con_ub)
    build_time_s = time.perf_counter() - t0

    t_solve0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraint,
        options={"time_limit": time_limit_s, "mip_rel_gap": mip_rel_gap},
    )
    solve_time_s = time.perf_counter() - t_solve0
    total_wall_s = time.perf_counter() - t0

    if res.x is not None:
        x_sol = np.rint(res.x[:n]).astype(int)
        # Recompute exact QUBO energy directly from binary vector
        exact_obj = float(x_sol @ Q @ x_sol)
        bitstring = "".join(str(b) for b in x_sol)
    else:
        exact_obj = float("inf")
        bitstring = "0" * n

    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)

    return MILPBenchmarkResult(
        grid_name=grid.name,
        num_binary_vars=n,
        num_fortet_aux_vars=m,
        num_constraints=num_constraints,
        objective_value=exact_obj,
        mip_gap=mip_gap,
        status=int(res.status),
        message=str(res.message),
        build_time_s=build_time_s,
        solve_time_s=solve_time_s,
        total_wall_time_s=total_wall_s,
        solution_bitstring=bitstring,
    )


def solve_greedy_local_search(
    qubo_matrix: np.ndarray,
    restarts: int = 16,
    seed: int = 23779,
) -> Tuple[float, float, str]:
    """
    Multi-start 1-flip greedy local search baseline (mirrors Phase 1 frustrated-loop
    benchmark dcfc6cd97ukc738tmoqg to expose local-minima trapping on non-planar loops).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = qubo_matrix.shape[0]
    Q_sym = 0.5 * (qubo_matrix + qubo_matrix.T)
    diag = np.diag(qubo_matrix)

    best_e = float("inf")
    best_x = np.zeros(n, dtype=int)

    for _ in range(restarts):
        x = rng.integers(0, 2, size=n)
        improved = True
        while improved:
            improved = False
            for i in range(n):
                # Delta E for flipping bit i: (1 - 2 x_i) * (Q_ii + 2 sum_{j!=i} Q_sym[i,j] x_j)
                field_i = diag[i] + 2.0 * (np.dot(Q_sym[i], x) - Q_sym[i, i] * x[i])
                delta_e = (1 - 2 * x[i]) * field_i
                if delta_e < -1e-9:
                    x[i] = 1 - x[i]
                    improved = True

        energy = float(x @ qubo_matrix @ x)
        if energy < best_e:
            best_e = energy
            best_x = x.copy()

    wall_s = time.perf_counter() - t0
    return best_e, wall_s, "".join(str(b) for b in best_x)


def make_mps_sampler(noise_depolarizing_2q: float = 0.004, seed: int = 23779):
    """
    Constructs a Qiskit Aer Matrix Product State (MPS) simulator callable supporting
    57- to 118-qubit circuits with realistic Heron-class 2Q depolarizing noise.
    Swap this callable with IBM Runtime SamplerV2(mode=backend) for live QPU runs.
    """
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    noise_model = NoiseModel()
    if noise_depolarizing_2q > 0.0:
        err_2q = depolarizing_error(noise_depolarizing_2q, 2)
        noise_model.add_all_qubit_quantum_error(err_2q, ["cz", "rzz", "cx", "ecr"])

    sim = AerSimulator(
        method="matrix_product_state",
        noise_model=noise_model if noise_depolarizing_2q > 0.0 else None,
        seed_simulator=seed,
    )

    def sampler_fn(qc: QuantumCircuit, shots: int) -> Dict[str, int]:
        job = sim.run(qc, shots=shots)
        return job.result().get_counts()

    return sampler_fn


def run_end_to_end_benchmark(
    bus_sizes: Tuple[int, ...] = (57, 118),
    p_layers: int = 2,
    spsa_maxiter: int = 12,
    shots: int = 1024,
    milp_time_limit_s: float = 60.0,
    noise_2q: float = 0.003,
    output_json: str = "results/phase2a_ieee_milp_benchmark.json",
) -> List[EndToEndComparisonRow]:
    """
    Runs full Phase 2a benchmark across IEEE 57-bus and 118-bus topologies,
    comparing Fortet-linearized HiGHS MILP, Greedy Local Search, and SS-QAOA.
    """
    partitioner = HeavyHexTriadPartitioner(seed=23779)
    sampler_fn = make_mps_sampler(noise_depolarizing_2q=noise_2q, seed=23779)
    rows: List[EndToEndComparisonRow] = []

    for num_buses in bus_sizes:
        print(f"\n=== Benchmarking IEEE {num_buses}-Bus Transmission Grid ===")

        # 1. Graph Partitioning & QUBO Construction
        t_part0 = time.perf_counter()
        grid = partitioner.decompose(num_buses=num_buses)
        partition_time_s = time.perf_counter() - t_part0
        print(
            f"[Partitioner] {len(grid.triads)} triads, "
            f"{len(grid.bridging_tie_lines)} bridging tie-lines in {partition_time_s*1000:.2f} ms"
        )

        # 2. Fortet-Linearized HiGHS MILP Baseline
        milp_res = solve_fortet_milp_highs(grid=grid, time_limit_s=milp_time_limit_s)
        print(
            f"[HiGHS MILP]  Energy = {milp_res.objective_value:.4f} | "
            f"Gap = {milp_res.mip_gap*100:.3f}% | Wall = {milp_res.total_wall_time_s:.3f} s"
        )

        # 3. Greedy Local Search Baseline
        greedy_e, greedy_s, _ = solve_greedy_local_search(grid.qubo_matrix)
        print(f"[Greedy LS]   Energy = {greedy_e:.4f} | Wall = {greedy_s*1000:.2f} ms")

        # 4. Closed-Loop SS-QAOA (Adaptive Chiral Echoes + Meta-λ SPSA)
        router = AdaptiveEchoRouter()
        optimizer = ClosedLoopSSQAOAOptimizer(
            router=router,
            sampler_fn=sampler_fn,
            shots=shots,
            cvar_alpha=0.25,
            meta_lambda_weight=0.35,
        )
        qaoa_res = optimizer.optimize_spsa(
            grid=grid,
            p_layers=p_layers,
            maxiter=spsa_maxiter,
        )

        total_qaoa_wall_s = partition_time_s + qaoa_res.total_wall_time_s
        denom = max(1e-9, abs(milp_res.objective_value))
        opt_gap_pct = max(0.0, ((qaoa_res.best_energy - milp_res.objective_value) / denom) * 100.0)

        print(
            f"[SS-QAOA]     Best = {qaoa_res.best_energy:.4f} (Gap vs MILP: {opt_gap_pct:.2f}%) | "
            f"Meta-λ = {qaoa_res.final_meta_lambda:.4f} | "
            f"Total Wall = {total_qaoa_wall_s:.3f} s "
            f"(Compile: {qaoa_res.total_compile_time_s:.3f} s, Exec: {qaoa_res.total_execution_time_s:.3f} s)"
        )

        rows.append(
            EndToEndComparisonRow(
                grid_name=grid.name,
                num_buses=num_buses,
                num_triads=len(grid.triads),
                bridging_tie_lines=len(grid.bridging_tie_lines),
                milp_energy=milp_res.objective_value,
                milp_mip_gap=milp_res.mip_gap,
                milp_wall_time_s=milp_res.total_wall_time_s,
                greedy_energy=greedy_e,
                greedy_wall_time_s=greedy_s,
                ss_qaoa_best_energy=qaoa_res.best_energy,
                ss_qaoa_mean_energy=qaoa_res.final_mean_energy,
                ss_qaoa_optimality_gap_pct=opt_gap_pct,
                ss_qaoa_partition_time_s=partition_time_s,
                ss_qaoa_compile_time_s=qaoa_res.total_compile_time_s,
                ss_qaoa_exec_time_s=qaoa_res.total_execution_time_s,
                ss_qaoa_total_wall_time_s=total_qaoa_wall_s,
                ss_qaoa_final_meta_lambda=qaoa_res.final_meta_lambda,
                ss_qaoa_total_shots=qaoa_res.total_shots,
            )
        )

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in rows], f, indent=2)
    print(f"\nSaved Phase 2a benchmark report to {out_path}")

    return rows


if __name__ == "__main__":
    run_end_to_end_benchmark()
