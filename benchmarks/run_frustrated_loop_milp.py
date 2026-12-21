"""Frustrated-Loop Grid Benchmark: Exact vs. Greedy vs. HiGHS MILP vs. SS-QAOA."""

import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from qiskit_aer import AerSimulator

from ss_qaoa_energy import (
    apply_ss_qaoa_stabilization,
    build_frustrated_loop_network,
    build_qaoa_circuit,
)


def solve_greedy_local_search(network) -> tuple[float, str, float]:
    """Single-pass greedy bit-flip local search starting from all-zeros dispatch."""
    t0 = time.perf_counter()
    bits = [0] * network.num_buses
    improved = True
    while improved:
        improved = False
        cur_bs = "".join(str(b) for b in reversed(bits))
        cur_e = network.evaluate_bitstring(cur_bs)
        for i in range(network.num_buses):
            bits[i] ^= 1
            cand_bs = "".join(str(b) for b in reversed(bits))
            cand_e = network.evaluate_bitstring(cand_bs)
            if cand_e < cur_e - 1e-12:
                cur_e = cand_e
                improved = True
            else:
                bits[i] ^= 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    final_bs = "".join(str(b) for b in reversed(bits))
    return network.evaluate_bitstring(final_bs), final_bs, dt_ms


def solve_highs_milp(network) -> tuple[float, str, float]:
    """Exact Fortet-linearized Mixed-Integer Linear Program solved via HiGHS."""
    t0 = time.perf_counter()
    n = network.num_buses
    edges = list(network.couplings_j.keys())
    m = len(edges)

    # Binary variables x_i in {0, 1} where spin s_i = 1 - 2*x_i, plus McCormick products y_uv = x_u * x_v
    # s_u * s_v = 1 - 2*x_u - 2*x_v + 4*y_uv
    c = np.zeros(n + m)
    const_offset = 0.0
    for i, h in network.linear_h.items():
        const_offset += h
        c[i] += -2.0 * h
    for idx, (u, v) in enumerate(edges):
        j = network.couplings_j[(u, v)]
        const_offset += j
        c[u] += -2.0 * j
        c[v] += -2.0 * j
        c[n + idx] += 4.0 * j

    rows = []
    lb = []
    ub = []
    for idx, (u, v) in enumerate(edges):
        # y_uv - x_u <= 0
        r1 = np.zeros(n + m)
        r1[n + idx] = 1.0
        r1[u] = -1.0
        rows.append(r1); lb.append(-np.inf); ub.append(0.0)
        # y_uv - x_v <= 0
        r2 = np.zeros(n + m)
        r2[n + idx] = 1.0
        r2[v] = -1.0
        rows.append(r2); lb.append(-np.inf); ub.append(0.0)
        # y_uv - x_u - x_v >= -1
        r3 = np.zeros(n + m)
        r3[n + idx] = 1.0
        r3[u] = -1.0
        r3[v] = -1.0
        rows.append(r3); lb.append(-1.0); ub.append(np.inf)

    res = milp(
        c=c,
        integrality=np.ones(n + m),
        bounds=Bounds(np.zeros(n + m), np.ones(n + m)),
        constraints=LinearConstraint(np.array(rows), lb, ub),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    x_sol = np.rint(res.x[:n]).astype(int)
    bs = "".join(str(b) for b in reversed(x_sol))
    return float(res.fun + const_offset), bs, dt_ms


def main() -> None:
    net = build_frustrated_loop_network()
    exact_e, exact_bs = net.exact_ground_energy()
    greedy_e, greedy_bs, greedy_ms = solve_greedy_local_search(net)
    milp_e, milp_bs, milp_ms = solve_highs_milp(net)

    qc = build_qaoa_circuit(net, gammas=[0.42, 0.78, 1.05], betas=[0.65, 0.40, 0.22])
    ss_qc = apply_ss_qaoa_stabilization(qc)
    sim = AerSimulator()
    counts = sim.run(ss_qc, shots=4096, seed_simulator=42).result().get_counts()
    best_qaoa_bs = min(counts.keys(), key=net.evaluate_bitstring)
    best_qaoa_e = net.evaluate_bitstring(best_qaoa_bs)

    print(f"=== {net.name} ===")
    print(f"Exact Optimum       : E = {exact_e:.4f} (state {exact_bs})")
    print(f"Greedy Local Search : E = {greedy_e:.4f} (ratio {greedy_e / exact_e:.4f}, {greedy_ms:.2f} ms)")
    print(f"HiGHS Classical MILP: E = {milp_e:.4f} (ratio {milp_e / exact_e:.4f}, {milp_ms:.2f} ms)")
    print(f"SS-QAOA (4096 shots): E = {best_qaoa_e:.4f} (ratio {best_qaoa_e / exact_e:.4f}, gates={ss_qc.size()})")


if __name__ == "__main__":
    main()
