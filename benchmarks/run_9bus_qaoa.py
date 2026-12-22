"""9-Bus Heavy-Hex Microgrid QAOA Benchmark (p=3, Job dcfcatdorb1c738v1m90)."""

import time
from qiskit.primitives import StatevectorSampler
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from ss_qaoa_energy import (
    apply_ss_qaoa_stabilization,
    build_9bus_radial_network,
    build_qaoa_circuit,
    compute_meta_lambda,
    project_triad_simplex,
)

def main() -> None:
    net = build_9bus_radial_network()
    exact_e, exact_bs = net.exact_ground_energy()

    raw_qc = build_qaoa_circuit(net, gammas=[0.38, 0.72, 0.98], betas=[0.62, 0.41, 0.20])
    backend = AerSimulator()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)

    t0 = time.perf_counter()
    routed_qc = pm.run(raw_qc)
    ss_qc = apply_ss_qaoa_stabilization(routed_qc)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    sampler = StatevectorSampler(seed=42)
    counts = sampler.run([ss_qc], shots=4096).result()[0].data.meas.get_counts()

    mean_e = sum(net.evaluate_bitstring(bs) * c for bs, c in counts.items()) / 4096.0
    approx_ratio = mean_e / exact_e

    states = [project_triad_simplex(counts, triad, approx_ratio) for triad in net.triads]
    meta_lambda = compute_meta_lambda(states)

    print(f"=== {net.name} ===")
    print(f"Exact Ground Energy : {exact_e:.4f} (state {exact_bs})")
    print(f"SS-QAOA Mean Energy : {mean_e:.4f} (approx ratio {approx_ratio:.4f})")
    print(f"Total Gates / CZ    : {ss_qc.size()} / {ss_qc.count_ops().get('cz', 0)}")
    print(f"Meta-λ Divergence   : {meta_lambda:.5f} (compile {compile_ms:.2f} ms)")

if __name__ == "__main__":
    main()
