"""Topology-Guided Seam-Stabilized QAOA (SS-QAOA) for Power Grid Optimization."""

from .simplex_telemetry import (
    SEAM_INVARIANT_O,
    GOLDEN_RATIO_PHI,
    TRIPLE_ATTRACTOR_T,
    SimplexState,
    project_triad_simplex,
    compute_meta_lambda,
)
from .chiral_echo_pass import ChiralTriadEchoPass, apply_ss_qaoa_stabilization
from .grid_qubo import (
    MicrogridNetwork,
    build_9bus_radial_network,
    build_frustrated_loop_network,
    build_qaoa_circuit,
)

__all__ = [
    "SEAM_INVARIANT_O",
    "GOLDEN_RATIO_PHI",
    "TRIPLE_ATTRACTOR_T",
    "SimplexState",
    "project_triad_simplex",
    "compute_meta_lambda",
    "ChiralTriadEchoPass",
    "apply_ss_qaoa_stabilization",
    "MicrogridNetwork",
    "build_9bus_radial_network",
    "build_frustrated_loop_network",
    "build_qaoa_circuit",
]
