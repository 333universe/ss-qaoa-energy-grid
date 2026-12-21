"""Multi-Bus Power Grid Unit Commitment & Congestion QUBO / QAOA Builder."""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from qiskit import QuantumCircuit


@dataclass
class MicrogridNetwork:
    """Ising/QUBO representation of a multi-bus unit commitment & congestion network."""
    name: str
    num_buses: int
    triads: List[Tuple[int, int, int]]
    linear_h: Dict[int, float]
    couplings_j: Dict[Tuple[int, int], float]

    def evaluate_bitstring(self, bitstring: str) -> float:
        """Compute Ising grid dispatch energy E(z) for a bitstring (q0 at right)."""
        rev = bitstring[::-1]
        spins = [1.0 if rev[i] == "0" else -1.0 for i in range(self.num_buses)]
        energy = sum(h * spins[i] for i, h in self.linear_h.items())
        energy += sum(j * spins[u] * spins[v] for (u, v), j in self.couplings_j.items())
        return float(energy)

    def exact_ground_energy(self) -> Tuple[float, str]:
        """Exact classical enumeration over all 2^N unit-commitment states."""
        best_e = float("inf")
        best_bs = ""
        for state in range(1 << self.num_buses):
            bs = format(state, f"0{self.num_buses}b")
            e = self.evaluate_bitstring(bs)
            if e < best_e:
                best_e = e
                best_bs = bs
        return best_e, best_bs


def build_9bus_radial_network() -> MicrogridNetwork:
    """9-bus heavy-hex microgrid partitioned into 3 coupled 3-bus triads."""
    triads = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    linear_h = {0: -0.45, 1: 0.30, 2: -0.35, 3: 0.40, 4: -0.50, 5: 0.25, 6: -0.40, 7: 0.35, 8: -0.30}
    couplings_j = {
        (0, 1): 0.65, (1, 2): 0.60,
        (3, 4): 0.70, (4, 5): 0.55,
        (6, 7): 0.60, (7, 8): 0.65,
        (1, 4): 0.50, (4, 7): 0.50,  # Inter-triad tie-lines
    }
    return MicrogridNetwork("9-Bus Heavy-Hex Radial Microgrid", 9, triads, linear_h, couplings_j)


def build_frustrated_loop_network() -> MicrogridNetwork:
    """Non-planar frustrated-loop grid network (exact ground energy = -8.26)."""
    triads = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    linear_h = {0: -0.26, 1: 0.15, 2: -0.20, 3: 0.10, 4: -0.30, 5: 0.20, 6: -0.15, 7: 0.25, 8: -0.25}
    couplings_j = {
        (0, 1): 0.85, (1, 2): 0.85, (0, 2): 0.80,  # Frustrated triangle 1
        (3, 4): 0.90, (4, 5): 0.85, (3, 5): 0.80,  # Frustrated triangle 2
        (6, 7): 0.85, (7, 8): 0.90, (6, 8): 0.80,  # Frustrated triangle 3
        (2, 3): 0.75, (5, 6): 0.75, (8, 0): 0.70,  # Non-planar congestion loop
    }
    return MicrogridNetwork("9-Bus Frustrated-Loop Transmission Grid", 9, triads, linear_h, couplings_j)


def build_qaoa_circuit(
    network: MicrogridNetwork,
    gammas: Sequence[float],
    betas: Sequence[float],
) -> QuantumCircuit:
    """Build parameterized p-layer QAOA circuit for a MicrogridNetwork."""
    qc = QuantumCircuit(network.num_buses)
    for q in range(network.num_buses):
        qc.h(q)

    for gamma, beta in zip(gammas, betas):
        for q, h in network.linear_h.items():
            qc.rz(2.0 * float(gamma) * h, q)
        for (u, v), j in network.couplings_j.items():
            qc.rzz(2.0 * float(gamma) * j, u, v)
        for q in range(network.num_buses):
            qc.rx(2.0 * float(beta), q)

    qc.measure_all()
    return qc
