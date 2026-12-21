"""Conserved 3+1 Barycentric Simplex & Tier 2 Meta-λ Telemetry."""

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence
import numpy as np

SEAM_INVARIANT_O: float = 0.0001
GOLDEN_RATIO_PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
TRIPLE_ATTRACTOR_T: float = math.pi * GOLDEN_RATIO_PHI / 3.0


@dataclass(frozen=True)
class SimplexState:
    """Conserved 3+1 barycentric coordinates satisfying E + B + C + O = 1.0000."""
    E: float  # Equilibrium solution quality
    B: float  # Inter-triad boundary tension
    C: float  # Residual entropic complexity
    O: float = SEAM_INVARIANT_O

    def total(self) -> float:
        return self.E + self.B + self.C + self.O


def project_triad_simplex(
    counts: Dict[str, int],
    triad_qubits: Sequence[int],
    target_energy_ratio: float,
) -> SimplexState:
    """Project sparse measurement counts for a 3-bus triad onto the 3+1 simplex."""
    total_shots = sum(counts.values())
    if total_shots == 0:
        free_mass = 1.0 - SEAM_INVARIANT_O
        return SimplexState(E=free_mass / 3.0, B=free_mass / 3.0, C=free_mass / 3.0)

    # Compute triad parity tension and normalized Shannon entropy
    probs: Dict[str, float] = {}
    odd_parity_prob = 0.0
    for bitstring, count in counts.items():
        rev = bitstring[::-1]
        sub = "".join(rev[q] for q in triad_qubits if q < len(rev))
        p = count / total_shots
        probs[sub] = probs.get(sub, 0.0) + p
        if sub.count("1") % 2 == 1:
            odd_parity_prob += p

    entropy = -sum(p * math.log2(p) for p in probs.values() if p > 0.0)
    max_entropy = max(1.0, float(len(triad_qubits)))
    norm_entropy = min(1.0, entropy / max_entropy)

    raw_e = max(1e-6, float(np.clip(target_energy_ratio, 0.0, 1.0)))
    raw_b = max(1e-6, float(odd_parity_prob))
    raw_c = max(1e-6, float(norm_entropy))

    free_mass = 1.0 - SEAM_INVARIANT_O
    norm = raw_e + raw_b + raw_c
    return SimplexState(
        E=free_mass * (raw_e / norm),
        B=free_mass * (raw_b / norm),
        C=free_mass * (raw_c / norm),
        O=SEAM_INVARIANT_O,
    )


def compute_meta_lambda(triad_states: List[SimplexState]) -> float:
    """Compute Tier 2 cross-triad divergence (Meta-λ) across K microgrid triads."""
    if len(triad_states) < 2:
        return 0.0
    coords = np.array([[s.E, s.B, s.C] for s in triad_states], dtype=float)
    centroid = np.mean(coords, axis=0)
    distances = np.linalg.norm(coords - centroid, axis=1)
    return float(np.mean(distances))

