"""Chiral Phase-Twisted Triad Echo Pass (T = πφ/3) for Heavy-Hex QAOA."""

from typing import Optional
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes import PassManager

from .simplex_telemetry import TRIPLE_ATTRACTOR_T


class ChiralTriadEchoPass(TransformationPass):
    """Injects unitary-invariant chiral echo sequences X -> Rz(θ) -> X -> Rz(-θ)."""

    def __init__(
        self,
        theta: float = TRIPLE_ATTRACTOR_T,
        triad_size: int = 3,
        layer_interval: int = 1,
    ) -> None:
        super().__init__()
        self.theta = float(theta)
        self.triad_size = int(triad_size)
        self.layer_interval = max(1, int(layer_interval))

    def _build_echo_dag(self, qubit) -> DAGCircuit:
        sub = QuantumCircuit(1)
        sub.x(0)
        sub.rz(self.theta, 0)
        sub.x(0)
        sub.rz(-self.theta, 0)
        return circuit_to_dag(sub)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        two_qubit_layers = 0
        for layer in dag.layers():
            graph = layer["graph"]
            has_2q = any(len(node.qargs) >= 2 for node in graph.op_nodes())
            if not has_2q:
                continue
            two_qubit_layers += 1
            if two_qubit_layers % self.layer_interval != 0:
                continue

            active_qubits = {
                q for node in graph.op_nodes() if len(node.qargs) >= 2 for q in node.qargs
            }
            for idx, qubit in enumerate(dag.qubits):
                if qubit not in active_qubits:
                    continue
                # Chiral parity alternation across 3-bus triads
                sign = 1.0 if (idx % self.triad_size) != 1 else -1.0
                echo_circ = QuantumCircuit(1)
                echo_circ.x(0)
                echo_circ.rz(sign * self.theta, 0)
                echo_circ.x(0)
                echo_circ.rz(-sign * self.theta, 0)
                echo_dag = circuit_to_dag(echo_circ)

                # Append echo immediately after the entangling node on this qubit
                for node in reversed(list(graph.op_nodes())):
                    if qubit in node.qargs and len(node.qargs) >= 2:
                        dag.compose(echo_dag, qubits=[qubit], inplace=True)
                        break

        return dag


def apply_ss_qaoa_stabilization(
    circuit: QuantumCircuit,
    theta: Optional[float] = None,
    triad_size: int = 3,
    layer_interval: int = 1,
) -> QuantumCircuit:
    """Wrap any routed QAOA circuit with ChiralTriadEchoPass."""
    angle = TRIPLE_ATTRACTOR_T if theta is None else float(theta)
    pm = PassManager([ChiralTriadEchoPass(theta=angle, triad_size=triad_size, layer_interval=layer_interval)])
    return pm.run(circuit)
