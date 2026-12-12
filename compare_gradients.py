import argparse

import pennylane as qml
import torch

from models.quantum import BasicEntanglerLayer


def compare_gradients(n_qubits=3, n_layers=2, batch_size=2):
    if n_qubits < 1:
        raise ValueError("n_qubits must be at least 1")
    if n_layers < 1:
        raise ValueError("n_layers must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    torch.manual_seed(0)
    torch_layer = BasicEntanglerLayer(n_qubits, n_layers).double()
    x_base = torch.randn(batch_size, n_qubits, dtype=torch.float64)
    probe = torch.randn(batch_size, n_qubits, dtype=torch.float64)

    x_torch = x_base.clone().requires_grad_()
    output_torch = torch_layer(x_torch)
    loss_torch = (output_torch * probe).sum()
    grad_x_torch, grad_weights_torch = torch.autograd.grad(
        loss_torch, (x_torch, torch_layer.weights)
    )

    device = qml.device("default.qubit", wires=n_qubits)

    if n_qubits == 1:
        cnot_pairs = []
    elif n_qubits == 2:
        cnot_pairs = [(0, 1)]
    else:
        cnot_pairs = [(wire, (wire + 1) % n_qubits) for wire in range(n_qubits)]

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def pennylane_circuit(x, weights):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")

        for layer in range(n_layers):
            for wire in range(n_qubits):
                qml.RX(weights[layer, wire], wires=wire)
            for control, target in cnot_pairs:
                qml.CNOT(wires=[control, target])

        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits))

    x_pennylane = x_base.clone().requires_grad_()
    weights_pennylane = torch_layer.weights.detach().clone().requires_grad_()
    output_pennylane = torch.stack(
        [
            torch.stack(pennylane_circuit(sample, weights_pennylane))
            for sample in x_pennylane
        ]
    )
    loss_pennylane = (output_pennylane * probe).sum()
    grad_x_pennylane, grad_weights_pennylane = torch.autograd.grad(
        loss_pennylane, (x_pennylane, weights_pennylane)
    )

    comparisons = (
        ("outputs", output_torch, output_pennylane),
        ("input gradients", grad_x_torch, grad_x_pennylane),
        ("weight gradients", grad_weights_torch, grad_weights_pennylane),
    )
    for name, actual, reference in comparisons:
        difference = (actual - reference).abs().max().item()
        print(f"max {name} difference: {difference:.3e}")
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-7)

    print("Torch and PennyLane outputs and gradients match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare the Torch and PennyLane quantum-layer gradients."
    )
    parser.add_argument("--n-qubits", type=int, default=3)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    compare_gradients(args.n_qubits, args.n_layers, args.batch_size)
