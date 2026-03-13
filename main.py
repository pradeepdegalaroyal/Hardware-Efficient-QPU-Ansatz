"""
Hardware-Efficient-QPU-Ansatz: VQE with Hardware-Aware Circuit Design
=====================================================================
Implements VQE for a molecular Hamiltonian using an ansatz that respects
the native gate set and connectivity of superconducting QPU hardware.

Author: Pradeep (QML Researcher)
"""

import pennylane as qml
from pennylane import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

N_QUBITS = 4
N_LAYERS = 3
dev = qml.device("default.qubit", wires=N_QUBITS)


# ============================================================
# Define a Molecular Hamiltonian (H2 in minimal basis)
# ============================================================
def get_h2_hamiltonian():
    """
    Simplified H2 Hamiltonian in the STO-3G basis (4 qubits).
    Using the Jordan-Wigner transformation.
    Coefficients from standard quantum chemistry references.
    """
    coeffs = [
        -0.04207897,  # Identity
         0.17771287,  # Z0
         0.17771287,  # Z1
        -0.24274281,  # Z2
        -0.24274281,  # Z3
         0.17059738,  # Z0 Z1
         0.04475014,  # Y0 X1 X2 Y3
        -0.04475014,  # Y0 Y1 X2 X3
        -0.04475014,  # X0 X1 Y2 Y3
         0.04475014,  # X0 Y1 Y2 X3
         0.12293305,  # Z0 Z2
         0.16768319,  # Z0 Z3
         0.16768319,  # Z1 Z2
         0.12293305,  # Z1 Z3
         0.17627641,  # Z2 Z3
    ]

    obs = [
        qml.Identity(0),
        qml.PauliZ(0),
        qml.PauliZ(1),
        qml.PauliZ(2),
        qml.PauliZ(3),
        qml.PauliZ(0) @ qml.PauliZ(1),
        qml.PauliY(0) @ qml.PauliX(1) @ qml.PauliX(2) @ qml.PauliY(3),
        qml.PauliY(0) @ qml.PauliY(1) @ qml.PauliX(2) @ qml.PauliX(3),
        qml.PauliX(0) @ qml.PauliX(1) @ qml.PauliY(2) @ qml.PauliY(3),
        qml.PauliX(0) @ qml.PauliY(1) @ qml.PauliY(2) @ qml.PauliX(3),
        qml.PauliZ(0) @ qml.PauliZ(2),
        qml.PauliZ(0) @ qml.PauliZ(3),
        qml.PauliZ(1) @ qml.PauliZ(2),
        qml.PauliZ(1) @ qml.PauliZ(3),
        qml.PauliZ(2) @ qml.PauliZ(3),
    ]

    return qml.Hamiltonian(coeffs, obs)


# ============================================================
# Hardware-Efficient Ansatz
# ============================================================
def hardware_efficient_ansatz(params, n_qubits=N_QUBITS, n_layers=N_LAYERS):
    """
    Hardware-efficient ansatz using only native gates:
    - Ry and Rz rotations (native on superconducting QPUs)
    - CNOT between nearest-neighbor qubits (linear chain topology)
    """
    param_idx = 0
    for layer in range(n_layers):
        # Single-qubit rotation layer: Ry followed by Rz
        for q in range(n_qubits):
            qml.RY(params[param_idx], wires=q)
            param_idx += 1
            qml.RZ(params[param_idx], wires=q)
            param_idx += 1

        # Entangling layer: nearest-neighbor CNOTs (linear topology)
        for q in range(n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

    # Final rotation layer
    for q in range(n_qubits):
        qml.RY(params[param_idx], wires=q)
        param_idx += 1
        qml.RZ(params[param_idx], wires=q)
        param_idx += 1


def count_params(n_qubits=N_QUBITS, n_layers=N_LAYERS):
    """Count total parameters in the ansatz."""
    return (n_layers + 1) * n_qubits * 2


# ============================================================
# VQE Cost Function
# ============================================================
H = get_h2_hamiltonian()

@qml.qnode(dev, diff_method="parameter-shift")
def cost_fn(params):
    """VQE cost function: <psi(params)|H|psi(params)>."""
    # Initial state: Hartree-Fock |1100>
    qml.PauliX(wires=0)
    qml.PauliX(wires=1)

    # Apply hardware-efficient ansatz
    hardware_efficient_ansatz(params)

    return qml.expval(H)


# ============================================================
# VQE Optimization
# ============================================================
def run_vqe(max_steps=150, lr=0.1):
    """Run VQE with gradient descent optimization."""
    n_params = count_params()
    params = np.random.uniform(-np.pi, np.pi, n_params, requires_grad=True)

    optimizer = qml.GradientDescentOptimizer(stepsize=lr)
    energies = []

    print(f"\n{'Step':>6}  {'Energy (Ha)':>14}  {'ΔE':>12}")
    print("-" * 40)

    for step in range(max_steps):
        params, prev_cost = optimizer.step_and_cost(cost_fn, params)
        energy = float(prev_cost)
        energies.append(energy)

        if step % 10 == 0 or step == max_steps - 1:
            delta = energies[-1] - energies[-2] if len(energies) > 1 else 0.0
            print(f"{step:6d}  {energy:14.8f}  {delta:12.8f}")

    return params, energies


# ============================================================
# QPU Topology Visualization
# ============================================================
def plot_topology():
    """Visualize the QPU qubit connectivity (linear chain)."""
    os.makedirs('results', exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 3))

    # Draw qubits
    for i in range(N_QUBITS):
        circle = plt.Circle((i * 2, 0), 0.4, color='#3498db', ec='#2c3e50',
                            linewidth=2, zorder=3)
        ax.add_patch(circle)
        ax.text(i * 2, 0, f'Q{i}', ha='center', va='center',
                fontsize=14, fontweight='bold', color='white', zorder=4)

    # Draw connections (nearest-neighbor)
    for i in range(N_QUBITS - 1):
        ax.plot([i * 2 + 0.4, (i + 1) * 2 - 0.4], [0, 0],
                'k-', linewidth=3, zorder=2)
        ax.text((i * 2 + (i + 1) * 2) / 2, 0.25, 'CNOT',
                ha='center', fontsize=9, color='#e74c3c', fontweight='bold')

    ax.set_xlim(-1, (N_QUBITS - 1) * 2 + 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('QPU Topology: Linear Chain (Nearest-Neighbor)', fontsize=14, pad=20)

    plt.tight_layout()
    plt.savefig('results/qpu_topology.png', dpi=150, bbox_inches='tight')
    print("✅ QPU topology saved to results/qpu_topology.png")
    plt.close()


def plot_convergence(energies, exact_energy):
    """Plot VQE convergence."""
    os.makedirs('results', exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(energies, 'b-', linewidth=2, label='VQE Energy')
    ax.axhline(y=exact_energy, color='r', linestyle='--', linewidth=2,
               label=f'Exact GS Energy = {exact_energy:.6f} Ha')

    ax.set_xlabel('Optimization Step', fontsize=14)
    ax.set_ylabel('Energy (Hartree)', fontsize=14)
    ax.set_title('VQE Convergence with Hardware-Efficient Ansatz', fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)

    plt.tight_layout()
    plt.savefig('results/vqe_convergence.png', dpi=150, bbox_inches='tight')
    print("✅ Convergence plot saved to results/vqe_convergence.png")
    plt.close()


# ============================================================
# Main
# ============================================================
def main():
    print("🔬 VQE with Hardware-Efficient Ansatz for H₂")
    print("=" * 55)
    print(f"  Qubits: {N_QUBITS}")
    print(f"  Ansatz layers: {N_LAYERS}")
    print(f"  Parameters: {count_params()}")
    print(f"  Gate set: Ry, Rz, CNOT (nearest-neighbor)")

    # Exact ground state energy of H2
    exact_energy = -1.136189454088

    # Plot QPU topology
    plot_topology()

    # Run VQE
    params, energies = run_vqe(max_steps=150, lr=0.1)

    final_energy = energies[-1]
    error = abs(final_energy - exact_energy)

    print(f"\n{'='*55}")
    print(f"📊 Results:")
    print(f"  VQE Energy:  {final_energy:.8f} Ha")
    print(f"  Exact Energy: {exact_energy:.8f} Ha")
    print(f"  Error:        {error:.8f} Ha ({error * 627.5:.4f} kcal/mol)")
    print(f"  Chemical accuracy (1.6 mHa): {'✅ YES' if error < 0.0016 else '❌ NO'}")
    print(f"{'='*55}")

    # Plot convergence
    plot_convergence(energies, exact_energy)


if __name__ == "__main__":
    main()
