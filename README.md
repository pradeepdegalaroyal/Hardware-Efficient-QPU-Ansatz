# Hardware-Efficient-QPU-Ansatz

## Variational Quantum Eigensolver with Hardware-Efficient Ansatz

This project implements a **Variational Quantum Eigensolver (VQE)** using a **hardware-efficient ansatz** that respects the connectivity constraints of real QPU topologies.

The ansatz uses only **native rotation gates** (Ry, Rz) and **nearest-neighbor CNOT gates** that match the layout of superconducting quantum processors (like Rigetti's).

---

## 🧪 Problem

We find the ground state energy of the **Hydrogen molecule (H₂)** using VQE with a hardware-efficient ansatz, demonstrating how to co-design quantum algorithms for specific hardware constraints.

---

## 🚀 Features

- **Hardware-efficient ansatz** with parameterized Ry/Rz rotations and nearest-neighbor CNOTs
- **VQE optimization** using gradient descent (parameter-shift rule)
- **QPU topology visualization** showing the qubit connectivity graph
- **Convergence plot** showing energy optimization over iterations
- Comparison with the exact ground state energy

## 📦 Requirements
```bash
pip install -r requirements.txt
```

## ▶️ Usage
```bash
python main.py
```

## 📊 Output
- Console: VQE optimization progress and final energy
- Plots: `results/vqe_convergence.png`, `results/qpu_topology.png`

## 🔬 Relevance
Demonstrates:
- **Co-designing experiments** tailored to QPU hardware topology
- **Variational quantum algorithms** (VQE) for quantum chemistry
- Understanding of **native gate sets** and hardware constraints

## 📄 License
MIT License
