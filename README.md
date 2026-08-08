# Cyclopropane Quantum Hamiltonian Dataset

This repository contains extracted molecular Hamiltonians for Cyclopropane ($C_3H_6$) across multiple basis sets and active spaces (CAS). This dataset is designed for benchmarking quantum chemistry algorithms like VQE, QAOA, and Quantum Phase Estimation.

## Dataset Contents
Inside the `Cyclo_Hamiltonians_Dataset` folder, you will find three formats for each Active Space sweep (4 to 14 orbitals) across four basis sets (`STO-3G`, `6-31G`, `cc-pVDZ`, `cc-pVTZ`):

1. **FCIDUMP (`.fcidump`)**: The industry standard format containing raw 1-electron and 2-electron integrals. 
2. **Fermionic Double Factorized (`.txt.gz`)**: Dense matrix format utilized by `ffsim` for $O(N^3)$ simulation scaling.
3. **Jordan-Wigner Qubit Operator (`.txt.gz`)**: Pre-mapped Pauli strings for direct execution on Qiskit quantum circuits.

## How to use the FCIDUMP files in Qiskit
The easiest way to load this data into a quantum simulator is using the `.fcidump` files. 

```python
from qiskit_nature.second_q.formats.fcidump import FCIDump
from qiskit_nature.second_q.mappers import JordanWignerMapper

# 1. Load the dataset
fcidump = FCIDump.from_file("Cyclo_Hamiltonians_Dataset/cc-pvdz_CAS_10o_10e.fcidump")

# 2. Build the Fermionic operator
fermionic_op = fcidump.to_fermionic_op()

# 3. Map to Qubits
qubit_op = JordanWignerMapper().map(fermionic_op)
