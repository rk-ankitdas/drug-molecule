import os
import gzip
import numpy as np
import pyscf
from pyscf import gto, scf, mcscf, tools
import ffsim
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.second_q.drivers import PySCFDriver

SAVE_DIR = "Cyclo_Hamiltonians_Dataset"
os.makedirs(SAVE_DIR, exist_ok=True)

def extract_cas_dataset(basis_name, norb, active_elec, mf, mol, driver):
    tag = f"CAS_{norb}o_{active_elec}e"
    print(f"    --> Extracting {basis_name.upper()} {tag}...")

    n_core_orbs = max(0, (mol.nelectron - active_elec) // 2)
    if n_core_orbs + norb > mol.nao:
        print(f"        [!] Skipped: Not enough physical orbitals.")
        return
    active_space = range(n_core_orbs, n_core_orbs + norb)

    # 1. Generate FCIDUMP (The Industry Standard)
    try:
        mycas = mcscf.CASCI(mf, norb, active_elec)
        h1eff, ecore = mycas.get_h1eff()
        h2eff = mycas.get_h2eff()
        fcidump_filename = os.path.join(SAVE_DIR, f"{basis_name}_{tag}.fcidump")
        tools.fcidump.from_integrals(fcidump_filename, h1eff, h2eff, norb, active_elec, mol.energy_nuc() + ecore)
        print(f"        [✓] FCIDUMP saved.")
    except Exception as e:
        print(f"        [!] FCIDUMP failed: {e}")

    # 2. Generate Fermionic DF (.txt.gz)
    try:
        mol_data = ffsim.MolecularData.from_scf(mf, active_space=active_space)
        df_ham = ffsim.DoubleFactorizedHamiltonian.from_molecular_hamiltonian(mol_data.hamiltonian)
        df_filename = os.path.join(SAVE_DIR, f"Fermionic_DF_{basis_name}_{tag}.txt.gz")
        with gzip.open(df_filename, 'wt') as f:
            f.write(f"--- One Body Tensor ---\n{np.array2string(df_ham.one_body_tensor)}\n\n")
            f.write(f"--- Two Body Cholesky Vectors ---\n{np.array2string(df_ham.diag_coulomb_mats)}")
        print(f"        [✓] Fermionic DF saved.")
    except Exception as e:
        print(f"        [!] DF failed: {e}")

    # 3. Generate JW Qubit Operator (.txt.gz)
    try:
        problem = driver.run()
        transformer = ActiveSpaceTransformer(num_electrons=active_elec, num_spatial_orbitals=norb)
        qubit_op = JordanWignerMapper().map(transformer.transform(problem).hamiltonian.second_q_op())
        jw_filename = os.path.join(SAVE_DIR, f"JW_QubitOp_{basis_name}_{tag}.txt.gz")
        with gzip.open(jw_filename, 'wt') as f:
            for pauli, coeff in qubit_op.to_list():
                f.write(f"{pauli} {coeff}\n")
        print(f"        [✓] JW Qubit Operator saved.")
    except Exception as e:
        print(f"        [!] JW failed: {e}")

if __name__ == "__main__":
    basis_sets = ['sto-3g', '6-31g', 'cc-pvdz', 'cc-pvtz']
    cas_sweeps = [4, 6, 8, 10, 12, 14] 
    
    base_coords = [
        ("C", 0.0, 0.0, 0.0), ("C", 1.51, 0.0, 0.0), ("C", 0.755, 1.308, 0.0),
        ("H", -0.629, -0.629, 0.629), ("H", -0.629, -0.629, -0.629),
        ("H", 2.139, -0.629, 0.629), ("H", 2.139, -0.629, -0.629),
        ("H", 0.755, 2.198, 0.629), ("H", 0.755, 2.198, -0.629)
    ]
    atom_str = "; ".join([f"{sym} {x} {y} {z}" for sym, x, y, z in base_coords])

    for basis in basis_sets:
        print(f"\n[{basis.upper()}] Initializing PySCF...")
        mol = pyscf.gto.Mole()
        mol.build(atom=atom_str, basis=basis, symmetry=False, verbose=0)
        mf = pyscf.scf.RHF(mol).run()
        driver = PySCFDriver(atom=atom_str, basis=basis)
        
        for norb in cas_sweeps:
            extract_cas_dataset(basis, norb, min(norb, mol.nelectron), mf, mol, driver)
