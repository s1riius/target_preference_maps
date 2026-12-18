"""Extract the protein environments used for training and map prediction."""

import multiprocessing as mp
import pickle
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, Vector
from numpy import linalg as LA
from openbabel import pybel

from atomicbins import get_protein_atom_types
from common_folders import MAXLEN, PATH2DATA, PDBBindFold, pdbbind_pairs
from ligand_specification import LIGAND_ATOMS, LIGAND_TYPES, VALID_ATOMS, AAs


def readPDB(filename: str) -> dict:
    """Keep recognized heavy atoms from standard amino acids."""
    atoms = {}
    structure = PDBParser(QUIET=True).get_structure("protein", filename)
    for residue in structure.get_residues():
        if residue.resname not in AAs:
            continue
        for name, atom in residue.child_dict.items():
            if name in VALID_ATOMS:
                atoms[atom.get_vector()] = [
                    name,
                    residue.resname,
                    residue.parent.id + str(residue.id[1]),
                    atom.get_bfactor(),
                ]
    return atoms


def random_unit_vector() -> np.ndarray:
    """Draw a direction for negative sampling."""
    v = np.random.normal(size=(3,))
    len_ = (v**2).sum(-1) ** 0.5
    return v / (1e-6 + len_)


def local_frame(vector1: Vector, vector2: Vector) -> np.ndarray:
    """Construct the rotation matrix in the model’s axis order."""
    e1 = vector1.normalized()
    e2 = vector2 - e1 ** (e1 * vector2)
    e2.normalize()
    e3 = e1**e2
    m = np.array([e3[:], e2[:], e1[:]])  # normalization rotation-matrix
    return m


def process_position(
    coordinate_vector,
    protein_atoms,
    protein_atom_vectors,
    protein_atom_list,
    range_=15,
    min_dist=None,
    from_array=False,
):
    """Express neighboring atoms in the local coordinate frame."""
    if len(protein_atom_list) < 2:
        raise ValueError(
            "At least two protein atoms are required to define the local frame"
        )
    reactive_atoms = {2, 4, 5, 6, 7, 8, 12, 13, 14, 16, 17, 18, 19, 20}
    if not from_array:
        coordinate_vector = coordinate_vector.get_array()
    distances = protein_atom_vectors - coordinate_vector[None, ...]
    norms = LA.norm(distances, axis=1)
    zipped = zip(norms, distances, protein_atom_list)
    sorted_zipped = sorted(zipped, key=lambda x: x[0])
    sorted_norms = [i[0] for i in sorted_zipped]
    if min_dist is not None and sorted_norms[0] > min_dist:
        return False, False
    sorted_distances = np.array([i[1] for i in sorted_zipped])
    # Include at least MAXLEN neighbors if available. Small structures and
    # filtered grids may have no atom outside the cutoff.
    n_atoms = len(sorted_norms)
    first_outside = next((i for i, d in enumerate(sorted_norms) if d > range_), n_atoms)
    cutoff_index = min(n_atoms, max(first_outside, MAXLEN))
    first_vector = Vector(sorted_distances[0])
    second_vector = Vector(sorted_distances[1])
    for i in range(1, len(sorted_zipped)):
        name, residue = protein_atoms[sorted_zipped[i][2]][:2]
        if get_protein_atom_types(name, residue) in reactive_atoms:
            candidate = Vector(sorted_distances[i])
            if candidate.angle(first_vector) > np.pi / 6.0:
                second_vector = candidate
                break
        if i == cutoff_index:
            break

    M = local_frame(first_vector, second_vector)
    standardized_distances = np.matmul(M, sorted_distances[:cutoff_index].T).T
    atom_type_array = []
    distances_for_position = []
    for i in range(cutoff_index):
        atom_type_array.append(
            get_protein_atom_types(
                protein_atoms[sorted_zipped[i][2]][0],
                protein_atoms[sorted_zipped[i][2]][1],
            )
        )
        distances_for_position.append((standardized_distances[i] / range_).tolist())
    return distances_for_position, atom_type_array


def parse_ligand_atoms(
    ligand_atoms,
    protein_atoms,
    filename,
    generate_negative_samples=False,
    save_pickle=True,
):
    """Collect ligand environments and optionally sample nearby negative positions."""
    ligand_atom_list = list(ligand_atoms)
    ligand_atom_vectors = np.array([i.get_array() for i in ligand_atom_list])
    protein_atom_list = list(protein_atoms.keys())
    protein_atom_vectors = np.array([i.get_array() for i in protein_atom_list])
    output = {"ligand_types": [], "distances": [], "atom_types": []}
    for ligand_atom in ligand_atom_list:
        ligand_type = LIGAND_TYPES.index(ligand_atoms[ligand_atom])
        distances, atom_types = process_position(
            ligand_atom,
            protein_atoms,
            protein_atom_vectors,
            protein_atom_list,
            min_dist=5.0,
        )
        if not distances:
            continue
        output["ligand_types"].append(ligand_type)
        output["distances"].append(distances)
        output["atom_types"].append(atom_types)

        if generate_negative_samples:
            generated = False
            num_trials = 1
            while not generated and num_trials < 10000:
                scale = 0
                while scale <= 1:
                    scale = np.random.normal(loc=3.0, scale=1.0)
                perturbation = random_unit_vector() * scale
                potential_negative_position = Vector(
                    ligand_atom.get_array() + perturbation
                )
                # now check that we are at least 1.8A away from all ligand atoms & at least 0.1A away from all protein atoms...
                if (
                    np.min(
                        LA.norm(
                            protein_atom_vectors
                            - potential_negative_position.get_array(),
                            axis=1,
                        )
                    )
                    > 0.1
                    and np.min(
                        LA.norm(
                            ligand_atom_vectors
                            - potential_negative_position.get_array(),
                            axis=1,
                        )
                    )
                    > 1.8
                ):
                    ligand_type = len(LIGAND_TYPES)
                    output["ligand_types"].append(ligand_type)
                    distances, atom_types = process_position(
                        potential_negative_position,
                        protein_atoms,
                        protein_atom_vectors,
                        protein_atom_list,
                    )
                    output["distances"].append(distances)
                    output["atom_types"].append(atom_types)
                    generated = True
                num_trials += 1

    if save_pickle:
        with Path(f"{filename}.pickle").open("wb") as stream:
            pickle.dump(output, stream, protocol=pickle.HIGHEST_PROTOCOL)


def readSDF(filename: str) -> dict:
    return {
        Vector(list(atom.coords)): atom.type
        for mol in pybel.readfile("sdf", filename)
        for atom in mol
        if atom.type in LIGAND_ATOMS
    }


def process_pair(pair: tuple[Path, Path]) -> bool:
    protein, ligand_file = pair
    code = protein.parent.name
    try:
        ligand = readSDF(str(ligand_file))
        protein_atoms = readPDB(str(protein))
        if not ligand or not protein_atoms:
            raise ValueError("No recognized ligand or protein atoms")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Skipping {code}: {error}")
        return False

    parse_ligand_atoms(
        ligand, protein_atoms, Path(PATH2DATA) / code, generate_negative_samples=True
    )
    return True


def readPDBbind(pdbbind_fold: str, num_proc: int = 24) -> None:
    pairs = list(pdbbind_pairs(Path(pdbbind_fold)))
    if not pairs:
        raise FileNotFoundError(
            f"No protein files found under {pdbbind_fold}. Check TPM_PDBBIND."
        )
    Path(PATH2DATA).mkdir(parents=True, exist_ok=True)
    with mp.Pool(min(mp.cpu_count(), num_proc, len(pairs))) as pool:
        results = pool.map(process_pair, pairs)
    print(f"Processed {sum(results)} of {len(pairs)} complexes.")
    if not all(results):
        raise SystemExit(
            "Some complexes were skipped. Review the errors before creating the split."
        )


if __name__ == "__main__":
    readPDBbind(PDBBindFold)
