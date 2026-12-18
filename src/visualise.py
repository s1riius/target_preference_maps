"""Predict Target Preference Maps from a protein structure and Keras weights."""

import multiprocessing as mp
from pathlib import Path

import keras
import mrcfile
import numpy as np

from common_folders import MAXLEN
from ligand_specification import LIGAND_TYPES_WNIL
from preprocess import process_position, readPDB
from train_model import create_model, pad_distances


def process_task(args):
    coor, protein_atoms = args
    protein_atom_keys = list(protein_atoms.keys())
    protein_vectors = np.array([at.get_array() for at in protein_atom_keys])
    distances, atom_types = process_position(
        coor, protein_atoms, protein_vectors, protein_atom_keys, from_array=True
    )
    return distances, atom_types


class PDBPredictor:
    def __init__(self, model_fold, resolution=0.3, maxlen=MAXLEN, threads=16):
        self.resolution = resolution
        self.maxlen = maxlen
        self.threads = threads
        self.model_files = {}
        for atom_type in LIGAND_TYPES_WNIL:
            path = Path(model_fold) / f"weights_{atom_type}.h5"
            if path.is_file():
                self.model_files[atom_type] = path
        if not self.model_files:
            raise FileNotFoundError(
                f"No weights_<atom_type>.h5 files found in {model_fold}"
            )

    def generate_grid(self):
        # Count from the extent alone. Subtracting translated endpoints can
        # add a spurious final voxel when the extent spans an integer number of steps.
        steps = 2 * self.range_ / self.resolution
        counts = np.maximum(1, np.ceil(np.nextafter(steps, 0))).astype(int)
        x, y, z = (
            start + np.arange(count) * self.resolution
            for start, count in zip(self.center - self.range_, counts)
        )
        self.shape = (len(x), len(y), len(z))
        self.grid = np.array([[i, j, k] for i in x for j in y for k in z])

    def predict_voxels(self, map_types=None):
        self.generate_grid()
        model = create_model()
        batch_size = 4 * 8192
        num_batches = (len(self.grid) + batch_size - 1) // batch_size
        for model_ty, weight_path in self.model_files.items():
            if (map_types is not None) and (model_ty not in map_types):
                continue
            model.load_weights(weight_path)
            filename = f"{self.map_fold}/{model_ty}_maps.mrc"
            with mrcfile.new(filename, overwrite=True) as mrc:
                mrc.header.origin = (
                    self.center[0] - self.range_[0],
                    self.center[1] - self.range_[1],
                    self.center[2] - self.range_[2],
                )
                mrc.header.maps = 1
                mrc.header.mapc = 3

                all_preds = []
                for step in range(num_batches):
                    grid_temp = self.grid[step * batch_size : (step + 1) * batch_size]

                    pool_args = [(coor, self.protein_atoms) for coor in grid_temp]

                    if self.threads == 1:
                        results = list(map(process_task, pool_args))
                    else:
                        with mp.Pool(min(self.threads, mp.cpu_count())) as pool:
                            results = pool.map(process_task, pool_args)

                    distances = [res[0] for res in results]
                    atom_types = [res[1] for res in results]

                    x1 = pad_distances(distances, length=self.maxlen)
                    x2 = keras.preprocessing.sequence.pad_sequences(
                        np.array(atom_types, dtype=object),
                        maxlen=self.maxlen,
                        padding="post",
                        truncating="post",
                    )

                    y_pred = model.predict([x1, x2])
                    all_preds.append(y_pred[..., 0])

                all_preds = np.concatenate(all_preds).reshape(self.shape)

                mrc.set_data((all_preds * 100).astype(np.int16))
                # set_data infers (mx, my, mz) assuming z, y, x storage.
                # This grid stores x, y, z, with mapc=3 and maps=1.
                mrc.header.mx, mrc.header.my, mrc.header.mz = self.shape
                mrc.voxel_size = self.resolution

            print(f"Predictions saved to {filename}")

    def filter_protein(self, protein_atoms):
        if not protein_atoms:
            raise ValueError(f"No recognized protein atoms in {self.prot_file}")
        protein_atoms_keys = list(protein_atoms.keys())
        protein_atom_list = np.array([atom.get_array() for atom in protein_atoms_keys])
        norms = ((protein_atom_list - self.center[None, ...]) ** 2).sum(-1) ** 0.5
        margin = 6.0
        to_remove = norms > 3**0.5 * self.range_.max() + margin
        index_of_to_remove = [i for i, x in enumerate(to_remove) if x]
        for i in index_of_to_remove:
            key = protein_atoms_keys[i]
            del protein_atoms[key]
        return protein_atoms

    def run(self, prot_file, center, range_, map_fold, map_types=None):
        if map_types is not None:
            missing = set(map_types).difference(self.model_files)
            if missing:
                raise FileNotFoundError(
                    f"Missing model weights for {', '.join(sorted(missing))}. Available types: {', '.join(self.model_files)}"
                )
        self.center = np.array(center)
        self.range_ = np.array(range_)
        self.prot_file = prot_file
        self.map_fold = map_fold
        self.protein_atoms = self.filter_protein(readPDB(prot_file))
        if not self.protein_atoms:
            raise ValueError(
                "No protein atoms near the grid. Check --center and --range."
            )
        self.predict_voxels(map_types)
