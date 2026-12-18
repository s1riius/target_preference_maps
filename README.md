# Target Preference Maps (TPM)

Target Preference Maps show where a protein favors different ligand atom types.
TPM evaluates a 3D grid around a binding site and writes one MRC map per atom type.

[Figures](figures/) · [Results by atom type](tables/performance_metrics.md) · [Training and evaluation](DATASET_CONSTRUCTION.md)

## Quick start

Use Linux x86-64 and [uv](https://docs.astral.sh/uv/). Run the commands
from the directory containing `uv.lock`. The project pins Python 3.11.
The first install needs network access or a populated uv cache.

The following CPU checks require no PDBbind data, trained weights or GPU.
They redraw a figure from the bundled CSV and test the code, including a
synthetic protein-to-MRC example with temporary weights.

```bash
uv sync --locked
uv run --locked python src/plot_figures.py --example
uv run --locked pytest -q
```

Open `plots/example/fig_auc_all_types.png` to see the results for 26 atom types.
The example uses the [included data](figures/metrics/fig_auc_all_types_data.csv).

The plotting command does not run inference. To evaluate new models, follow the
[training guide](DATASET_CONSTRUCTION.md). The archive contains neither
the historical weights nor the original training and test lists.

### If Open Babel fails to import

On systems with another Open Babel installation, an `undefined symbol` error
in `_openbabel.so` can mean that the system library overrides the bundled
library. Retry the CPU tests with the override removed for this command only.

```bash
env -u LD_LIBRARY_PATH uv run --locked pytest -q
```

If this works, use the same prefix for affected CPU commands. For GPU runs
remove only the conflicting library path so CUDA libraries remain available.

## Generate maps

This step requires external inputs. Replace `protein.pdb` and the example
center coordinates (Å) with your own. Use a protein PDB and [train the models](DATASET_CONSTRUCTION.md) or
place trained weights in `models/model_base/`. The example below uses
`weights_Car.h5` and `weights_O2.h5`. Set the center to your binding site.

```bash
uv run --locked python src/main.py map \
  --prot_path protein.pdb --map_types Car,O2 \
  --center 10.5 12.3 8.7 --range 8 8 8 --resolution 0.5 --threads 1
```

This writes `Car_maps.mrc` and `O2_maps.mrc` to `test_maps/`. Each map covers
a 16 Å cube with 0.5 Å spacing. Use `--range` to set the half-width along
each axis and omit `--map_types` to generate all available maps.

Expect 32 × 32 × 32 voxels per map. Values are class-zero scores multiplied
by 100 and truncated to integers. Existing maps with the same names are
overwritten. For a smaller trial, use `--map_types Car --range 2 2 2` at
the same resolution (8 × 8 × 8 voxels). The program recomputes protein
features per type. Increasing the grid volume or worker count can increase
memory use.

## Development

Run `uv run --locked pytest -q` for the CPU tests. In a Git checkout,
`uv run --locked prek install --scope repo` enables Ruff and ty on commit.

[GNU General Public License v3](LICENSE)
