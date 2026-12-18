# Training and evaluation

Follow the [quick start](README.md#quick-start) to set up uv. Run all commands
from the repository root. For NVIDIA GPUs, add `--extra gpu` to `uv run`.

Use a fresh extraction for each independent run. Changing `--model_fold`
separates weights only. Split lists, feature files, logs and plots share
the same locations across runs.

## Prepare the data

- Install [CD-HIT](https://github.com/weizhongli/cdhit) (`cd-hit` on Ubuntu).
- Unpack the [PDB SEQRES FASTA](https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz)
  as `pdb_seqres.txt` in the repository root.
- Set `TPM_PDBBIND` to your PDBbind v2020 directory. Both `refined-set/` and
  `v2020-other-PL/` should contain one folder per lowercase PDB ID with
  `<id>_protein.pdb` and `<id>_ligand.sdf`.

```bash
# Replace this path before running the commands in the same shell.
export TPM_PDBBIND=/path/to/PDBBind
test -d "$TPM_PDBBIND/refined-set" && test -d "$TPM_PDBBIND/v2020-other-PL"
test -s pdb_seqres.txt
command -v cd-hit
uv run --locked python src/create_fasta.py
cd-hit -i pdb_bind.fasta -o pdb_bind_sorted.fasta -c 0.7 -n 5 -M 16000 -d 0 -T 8
uv run --locked python src/preprocess.py
uv run --locked python src/create_dataset.py
```

Check each command before continuing. Preprocessing exits with an error
if it skips structures. Review those IDs before building the dataset.
Expect nonempty `train_all.pickle` and `test_all.pickle` in the project root
after `create_dataset.py`.

CD-HIT clusters chains at 70% sequence identity. The split assigns 15% of
clusters to the test set (seed 42). For structures with chains in both sets,
the test assignment takes precedence. The resulting PDB ID lists are in
`PDB_bind/` and per-structure features are in `train_data/`.

This workflow creates a new split. The original split lists and trained weights
are not included. The seed above controls cluster selection. Random Nil
sampling during preprocessing is not seeded here. Retraining can produce
different class counts, models and metrics. The historical table includes
Nox with 93 training examples. Under the current default, a class with
that count would be skipped.

## Train and evaluate

```bash
uv run --locked python src/main.py retrain --min_positive_samples 100
uv run --locked python src/run_validation.py
```

By default, retraining skips ligand atom types with fewer than 100 positive
training examples, counted before balancing. Set `--min_positive_samples 1`
to lower the training cutoff to one. Nil is exempt from this cutoff.
Training still requires both positive and negative examples in the training
and test sets for each classifier because it builds balanced validation
batches from the test set. The full training set must still contain at
least 100 examples.
If a type below the training cutoff already has weights in the output
directory, training stops before fitting any models. This check does not
cover types skipped later for missing validation examples. Use a fresh `--model_fold` for the new run and pass
the same option to `run_validation.py` and `main.py map`.

Training starts with the Nil classifier and uses its weights to initialize
the atom-type classifiers. Keras logs validation curves on a balanced sample
of the test set. Evaluation compares each ligand atom type against the others,
excluding Nil. Standard evaluation requires at least 30 positive test
examples per reported type. Similarity analysis uses 20 per type per bin.
Small trial datasets may yield weights but no reportable metrics.

| Output | Location |
| --- | --- |
| Model weights | `models/model_base/weights_<type>.h5` |
| Training curves | `logs/target_<type>_run.csv` |
| Per-type metrics | `plots/metrics_data.csv` |

Save previous runs before retraining. Training replaces weights and appends to logs.

## Analyze performance by interaction similarity

The [PLINDER scores](pli_similarity.json) and [exclusions](zero_similarity_breakdown.json)
show the expected file formats. For a new split, use the PDBbind index at
`$TPM_PDBBIND/v2020-other-PL/index/INDEX_general_PL.2020` and provide an
exclusion file for that split. If using a custom weights directory,
pass its absolute path to `similarity_eval.py --model-fold` (hyphen).
Training, standard validation and map generation use `--model_fold` (underscore).

```bash
uv run --locked --extra similarity python src/similarity.py
uv run --locked python src/similarity_eval.py \
  --similarity-file plots/pli_similarity.json \
  --breakdown-file /path/to/zero_similarity_breakdown.json
uv run --locked python src/plot_figures.py
```

The exclusion file identifies missing PLINDER entries and mismatched ligand
codes. To include those entries, replace `--breakdown-file` and its path with
`--no-exclude-unverifiable`. Find the figures and tables in `plots/figures/`
and `plots/tables/`.
