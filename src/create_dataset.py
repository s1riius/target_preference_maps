import pickle
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np

from common_folders import (
    BASE_FOLD,
    MAXLEN,
    PATH2DATA,
    TESTLIST,
    TESTSET,
    TRAINLIST,
    TRAINSET,
    CDhitresult,
    PDBBindFold,
    sortedPDBfastafile,
)

SEED = 42
TEST_FRACTION = 0.15


def read_clusters() -> OrderedDict[str, set[str]]:
    """Parse CD-HIT chain records into clusters of PDB IDs, smallest first."""
    clusters = OrderedDict()
    current_cluster = None

    with open(CDhitresult, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):  # e.g. ">Cluster 42"
                # cluster_id is the last token, e.g. “42”
                parts = line.split()
                current_cluster = parts[-1]
                clusters[current_cluster] = set()
            else:
                # Data lines look like:
                #   "0    750aa, >1abc at 100%"
                tokens = line.split()
                # tokens[2] is something like ">1abc", so [1:5] yields "1abc"
                if (
                    current_cluster is None
                    or len(tokens) < 3
                    or not tokens[2].startswith(">")
                ):
                    raise ValueError(f"Invalid CD-HIT record: {line!r}")
                pdb_id = tokens[2][1:5].lower()
                clusters[current_cluster].add(pdb_id)

    # Sort clusters by size (ascending) so that small clusters appear first.
    sorted_items = sorted(clusters.items(), key=lambda kv: len(kv[1]))
    if not sorted_items:
        raise ValueError(f"No clusters in {CDhitresult}")
    return OrderedDict(sorted_items)


def split_clusters_into_train_test(
    clusters: dict[str, set[str]],
    test_fraction: float = TEST_FRACTION,
    test_min_pdb: int | None = None,
    force_test_str: str = "",
) -> tuple[set[str], set[str]]:
    """Shuffle clusters and resolve shared PDB IDs in favor of the test set."""
    all_clusters = list(clusters)
    random.Random(SEED).shuffle(all_clusters)

    num_clusters = len(all_clusters)
    test_clusters = set()
    train_clusters = set()

    # 2a. If test_min_pdb is None, just take a fraction of clusters
    if test_min_pdb is None:
        cutoff = int(np.ceil(num_clusters * test_fraction))
        test_clusters = set(all_clusters[:cutoff])
        train_clusters = set(all_clusters[cutoff:])
    else:
        # 2b. Otherwise, keep adding clusters until we have ≥ test_min_pdb PDBIDs total
        pdbs_in_test = set()
        for cid in all_clusters:
            # Before adding, check if we already have enough
            if len(pdbs_in_test) >= test_min_pdb:
                break
            test_clusters.add(cid)
            pdbs_in_test |= clusters[cid]
        train_clusters = set(all_clusters) - test_clusters

    # 3. Force certain PDBs (and thus their clusters) into test
    force_test_pdbs = {
        x.strip().lower() for x in force_test_str.split(",") if x.strip()
    }
    if force_test_pdbs:
        # For multi-chain IDs, use the last matching cluster.
        pdb_to_cluster = {}
        for cid, pdbset in clusters.items():
            for pdb in pdbset:
                pdb_to_cluster[pdb] = cid

        for pdb in force_test_pdbs:
            if pdb not in pdb_to_cluster:
                print(f"[WARNING] Forced test PDB '{pdb}' not found in any cluster.")
                continue
            forced_cid = pdb_to_cluster[pdb]
            if forced_cid in train_clusters:
                train_clusters.remove(forced_cid)
                test_clusters.add(forced_cid)

    # 4. Expand cluster_id → actual PDBIDs
    test_pdbs = set()
    train_pdbs = set()
    for cid in test_clusters:
        test_pdbs |= clusters[cid]
    for cid in train_clusters:
        train_pdbs |= clusters[cid]

    # 5. Make sure no overlap
    train_pdbs = train_pdbs - test_pdbs

    # Check for unclustered files directly under the PDBbind root.
    all_files = {
        f.stem.lower()
        for f in Path(PDBBindFold).iterdir()
        if f.is_file() and len(f.stem) == 4
    }
    covered = test_pdbs | train_pdbs
    leftovers = all_files - covered
    if leftovers:
        test_pdbs |= leftovers

    # Final sanity checks
    print(f"→ Top-level four-character files in '{PDBBindFold}': {len(all_files)}")
    print(
        f"→ Clusters: {num_clusters} total → {len(test_clusters)} clusters in TEST, {len(train_clusters)} in TRAIN"
    )
    print(
        f"→ PDB count: {len(test_pdbs)} in TEST, {len(train_pdbs)} in TRAIN, {len(leftovers)} uncategorized (now in TEST)"
    )
    return test_pdbs, train_pdbs


def write_train_test_fasta(test_pdbs: set, train_pdbs: set, suffix: str = ""):
    """
    Reads `sortedPDBfastafile` line by line. Each header line is '>PDBID…'. If PDBID ∈ test_pdbs,
    write that line (and subsequent sequence lines) to test_FASTA; if ∈ train_pdbs, to train_FASTA;
    otherwise skip. We name outputs TESTSET and TRAINSET with an optional suffix.
    """
    # Build output filenames with suffix
    test_base = Path(TESTSET)
    train_base = Path(TRAINSET)

    test_out = test_base.with_name(test_base.stem + suffix + test_base.suffix)
    train_out = train_base.with_name(train_base.stem + suffix + train_base.suffix)

    # Ensure parent directories exist
    test_out.parent.mkdir(parents=True, exist_ok=True)
    train_out.parent.mkdir(parents=True, exist_ok=True)

    with (
        open(sortedPDBfastafile, "r") as fin,
        open(test_out, "w") as f_test,
        open(train_out, "w") as f_train,
    ):
        current_writer = None
        for line in fin:
            if line.startswith(">"):
                pdbid = line[1:5].lower()
                if pdbid in test_pdbs:
                    current_writer = f_test
                elif pdbid in train_pdbs:
                    current_writer = f_train
                else:
                    current_writer = None
            if current_writer:
                current_writer.write(line)

    print(f"→ Wrote TEST FASTA to {test_out.name}")
    print(f"→ Wrote TRAIN FASTA to {train_out.name}")


def write_train_test_list(test_pdbs: set, train_pdbs: set, suffix: str = "") -> None:
    """
    Write TESTLIST and TRAINLIST as comma‐separated lists of PDBIDs.
    """
    test_base = Path(TESTLIST)
    train_base = Path(TRAINLIST)

    test_list_out = test_base.with_name(test_base.stem + suffix + test_base.suffix)
    train_list_out = train_base.with_name(train_base.stem + suffix + train_base.suffix)

    test_list_out.parent.mkdir(parents=True, exist_ok=True)
    train_list_out.parent.mkdir(parents=True, exist_ok=True)

    with open(test_list_out, "w") as f_test:
        f_test.write(",".join(sorted(test_pdbs)))
    with open(train_list_out, "w") as f_train:
        f_train.write(",".join(sorted(train_pdbs)))

    print(f"→ Wrote TEST list to {test_list_out.name} (count={len(test_pdbs)})")
    print(f"→ Wrote TRAIN list to {train_list_out.name} (count={len(train_pdbs)})")


def get_ML_training_set(limit: int = 100000, suffix: str = "") -> None:
    """Writes train and test data to large pickle files"""
    # Build input list filenames
    test_base = Path(TESTLIST)
    train_base = Path(TRAINLIST)

    test_list_in = test_base.with_name(test_base.stem + suffix + test_base.suffix)
    train_list_in = train_base.with_name(train_base.stem + suffix + train_base.suffix)

    # Read PDBID‐lists
    train_pdbs = train_list_in.read_text().strip().lower().split(",")
    test_pdbs = test_list_in.read_text().strip().lower().split(",")

    def process_one_set(pdb_list, out_name):
        vectors = []
        types = []
        targets = []
        processed = 0

        for pdbid in pdb_list:
            if processed >= limit:
                break
            pickle_path = Path(PATH2DATA) / f"{pdbid}.pickle"
            if not pickle_path.exists():
                print(f"[WARNING] {pdbid}.pickle is missing; skipping.")
                continue

            with pickle_path.open("rb") as source:
                data = pickle.load(source)
            for j in range(len(data["ligand_types"])):
                dists = data["distances"][j]
                atypes = data["atom_types"][j]
                size = min(MAXLEN, len(dists))
                vectors.append(np.array(dists[:size], dtype=np.float32))
                types.append(np.array(atypes[:size], dtype=np.int32))
                targets.append(int(data["ligand_types"][j]))
            processed += 1

        if not targets:
            raise ValueError(
                f"No {out_name} examples. Check split lists and run src/preprocess.py."
            )
        out_pickle = Path(BASE_FOLD) / f"{out_name}{suffix}.pickle"
        with open(out_pickle, "wb") as fh:
            pickle.dump(
                {"targets": targets, "distances": vectors, "protein_types": types},
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(
            f"→ {out_name} set saved to {out_pickle}  (total ligand‐instances = {len(targets)})"
        )

    # Process train and test
    print("Processing TRAIN set…")
    process_one_set(train_pdbs, "train_all")
    print("Processing TEST set…")
    process_one_set(test_pdbs, "test_all")


def get_data(suffix: str = "", force_test: str = ""):
    if not Path(PATH2DATA).is_dir():
        raise FileNotFoundError(f"Missing {PATH2DATA}. Run src/preprocess.py first.")
    # 1. Read clusters
    clusters = read_clusters()

    # 2. Split cluster → test/train
    test_pdbs, train_pdbs = split_clusters_into_train_test(
        clusters, test_fraction=TEST_FRACTION, force_test_str=force_test
    )

    # 3. Write FASTA files
    write_train_test_fasta(test_pdbs, train_pdbs, suffix)

    # 4. Write list files (used by get_ML_training_set)
    write_train_test_list(test_pdbs, train_pdbs, suffix)

    # 5. Build “train_all.pickle” & “test_all.pickle”
    get_ML_training_set(limit=10**9, suffix=suffix)


if __name__ == "__main__":
    get_data()
