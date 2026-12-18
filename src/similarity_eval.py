"""
Similarity-stratified evaluation for TPM Predictor.

Evaluates model performance stratified by PLI similarity to training set,
following the PoseBusters/PLINDER benchmark methodology.
"""

import argparse
import json
import os
import pickle
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_folders import BASE_FOLD, MODEL_FOLD_BASE, PATH2DATA, TESTLIST
from run_validation import evaluate_atomtype_models


def build_sample_to_pdb_mapping(test_list_path: str = TESTLIST) -> dict:
    """
    Build mapping from sample index to PDB code.

    The test_all.pickle file concatenates samples in the same order as
    PDBs appear in test.list, so we reconstruct the mapping by counting
    samples per PDB.
    """
    with open(test_list_path) as f:
        test_pdbs = [p.strip().lower() for p in f.read().split(",") if p.strip()]

    sample_to_pdb = {}
    idx = 0

    for pdb in test_pdbs:
        pdb_file = os.path.join(PATH2DATA, f"{pdb}.pickle")
        if os.path.exists(pdb_file):
            with open(pdb_file, "rb") as f:
                pdb_data = pickle.load(f)
            n_samples = len(pdb_data["ligand_types"])
            for _ in range(n_samples):
                sample_to_pdb[idx] = pdb
                idx += 1

    return sample_to_pdb


def load_pli_similarity(similarity_file: str) -> dict:
    """Load precomputed PLI similarity scores."""
    with open(similarity_file) as f:
        return json.load(f)


def load_exclusion_list(breakdown_file: str) -> set:
    """
    Load PDBs to exclude from analysis (not verifiable in PLINDER).

    Excludes PDBs that:
    - Are not in PLINDER database at all (novelty unverifiable)
    - Have CCD code mismatches (PLI similarity unreliable — computed
      against wrong ligand or using fallback system)

    Both categories receive similarity 0 by default, which would
    incorrectly inflate the "novel" bin.
    """
    with open(breakdown_file) as f:
        breakdown = json.load(f)

    excluded = set(breakdown.get("not_in_plinder_list", []))

    # CCD mismatch entries are [pdb, ccd_code, [plinder_ccds]]
    for entry in breakdown.get("ccd_mismatch_list", []):
        excluded.add(entry[0])

    return excluded


def stratify_by_similarity(
    sample_to_pdb: dict, pdb_to_similarity: dict, bins: list[float] | None = None
) -> dict:
    """
    Group sample indices by PLI similarity bins.

    Parameters
    ----------
    sample_to_pdb : dict
        Mapping {sample_index: pdb_code}
    pdb_to_similarity : dict
        PLI similarity per PDB (0-100 scale)
    bins : list
        Bin edges, default [0, 30, 50, 70, 100]

    Returns
    -------
    dict : {bin_label: [sample_indices]}
    """
    if bins is None:
        bins = [0, 30, 50, 70, 101]

    bin_to_samples = defaultdict(list)

    for idx, pdb in sample_to_pdb.items():
        sim = pdb_to_similarity[pdb]
        if not 0 <= sim <= 100:
            raise ValueError(f"Invalid PLI score for {pdb}: {sim}")

        for i in range(len(bins) - 1):
            if bins[i] <= sim < bins[i + 1]:
                upper = min(bins[i + 1], 100)
                bin_label = f"{bins[i]:g}-{upper:g}"
                bin_to_samples[bin_label].append(idx)
                break

    return dict(bin_to_samples)


def subset_test_data(test_data: dict, indices: list) -> dict:
    """Extract subset of test data at given indices."""
    return {
        "distances": [test_data["distances"][i] for i in indices],
        "protein_types": [test_data["protein_types"][i] for i in indices],
        "targets": [test_data["targets"][i] for i in indices],
    }


def evaluate_stratified(
    test_data: dict, bin_to_samples: dict, model_fold: str, min_samples: int = 1000
) -> tuple:
    """
    Evaluate model performance per similarity bin.

    Returns (aggregate_results, per_atomtype_rows) where:
    - aggregate_results: {bin_label: {metric: value}}
    - per_atomtype_rows: list of dicts for per-atom-type CSV
    """
    results = {}
    per_atomtype_rows = []

    for bin_label, indices in sorted(bin_to_samples.items()):
        n_samples = len(indices)
        print(f"\n{'=' * 60}")
        print(f"Bin {bin_label}: {n_samples} samples")
        print(f"{'=' * 60}")

        if n_samples < min_samples:
            print(f"  Skipping (below minimum {min_samples})")
            continue

        subset = subset_test_data(test_data, indices)

        res = evaluate_atomtype_models(
            data=subset,
            dataset_name=f"sim_{bin_label}",
            model_fold=model_fold,
            min_num_samples=20,
        )

        labels, precisions, recalls, f1s, aucs, accs, counts = res

        if not labels:
            print("  No valid results")
            continue

        # Per-atom-type rows
        for label, prec, rec, f1, auc, acc, cnt in zip(
            labels, precisions, recalls, f1s, aucs, accs, counts
        ):
            per_atomtype_rows.append(
                {
                    "bin": bin_label,
                    "atom_type": label,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "auc": auc,
                    "accuracy": acc,
                    "count": cnt,
                }
            )

        # Weighted average across atom types
        total_count = sum(counts)
        if total_count > 0:
            valid_aucs = [(a, c) for a, c in zip(aucs, counts) if not np.isnan(a)]
            avg_auc = (
                np.average(
                    [a for a, _ in valid_aucs], weights=[c for _, c in valid_aucs]
                )
                if valid_aucs
                else np.nan
            )

            results[bin_label] = {
                "n_samples": n_samples,
                "n_atom_types": len(labels),
                "precision": np.average(precisions, weights=counts),
                "recall": np.average(recalls, weights=counts),
                "f1": np.average(f1s, weights=counts),
                "auc": avg_auc,
                "accuracy": np.average(accs, weights=counts),
            }

    return results, per_atomtype_rows


def plot_metrics_by_similarity(results: dict, output_dir: str):
    """Bar chart of metrics by similarity bin."""
    os.makedirs(output_dir, exist_ok=True)

    bins = sorted(results.keys())
    metrics = ["precision", "recall", "f1", "auc", "accuracy"]

    data = []
    for bin_label in bins:
        row = {"bin": bin_label, "n_samples": results[bin_label]["n_samples"]}
        for m in metrics:
            row[m] = results[bin_label].get(m, np.nan)
        data.append(row)

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(output_dir, "metrics_by_similarity.csv"), index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    _fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(bins)))

    for i, metric in enumerate(metrics):
        ax = axes[i]
        values = df[metric].values
        x = range(len(bins))

        bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(bins, rotation=45, ha="right")
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"{metric.capitalize()} by PLI Similarity")
        ax.set_ylim(0, 1.05)

        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

    # Sample counts
    ax = axes[5]
    counts = df["n_samples"].values
    bars = ax.bar(
        range(len(bins)), counts, color=colors, edgecolor="white", linewidth=1.5
    )
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(bins, rotation=45, ha="right")
    ax.set_ylabel("Sample Count")
    ax.set_title("Samples per Bin")

    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.suptitle(
        "TPM Predictor Performance by PLI Similarity",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "metrics_by_similarity.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    print(f"Saved plot to {output_dir}/metrics_by_similarity.png")


def plot_similarity_distribution(pdb_to_similarity: dict, output_dir: str):
    """Histogram of PLI similarity scores."""
    os.makedirs(output_dir, exist_ok=True)

    sims = list(pdb_to_similarity.values())

    plt.figure(figsize=(10, 6))
    plt.hist(sims, bins=20, edgecolor="white", alpha=0.8, color="steelblue")
    plt.xlabel("PLI Similarity to Training Set")
    plt.ylabel("Number of Test PDBs")
    plt.title("Distribution of PLI Similarity Scores")

    mean_sim = np.mean(sims)
    median_sim = np.median(sims)
    nonzero = sum(1 for s in sims if s > 0)

    stats = f"Mean: {mean_sim:.1f}\nMedian: {median_sim:.1f}\nNon-zero: {nonzero}/{len(sims)}"
    plt.text(
        0.95,
        0.95,
        stats,
        transform=plt.gca().transAxes,
        va="top",
        ha="right",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "similarity_distribution.png"), dpi=300)
    plt.close()
    print(f"Saved distribution to {output_dir}/similarity_distribution.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate TPM Predictor with PLI similarity stratification"
    )
    parser.add_argument(
        "--similarity-file",
        type=str,
        default=f"{BASE_FOLD}pli_similarity.json",
        help="PLI similarity JSON file",
    )
    parser.add_argument(
        "--model-fold",
        type=str,
        default=os.path.join(MODEL_FOLD_BASE, "model_base"),
        help="Model weights directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=f"{BASE_FOLD}plots/similarity",
        help="Output directory",
    )
    parser.add_argument(
        "--bins",
        nargs="+",
        type=float,
        default=[0, 30, 50, 70, 101],
        help="Similarity bin edges",
    )
    parser.add_argument(
        "--min-samples", type=int, default=1000, help="Minimum samples per bin"
    )
    parser.add_argument(
        "--exclude-unverifiable",
        action="store_true",
        default=True,
        help="Exclude PDBs not verifiable in PLINDER — "
        "not-in-PLINDER and CCD mismatches (default: True)",
    )
    parser.add_argument(
        "--no-exclude-unverifiable",
        dest="exclude_unverifiable",
        action="store_false",
        help="Keep all PDBs including unverifiable ones",
    )
    parser.add_argument(
        "--breakdown-file",
        type=str,
        default=None,
        help="JSON file with breakdown of zero-similarity PDBs",
    )
    args = parser.parse_args()

    if args.exclude_unverifiable and args.breakdown_file is None:
        if os.path.abspath(args.similarity_file) != os.path.join(
            BASE_FOLD, "pli_similarity.json"
        ):
            parser.error(
                "For custom scores, supply --breakdown-file or --no-exclude-unverifiable."
            )
        args.breakdown_file = os.path.join(BASE_FOLD, "zero_similarity_breakdown.json")

    print(f"Loading PLI similarity from {args.similarity_file}")
    pdb_to_similarity = load_pli_similarity(args.similarity_file)
    print(f"  Loaded {len(pdb_to_similarity)} scores")

    print("\nBuilding sample to PDB mapping...")
    sample_to_pdb = build_sample_to_pdb_mapping()
    total_samples = len(sample_to_pdb)
    total_pdbs = len(set(sample_to_pdb.values()))
    print(f"  Mapped {total_samples} samples from {total_pdbs} PDBs")

    if not total_samples:
        parser.error("No test samples found. Check the test list and per-PDB pickles.")
    missing = set(sample_to_pdb.values()).difference(pdb_to_similarity)
    if missing:
        parser.error(
            f"Missing similarity scores for {len(missing)} test PDBs. Supply a matching --similarity-file."
        )
    if args.exclude_unverifiable and not os.path.isfile(args.breakdown_file):
        parser.error(
            "Supply a matching --breakdown-file or use --no-exclude-unverifiable."
        )
    plot_similarity_distribution(pdb_to_similarity, args.output_dir)

    # Exclude unverifiable PDBs if requested
    excluded_pdbs = set()
    if args.exclude_unverifiable:
        excluded_pdbs = load_exclusion_list(args.breakdown_file).intersection(
            sample_to_pdb.values()
        )
        if excluded_pdbs:
            original_count = len(sample_to_pdb)
            sample_to_pdb = {
                idx: pdb
                for idx, pdb in sample_to_pdb.items()
                if pdb not in excluded_pdbs
            }
            excluded_samples = original_count - len(sample_to_pdb)
            print("\n  PLINDER Coverage Filter:")
            print(
                f"    Excluded {len(excluded_pdbs)} PDBs with missing PLINDER entries or CCD mismatches"
            )
            print(f"    Excluded {excluded_samples:,} samples")
            print(
                f"    Remaining: {len(sample_to_pdb):,} samples ({len(set(sample_to_pdb.values()))} PDBs)"
            )
            coverage_pct = 100 * len(set(sample_to_pdb.values())) / total_pdbs
            print(f"    PLINDER coverage: {coverage_pct:.1f}%")
        else:
            print("  No test PDBs are on the exclusion list.")

    print("\nStratifying by similarity...")
    bin_to_samples = stratify_by_similarity(
        sample_to_pdb, pdb_to_similarity, bins=args.bins
    )
    for bin_label, indices in sorted(bin_to_samples.items()):
        print(f"  {bin_label}: {len(indices):,} samples")

    print("\nLoading test data...")
    with open(f"{BASE_FOLD}test_all.pickle", "rb") as f:
        test_data = pickle.load(f)
    print(f"  {len(test_data['targets'])} samples")

    if len(test_data["targets"]) != total_samples:
        parser.error("The test list and per-PDB pickles do not match test_all.pickle.")

    print("\nEvaluating per bin...")
    results, per_atomtype_rows = evaluate_stratified(
        test_data, bin_to_samples, args.model_fold, min_samples=args.min_samples
    )

    if not results:
        parser.error(
            "No bins could be evaluated. Check model weights and sample counts."
        )

    # Save per-atom-type CSV (used by plot_figures.py)
    os.makedirs(args.output_dir, exist_ok=True)
    if per_atomtype_rows:
        at_csv = os.path.join(args.output_dir, "atomtype_by_similarity.csv")
        pd.DataFrame(per_atomtype_rows).to_csv(at_csv, index=False)
        print(f"\nSaved per-atom-type CSV to {at_csv}")
    results_file = os.path.join(args.output_dir, "stratified_results.json")

    def to_python(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        elif isinstance(obj, dict):
            return {k: to_python(v) for k, v in obj.items()}
        return obj

    # Add metadata about exclusions
    output = {
        "metadata": {
            "total_pdbs": total_pdbs,
            "total_samples": total_samples,
            "excluded_pdbs": len(excluded_pdbs),
            "excluded_unverifiable": args.exclude_unverifiable,
            "plinder_coverage_pct": 100 * (total_pdbs - len(excluded_pdbs)) / total_pdbs
            if total_pdbs > 0
            else 100,
            "note": "Excludes missing PLINDER entries and CCD mismatches"
            if args.exclude_unverifiable
            else None,
        },
        "results": to_python(results),
    }

    with open(results_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved results to {results_file}")

    plot_metrics_by_similarity(results, args.output_dir)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if args.exclude_unverifiable and excluded_pdbs:
        print(
            f"\nPLINDER Coverage: {total_pdbs - len(excluded_pdbs)}/{total_pdbs} PDBs ({output['metadata']['plinder_coverage_pct']:.1f}%)"
        )
        print(
            f"Note: {len(excluded_pdbs)} PDBs excluded (missing PLINDER entry or CCD mismatch)"
        )
    for bin_label, m in sorted(results.items()):
        print(f"\n{bin_label}: {m['n_samples']:,} samples, {m['n_atom_types']} types")
        print(f"  AUC={m['auc']:.3f}, F1={m['f1']:.3f}, Acc={m['accuracy']:.3f}")


if __name__ == "__main__":
    main()
