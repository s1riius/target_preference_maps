"""
PLINDER-based PLI (Protein-Ligand Interaction) Similarity Calculation

This module queries PLINDER's precomputed PLI similarity scores to measure
the similarity of test complexes to the training set.
"""

import argparse
import json
from collections import defaultdict
from importlib import import_module
from pathlib import Path

from tqdm import tqdm

from common_folders import BASE_FOLD, PDBBIND_INDEX, TESTLIST, TRAINLIST


def _plinder_scores():
    """Only score recomputation requires the optional PLINDER dependency."""
    try:
        return import_module("plinder.core.scores")
    except ModuleNotFoundError as exc:
        if exc.name != "plinder":
            raise
        raise RuntimeError(
            "Run with uv run --extra similarity python src/similarity.py"
        ) from exc


def load_pdb_lists():
    """Load train and test PDB lists."""
    with open(TRAINLIST) as f:
        train_pdbs = [p.strip().lower() for p in f.read().split(",") if p.strip()]
    with open(TESTLIST) as f:
        test_pdbs = [p.strip().lower() for p in f.read().split(",") if p.strip()]
    return train_pdbs, test_pdbs


def parse_pdbbind_index(index_path: str = PDBBIND_INDEX) -> dict[str, str]:
    """
    Parse official PDBBind index file to extract PDB ID → CCD code mapping.

    Format: '1nvq  2.00  2003  Ki=5.6nM      // 1nvq.pdf (UCN)'
    CCD code is in parentheses at end of line.

    Returns
    -------
    dict : {pdb_code: ccd_code}
    """
    pdb_to_ccd = {}
    with open(index_path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            # Extract PDB code (first 4 chars)
            pdb = line[:4].lower()
            # Extract CCD code from parentheses at end of line
            if "(" in line and ")" in line:
                ccd = line[line.rfind("(") + 1 : line.rfind(")")]
                pdb_to_ccd[pdb] = ccd
    return pdb_to_ccd


def normalize_ccd_code(ccd: str) -> str:
    """
    Normalize CCD code for comparison between PDBBind and PLINDER.

    Handles cases like:
    - Simple codes: 'UCN' -> 'UCN'
    - Peptides: '2-mer', '5-mer' -> kept as-is (won't match in PLINDER anyway)
    - Multiple components: 'GLA/GLB' -> try both
    """
    return ccd.strip().upper()


def get_plinder_system_for_pdb_and_ccd(
    pdb: str, ccd_code: str, verbose: bool = False
) -> tuple[str | None, str]:
    """
    Find the PLINDER system matching both PDB and CCD code.

    Parameters
    ----------
    pdb : str
        PDB code (e.g., '1nvq')
    ccd_code : str
        CCD code from PDBBind (e.g., 'UCN')
    verbose : bool
        Print debug info

    Returns
    -------
    tuple[str | None, str] : (PLINDER system ID, match_type)
        match_type is one of: "exact", "partial", "component", "fallback", "not_found"
    """
    query_index = _plinder_scores().query_index

    df = query_index(
        columns=["system_id", "ligand_ccd_code"],
        filters=[("system_id", "like", f"{pdb}%")],
    )

    if len(df) == 0:
        if verbose:
            print(f"  {pdb}: No PLINDER systems found")
        return None, "not_found"

    # Normalize CCD codes for comparison
    target_ccd = normalize_ccd_code(ccd_code)

    # Try exact match first
    for _, row in df.iterrows():
        plinder_ccd = str(row.get("ligand_ccd_code", "")).upper()
        if plinder_ccd == target_ccd:
            if verbose:
                print(f"  {pdb}: Exact CCD match '{target_ccd}' -> {row['system_id']}")
            return row["system_id"], "exact"

    # Try partial match (CCD code contained in PLINDER's ligand_ccd_code)
    for _, row in df.iterrows():
        plinder_ccd = str(row.get("ligand_ccd_code", "")).upper()
        if target_ccd in plinder_ccd or plinder_ccd in target_ccd:
            if verbose:
                print(
                    f"  {pdb}: Partial CCD match '{target_ccd}' ~ '{plinder_ccd}' -> {row['system_id']}"
                )
            return row["system_id"], "partial"

    # Handle multiple component ligands (e.g., 'GLA/GLB')
    if "/" in ccd_code:
        for component in ccd_code.split("/"):
            component = normalize_ccd_code(component)
            for _, row in df.iterrows():
                plinder_ccd = str(row.get("ligand_ccd_code", "")).upper()
                if component == plinder_ccd:
                    if verbose:
                        print(
                            f"  {pdb}: Component match '{component}' -> {row['system_id']}"
                        )
                    return row["system_id"], "component"

    if verbose:
        print(
            f"  {pdb}: No CCD match for '{target_ccd}'. Available: {df['ligand_ccd_code'].tolist()}"
        )

    # Use the first system when no ligand code matches.
    return df.iloc[0]["system_id"], "fallback"


def get_plinder_systems_for_pdbs(pdb_list: list[str]) -> dict[str, list[str]]:
    """
    Map PDB codes to PLINDER system IDs.

    Returns a dict: {pdb_code: [system_id1, system_id2, ...]}
    """
    query_index = _plinder_scores().query_index

    pdb_to_systems = defaultdict(list)

    print(f"Mapping {len(pdb_list)} PDB codes to PLINDER systems...")
    for pdb in tqdm(pdb_list, desc="Querying PLINDER index"):
        df = query_index(
            columns=["system_id"], filters=[("system_id", "like", f"{pdb}%")]
        )
        if len(df) > 0:
            pdb_to_systems[pdb] = df["system_id"].tolist()

    return dict(pdb_to_systems)


def get_pli_similarity_to_train_batch(
    query_systems: list[str], train_pdb_set: set[str], metric: str = "pli_unique_qcov"
) -> dict[str, float]:
    """
    Query PLI similarity for multiple systems at once (much faster than individual queries).

    Parameters
    ----------
    query_systems : list[str]
        List of PLINDER system IDs to query
    train_pdb_set : set[str]
        Set of training PDB codes (lowercase)
    metric : str
        PLI metric to use: "pli_qcov" or "pli_unique_qcov"

    Returns
    -------
    dict : {system_id: max_similarity_to_train}
    """
    query_protein_similarity = _plinder_scores().query_protein_similarity

    results = {sys: 0.0 for sys in query_systems}

    if not query_systems:
        return results

    df = query_protein_similarity(
        search_db="holo",
        columns=["query_system", "target_system", "similarity"],
        filters=[
            ("query_system", "in", set(query_systems)),
            ("metric", "==", metric),
        ],
    )
    if df is None:
        raise RuntimeError("PLINDER did not return a similarity table.")
    if len(df) > 0:
        # Extract PDB code from target_system
        df["target_pdb"] = df["target_system"].str.split("__").str[0].str.lower()
        # Filter to training PDBs
        df_train = df[df["target_pdb"].isin(train_pdb_set)]

        if len(df_train) > 0:
            # Get max similarity per query system
            max_sims = df_train.groupby("query_system")["similarity"].max()
            for sys, sim in max_sims.items():
                results[sys] = float(sim)

    return results


def compute_max_similarity_per_pdb(
    test_pdbs: list[str],
    train_pdbs: list[str],
    metric: str = "pli_unique_qcov",
    use_ccd_matching: bool = True,
    verbose: bool = False,
) -> dict[str, float]:
    """
    Compute maximum PLI similarity of each test PDB to the training set.

    For each test PDB:
    1. Look up CCD code from PDBBind index
    2. Find PLINDER system matching both PDB and CCD code
    3. Query PLI similarity for that specific system
    4. Return the max similarity to any training PDB

    Parameters
    ----------
    test_pdbs : list[str]
        List of test PDB codes
    train_pdbs : list[str]
        List of training PDB codes
    metric : str
        PLI metric: "pli_qcov" or "pli_unique_qcov"
    use_ccd_matching : bool
        If True, match exact ligand using CCD code from PDBBind index
    verbose : bool
        Print detailed matching info

    Returns
    -------
    dict : {test_pdb: max_similarity_to_train}
    """
    # Convert train PDBs to a set for fast lookup
    train_pdb_set = {pdb.lower() for pdb in train_pdbs}
    print(f"Training set: {len(train_pdb_set)} unique PDBs")

    # Load PDBBind CCD mapping
    if use_ccd_matching:
        print("\nLoading PDBBind CCD code mapping...")
        pdb_to_ccd = parse_pdbbind_index()
        print(f"  Loaded {len(pdb_to_ccd)} PDB→CCD mappings")
    else:
        pdb_to_ccd = {}

    # Step 1: Map test PDBs to PLINDER systems (with CCD matching)
    print("\nStep 1: Mapping test PDBs to PLINDER systems...")
    test_pdb_to_system = {}

    match_stats = {
        "exact": 0,
        "partial": 0,
        "component": 0,
        "fallback": 0,
        "not_found": 0,
    }

    for pdb in tqdm(test_pdbs, desc="Mapping PDBs to PLINDER"):
        if use_ccd_matching and pdb in pdb_to_ccd:
            ccd_code = pdb_to_ccd[pdb]
            system, match_type = get_plinder_system_for_pdb_and_ccd(
                pdb, ccd_code, verbose=verbose
            )
            if system:
                test_pdb_to_system[pdb] = system
            match_stats[match_type] += 1
        else:
            # Look up systems by PDB ID alone.
            systems = get_plinder_systems_for_pdbs([pdb]).get(pdb, [])
            if systems:
                test_pdb_to_system[pdb] = systems[0]  # Take first
                match_stats["fallback"] += 1
            else:
                match_stats["not_found"] += 1

    print(
        f"  Mapping results: {len(test_pdb_to_system)}/{len(test_pdbs)} test PDBs found"
    )
    print(
        f"  Match types: exact={match_stats['exact']}, partial={match_stats['partial']}, "
        f"component={match_stats['component']}, fallback={match_stats['fallback']}, "
        f"not_found={match_stats['not_found']}"
    )

    # Step 2: Query PLI similarity for each test system (using batch queries for speed)
    print(f"\nStep 2: Querying PLI similarity (metric: {metric})...")

    results = {}
    batch_size = 100  # Batch queries are ~100x faster than individual queries

    # Build lists for batch processing
    pdb_list = list(test_pdb_to_system.keys())
    system_list = list(test_pdb_to_system.values())

    for i in tqdm(
        range(0, len(system_list), batch_size), desc="Computing PLI similarity"
    ):
        batch_systems = system_list[i : i + batch_size]
        batch_pdbs = pdb_list[i : i + batch_size]

        # Batch query for all systems at once
        batch_results = get_pli_similarity_to_train_batch(
            batch_systems, train_pdb_set, metric=metric
        )

        # Map results back to PDB codes
        for pdb, sys in zip(batch_pdbs, batch_systems):
            results[pdb] = batch_results[sys]

    # For test PDBs not in PLINDER, assign 0 similarity
    for pdb in test_pdbs:
        if pdb not in results:
            results[pdb] = 0.0

    return results


def main():
    """Compute PLI similarities for the current split."""

    parser = argparse.ArgumentParser(description="Compute PLI similarity using PLINDER")
    parser.add_argument(
        "--metric",
        type=str,
        default="pli_unique_qcov",
        choices=["pli_qcov", "pli_unique_qcov"],
        help="PLI metric to use",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(BASE_FOLD) / "plots" / "pli_similarity.json",
        help="Output JSON file for similarity scores",
    )
    parser.add_argument(
        "--test-only", action="store_true", help="Test with a small subset of PDBs"
    )
    parser.add_argument(
        "--no-ccd-matching",
        action="store_true",
        help="Select the first PLINDER system for each PDB ID without matching ligand codes",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Print detailed matching info"
    )
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output path.")

    # Load PDB lists
    train_pdbs, test_pdbs = load_pdb_lists()
    print(f"Loaded {len(train_pdbs)} train PDBs, {len(test_pdbs)} test PDBs")

    if not train_pdbs or not test_pdbs:
        parser.error("Both train and test lists must contain PDB IDs.")
    if args.test_only:
        test_pdbs = test_pdbs[:5]
        train_pdbs = train_pdbs[:20]
        print(f"Test mode: using {len(test_pdbs)} test, {len(train_pdbs)} train PDBs")

    # Compute similarities
    results = compute_max_similarity_per_pdb(
        test_pdbs=test_pdbs,
        train_pdbs=train_pdbs,
        metric=args.metric,
        use_ccd_matching=not args.no_ccd_matching,
        verbose=args.verbose,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)
    print(f"Saved similarities to {args.output}")

    # Print summary
    similarities = list(results.values())
    print("\nResults summary:")
    print(f"  Total test PDBs: {len(results)}")
    print(f"  PDBs with similarity > 0: {sum(1 for s in similarities if s > 0)}")
    print(f"  Mean similarity: {sum(similarities) / len(similarities):.2f}")
    print(f"  Max similarity: {max(similarities):.2f}")
    print(f"  Min similarity: {min(similarities):.2f}")

    # Distribution
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    print("\nSimilarity distribution:")
    for i in range(len(bins) - 1):
        count = sum(1 for s in similarities if bins[i] <= s < bins[i + 1])
        print(f"  [{bins[i]}, {bins[i + 1]}): {count}")
    count_100 = sum(1 for s in similarities if s == 100)
    print(f"  [100]: {count_100}")


if __name__ == "__main__":
    main()
