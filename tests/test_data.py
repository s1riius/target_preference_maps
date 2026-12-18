import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from Bio.PDB import Vector

import create_dataset
import create_fasta
from atomicbins import get_protein_atom_types
from common_folders import ROOT
from ligand_specification import LIGAND_TYPES_WNIL
from preprocess import process_position
from similarity_eval import load_exclusion_list, stratify_by_similarity
from train_model import pad_distances, remove_imbalance


def test_class_indices() -> None:
    assert len(LIGAND_TYPES_WNIL) == 53
    assert [LIGAND_TYPES_WNIL[i] for i in [11, 32, 52]] == ["Car", "O2", "Nil"]
    assert get_protein_atom_types("CD1", "PHE") == 1
    assert get_protein_atom_types("CD1", "ILE") == 0
    assert get_protein_atom_types("OD2", "ASP") == 5


def test_small_neighborhood_and_padding() -> None:
    atoms = {Vector(0, 2, 0): ("CA", "ALA"), Vector(1, 0, 0): ("C", "ALA")}
    vectors = np.array([v.get_array() for v in atoms])
    distances, types = process_position(Vector(0, 0, 0), atoms, vectors, list(atoms))
    assert types == [3, 0]
    padded = pad_distances([distances], length=3)
    np.testing.assert_allclose(
        padded[0], np.array([[0, 0, 1], [0, 2, 0], [0, 0, 0]]) / 15
    )
    with pytest.raises(ValueError, match="two protein atoms"):
        process_position(Vector(0, 0, 0), atoms, vectors[:1], list(atoms)[:1])


@pytest.mark.parametrize("from_array", [False, True])
def test_local_frame_translation_invariance(from_array: bool) -> None:
    offsets = np.array([[1, 0, 0], [2, 0, 1], [0, 3, 0]], dtype=float)
    expected = np.array([[0, 0, 1], [1, 0, 2], [0, 3, 0]]) / 15
    for origin in (np.zeros(3), np.array([100, 50, -20])):
        vectors = offsets + origin
        atoms = {Vector(v): (name, "ALA") for v, name in zip(vectors, ["CA", "N", "O"])}
        distances, types = process_position(
            origin if from_array else Vector(origin),
            atoms,
            vectors,
            list(atoms),
            from_array=from_array,
        )
        assert types == [0, 2, 19]
        np.testing.assert_allclose(distances, expected, atol=1e-12)


def test_target_is_class_zero() -> None:
    x, _, y = remove_imbalance([1, 2, 3], [1, 2, 3], [11, 32, 32], one_vs_all=11)
    assert sorted(y) == [0, 1]
    assert x[y.index(0)] == 1


def test_forced_cluster_and_shared_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(create_dataset, "PDBBindFold", str(tmp_path))
    clusters = {"a": {"1abc", "2bcd"}, "b": {"2bcd", "3cde"}}
    test, train = create_dataset.split_clusters_into_train_test(
        clusters, test_fraction=0, force_test_str="1ABC"
    )
    assert test == {"1abc", "2bcd"}
    assert train == {"3cde"}


def test_archived_exclusions() -> None:
    scores = json.loads((ROOT / "pli_similarity.json").read_text())
    excluded = load_exclusion_list(str(ROOT / "zero_similarity_breakdown.json"))
    assert len(scores) == 4007
    assert len(excluded) == 504
    assert all(scores[code] == 0 for code in excluded)
    assert (
        sum(value == 0 for code, value in scores.items() if code not in excluded) == 574
    )


def test_similarity_boundaries() -> None:
    pdbs = {i: str(i) for i in range(5)}
    scores = dict(zip(pdbs.values(), [0, 30, 50, 70, 100]))
    assert stratify_by_similarity(pdbs, scores) == {
        "0-30": [0],
        "30-50": [1],
        "50-70": [2],
        "70-100": [3, 4],
    }


def test_archived_metrics() -> None:
    data = pd.read_csv(ROOT / "figures/metrics/fig_auc_all_types_data.csv")
    assert data["Atom Type"].nunique() == len(data) == 26
    assert data["Sample Count"].sum() == 460315
    assert round(float(data["AUC"].mean()), 3) == 0.802
    assert round(float(data["F1_Score"].mean()), 3) == 0.751


def test_fasta_matches_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("refined-set", "v2020-other-PL"):
        (tmp_path / name).mkdir()
    folder = tmp_path / "refined-set" / "1abc"
    folder.mkdir()
    (folder / "1abc_protein.pdb").touch()
    source = tmp_path / "seqres.txt"
    source.write_text(
        ">1ABC_A protein\nAA\nBB\n>2def_A protein\nCC\n>1abc_B protein\nDD\n"
    )
    output = tmp_path / "selection.fasta"
    monkeypatch.setattr(create_fasta, "PDBBindFold", str(tmp_path))
    monkeypatch.setattr(create_fasta, "fullPDBfastafile", str(source))
    create_fasta.create_fasta_file(out_file=output)
    assert output.read_text() == ">1ABC_A protein\nAA\nBB\n>1abc_B protein\nDD\n"
