"""Paths shared by the paper scripts. Run commands from the repository root."""

import os
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_FOLD = f"{ROOT}/"
MAXLEN = 25

PDBBindFold = str(
    Path(os.environ.get("TPM_PDBBIND", ROOT / "PDBBind")).expanduser().resolve()
)
PDBBIND_INDEX = f"{PDBBindFold}/v2020-other-PL/index/INDEX_general_PL.2020"
PATH2DATA = f"{ROOT}/train_data/"
MODEL_FOLD_BASE = f"{ROOT}/models"

PDBfastafile = f"{ROOT}/pdb_bind.fasta"
sortedPDBfastafile = f"{ROOT}/pdb_bind_sorted.fasta"
fullPDBfastafile = f"{ROOT}/pdb_seqres.txt"
CDhitresult = f"{sortedPDBfastafile}.clstr"

TESTSET = f"{ROOT}/test.fasta"
TRAINSET = f"{ROOT}/train.fasta"
TRAINLIST = f"{ROOT}/PDB_bind/train.list"
TESTLIST = f"{ROOT}/PDB_bind/test.list"


def pdbbind_pairs(root: Path) -> Iterator[tuple[Path, Path]]:
    """Use the same set of structures for sequence filtering and preprocessing."""
    for subset in ("refined-set", "v2020-other-PL"):
        for folder in (root / subset).iterdir():
            code = folder.name
            protein = folder / f"{code}_protein.pdb"
            if len(code) == 4 and code.isalnum() and protein.is_file():
                yield protein, folder / f"{code}_ligand.sdf"
