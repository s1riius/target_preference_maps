"""Filter the PDB SEQRES FASTA by the structures used in preprocessing."""

from collections.abc import Iterable
from pathlib import Path

from common_folders import PDBBindFold, PDBfastafile, fullPDBfastafile, pdbbind_pairs


def create_fasta_file(
    pdbcode_list: Iterable[str] | None = None, out_file: str | Path | None = None
) -> None:
    """Keep all matching chains in input order, including multiline sequences."""
    ids = (
        {protein.parent.name.lower() for protein, _ in pdbbind_pairs(Path(PDBBindFold))}
        if pdbcode_list is None
        else {code.lower() for code in pdbcode_list}
    )
    if not ids:
        raise ValueError("No PDBbind structures found. Check TPM_PDBBIND.")

    count = 0
    keep = False
    with (
        open(fullPDBfastafile) as source,
        open(out_file or PDBfastafile, "w") as output,
    ):
        for line in source:
            if line.startswith(">"):
                code = line[1:].split()[0].rsplit("_", 1)[0].lower()
                keep = code in ids
                count += int(keep)
            if keep:
                output.write(line)
    if not count:
        raise ValueError(
            "No matching chains in pdb_seqres.txt. Check the FASTA headers."
        )
    print(f"Wrote {count} chains to {out_file or PDBfastafile}")


if __name__ == "__main__":
    create_fasta_file()
