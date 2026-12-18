"""Protein atom classes used by the paper model."""

import re


def get_protein_atom_types(atom: str, resid: str | None = None) -> int:
    """Map a PDB atom name and residue to its embedding index.

    Numbered variants share a class. Unmatched combinations use class zero.
    """
    match = re.match("[A-Z]+", atom)
    if match is None:
        raise ValueError(f"Invalid protein atom name: {atom!r}")
    atom = match.group()
    if resid is not None:
        if atom in {"CA", "CB"}:
            return 0
        elif atom == "C":
            return 3
        elif atom == "CG":
            if resid in {
                "GLN",
                "GLU",
                "ILE",
                "LEU",
                "LYS",
                "MET",
                "PRO",
                "THR",
                "VAL",
                "ARG",
            }:
                return 0
            elif resid in {"PHE", "TYR", "TRP", "HIS"}:
                return 1
            elif resid == "ASN":
                return 10
            elif resid == "ASP":
                return 11
        elif atom == "CD":
            if resid in {"ARG", "ILE", "LEU", "LYS", "PRO"}:
                return 0
            elif resid == "GLN":
                return 10
            elif resid == "GLU":
                return 11
            elif resid in {"PHE", "TYR", "TRP", "HIS"}:
                return 1
        elif atom == "CE":
            if resid in {"HIS", "PHE", "TRP", "TYR"}:
                return 1
            elif resid in {"LYS", "MET"}:
                return 0
        elif atom == "CZ":
            if resid in {"PHE", "TRP", "TYR"}:
                return 1
            elif resid == "ARG":
                return 15
        elif atom == "CH":
            return 1
        elif atom == "SG":
            return 14
        elif atom == "SD":
            return 13
        elif atom == "O":
            return 19
        elif atom == "OD":
            if resid == "ASN":
                return 7
            elif resid == "ASP":
                return 5
        elif atom == "OG":
            return 4
        elif atom == "OE":
            if resid == "GLN":
                return 7
            elif resid == "GLU":
                return 5
        elif atom == "OH":
            return 6
        elif atom == "N":
            return 2
        elif atom == "NE":
            if resid == "ARG":
                return 17
            elif resid == "HIS":
                return 16
            elif resid == "TRP":
                return 12
            elif resid == "GLN":
                return 8
        elif atom == "NH":
            return 18
        elif atom == "ND":
            if resid == "ASN":
                return 8
            elif resid == "HIS":
                return 16
        elif atom == "NZ":
            return 18
    elif atom == "O":
        return 20
    return 0
