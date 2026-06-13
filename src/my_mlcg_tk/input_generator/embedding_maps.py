"""
Embedding maps for cryptochrome CG model with FAD cofactor.

The FAD cofactor (residue 528) has 3 redox states:
  - FAD  (oxidized)
  - FAN  (radical anionic)
  - FAH  (reduced / protonated)

The cofactor is split into 10 CG beads. Only ISO_N5 changes
between redox states (different protonation at N5), so it gets
3 different embedding indices. All other beads share the same
index across states.
"""

from collections import OrderedDict
from mlcg_tk.input_generator import CGEmbeddingMap


# ============================================================
# 1. Standard amino acid residues (including all variants)
# ============================================================

all_residues = [
    "ALA", "CYS", "ASP", "GLU", "PHE",
    "GLY", "HIS", "ILE", "LYS", "LEU",
    "MET", "ASN", "PRO", "GLN", "ARG",
    "SER", "THR", "VAL", "TRP", "TYR",
    "TRPU", "TRPH",
    "HISE", "HISH", "HISD",
    "ISE", "ISH", "ISD",
    "HSE", "HSD", "HSP",
    "HIE", "HID", "HI+",
]


# ============================================================
# 2. FAD bead definitions
# ============================================================

FAD_BEAD_ATOMS = OrderedDict([
    ('ISO_benz', ['C6', 'C7', 'C8', 'C9', 'C7M', 'C8M']),
    ('ISO_N10',  ['N10', 'C9A', 'C10']),
    ('ISO_N5',   ['N5', 'C4X', 'C5X']),
    ('ISO_pyr',  ['N1', 'C2', 'N3', 'C4', 'O2', 'O4']),
    ('RBT',      ["C1'", "C2'", "C3'", "O2'", "O3'"]),
    ('LINK',     ["C4'", "C5'", "O4'", "O5'"]),
    ('PF',       ['P', 'O1P', 'O2P', 'O3P']),
    ('PA',       ['PA', 'O1A', 'O2A', 'O5B']),
    ('RIB',      ['C5B', 'C4B', 'C3B', 'C2B', 'C1B', 'O4B', 'O2B', 'O3B']),
    ('ADE',      ['N9A', 'C8A', 'N7A', 'C5A', 'C4A', 'N1A', 'C2A', 'N3A', 'C6A', 'N6A']),
])

FAD_RESNAMES = ('FAD', 'FAN', 'FAH')

# Quick lookup: heavy atom name -> bead name
_ATOM_TO_BEAD = {}
for _bead_name, _atom_list in FAD_BEAD_ATOMS.items():
    for _atom in _atom_list:
        _ATOM_TO_BEAD[_atom] = _bead_name

# Hydrogen -> heavy atom parent mapping
H_TO_HEAVY = {
    'H3': 'N3', 'H6': 'C6',
    'H5': 'N5',  # present in reduced states (FAH/FAN with N5 protonated)
    'H71': 'C7M', 'H72': 'C7M', 'H73': 'C7M',
    'H81': 'C8M', 'H82': 'C8M', 'H83': 'C8M',
    'H9': 'C9',
    "H1'": "C1'", "H1''": "C1'",
    "H2'": "C2'", "HO2'": "O2'",
    "H3'": "C3'", "HO3'": "O3'",
    "H4'": "C4'", "HO4'": "O4'",
    "H5'": "C5'", "H5''": "C5'",
    'H5B': 'C5B', 'H5BB': 'C5B',
    'H4B': 'C4B', 'H1B': 'C1B',
    'H8': 'C8A', 'H2': 'C2A',
    'H61': 'N6A', 'H62': 'N6A',
    'H2BB': 'C2B', 'H2B': 'O2B',
    'H3B': 'C3B', 'H3BB': 'O3B',
}


def get_fad_virtual_atoms_from_dataframe(top_dataframe):
    """
    Automatically find FAD atoms in the topology dataframe and group
    them by bead, returning a dict {cg_bead_name: [atomistic_indices]}.

    Works with any PDB regardless of atom numbering.
    Handles different numbers of atoms per bead across redox states
    (e.g. ISO_N5 has 3 atoms in FAD but 4 in FAH due to H5).

    Parameters
    ----------
    top_dataframe : pandas.DataFrame
        The topology dataframe (from mdtraj).

    Returns
    -------
    dict : {bead_name: [list of 0-based atomistic indices]}
    """
    fad_df = top_dataframe[top_dataframe['resName'].isin(FAD_RESNAMES)]

    if len(fad_df) == 0:
        print("WARNING: No FAD/FAN/FAH atoms found in topology dataframe!")
        return {}

    bead_indices = {bead: [] for bead in FAD_BEAD_ATOMS}

    for idx, row in fad_df.iterrows():
        name = row['name']

        if name in _ATOM_TO_BEAD:
            bead_indices[_ATOM_TO_BEAD[name]].append(idx)
        elif name in H_TO_HEAVY:
            parent = H_TO_HEAVY[name]
            if parent in _ATOM_TO_BEAD:
                bead_indices[_ATOM_TO_BEAD[parent]].append(idx)
        elif name == "O5'":
            bead_indices['LINK'].append(idx)
        else:
            print(f"WARNING: Unrecognized FAD atom '{name}' at index {idx}")

    total = sum(len(v) for v in bead_indices.values())
    print(f"FAD virtual atoms: {total} atoms assigned to {len(bead_indices)} beads")
    for bead, indices in bead_indices.items():
        print(f"  {bead:10s}: {len(indices)} atoms")

    return bead_indices


# ============================================================
# 3. Embedding map dictionary
# ============================================================

embedding_map_ca_fad = {
    # Standard amino acids (1-20)
    "ALA": 1, "CYS": 2, "ASP": 3, "GLU": 4, "PHE": 5,
    "GLY": 6, "HIS": 7, "ILE": 8, "LYS": 9, "LEU": 10,
    "NLE": 10,
    "MET": 11, "ASN": 12, "PRO": 13, "GLN": 14, "ARG": 15,
    "SER": 16, "THR": 17, "VAL": 18, "TRP": 19, "TYR": 20,
    # FAD beads - same across all redox states (21-22, 26-32)
    "ISO_benz": 21, "ISO_N10": 22,
    "ISO_pyr": 26, "RBT": 27, "LINK": 28,
    "PF": 29, "PA": 30, "RIB": 31, "ADE": 32,
    # ISO_N5 - different per redox state (23-25)
    "ISO_N5_FAD": 23, "ISO_N5_FAN": 24, "ISO_N5_FAH": 25,
    # TRP variants
    "TRPU": 33, "TRPH": 34,
    # HIS epsilon-protonated
    "HISE": 35, "HIE": 35, "ISE": 35, "HSE": 35,
    # HIS delta-protonated
    "HISD": 36, "HID": 36, "ISD": 36, "HSD": 36,
    # HIS doubly protonated
    "HISH": 37, "HI+": 37, "ISH": 37, "HSP": 37,
}


# ============================================================
# 4. Embedding class
# ============================================================

class CGEmbeddingMapCAFAD(CGEmbeddingMap):
    """CA embedding map extended with FAD cofactor beads."""
    def __init__(self):
        super().__init__(embedding_map_ca_fad)


# ============================================================
# 5. Embedding function
# ============================================================

def embedding_ca_fad(atom_df):
    """
    Maps an atom from the all-atom topology to a CG bead type.

    Parameters
    ----------
    atom_df : dict-like
        Row with keys 'name' and 'resName'.

    Returns
    -------
    int or str
        Embedding integer, or "NA" if not recognized.
    """
    name = atom_df["name"]
    res = atom_df["resName"]

    # Case 1: Standard protein residue -> map by CA
    if res in all_residues or res == "NLE":
        if name == "CA":
            return embedding_map_ca_fad[res]
        else:
            return "NA"

    # Case 2: FAD/FAN/FAH cofactor
    if res in FAD_RESNAMES:
        bead_name = _ATOM_TO_BEAD.get(name, None)

        if bead_name is None:
            if name.startswith("H") or name in H_TO_HEAVY:
                return "NA"
            elif name == "O5'":
                return "NA"
            else:
                print(f"WARNING: Unknown atom '{name}' in residue '{res}'")
                return "NA"

        # ISO_N5 depends on redox state
        if bead_name == "ISO_N5":
            state_key = f"ISO_N5_{res}"
            atom_type = embedding_map_ca_fad[state_key]
            print(f"Atom {name} of {res} -> bead {state_key} (type {atom_type})")
            return atom_type

        atom_type = embedding_map_ca_fad[bead_name]
        print(f"Atom {name} of {res} -> bead {bead_name} (type {atom_type})")
        return atom_type

    # Case 3: Unknown residue
    return "NA"
