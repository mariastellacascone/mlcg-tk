"""
Utility functions for building CG bond topology with FAD cofactor beads.

The FAD has 10 beads connected sequentially:
  C6 -- N10 -- N5 -- N1 -- C2' -- C5' -- P -- PA -- C3B -- C5A
  (ISO_benz  ISO_N10  ISO_N5  ISO_pyr  RBT   LINK   PF   PA   RIB   ADE)

The FAD is NOT covalently bonded to the protein, so NO bond
connects FAD beads to any protein CA bead.

Bond, angle, and dihedral definitions are INTERNAL to the FAD only.
"""

from copy import deepcopy


# ============================================================
# FAD internal bonds (by representative atom name)
# ============================================================

FAD_BEAD_BONDS_BY_ATOM = [
    ('C6',  'N10'),    # ISO_benz -- ISO_N10
    ('N10', 'N5'),     # ISO_N10  -- ISO_N5
    ('N5',  'N1'),     # ISO_N5   -- ISO_pyr
    ('N1',  "C2'"),    # ISO_pyr  -- RBT
    ("C2'", "C5'"),    # RBT      -- LINK
    ("C5'", 'P'),      # LINK     -- PF
    ('P',   'PA'),     # PF       -- PA
    ('PA',  'C3B'),    # PA       -- RIB
    ('C3B', 'C5A'),    # RIB      -- ADE
]

# ============================================================
# FAD internal angles (excluding quasi-linear ones)
# ============================================================
# Excluded: C2' - C5' - P  (161°, quasi-linear)

FAD_BEAD_ANGLES_BY_ATOM = [
    ('C6',  'N10', 'N5'),     # 130.7°
    ('N10', 'N5',  'N1'),     # 49.0° (ring, small but OK)
    ('N5',  'N1',  "C2'"),    # 137.4°
    ('N1',  "C2'", "C5'"),    # 130.4°
    # SKIPPED: ("C2'", "C5'", 'P')  # 161° quasi-linear!
    ("C5'", 'P',   'PA'),     # 87.6°
    ('P',   'PA',  'C3B'),    # 100.0°
    ('PA',  'C3B', 'C5A'),    # 89.7°
]

# ============================================================
# FAD internal dihedrals (excluding those with quasi-linear angle)
# ============================================================
# Excluded: any dihedral containing the C2'-C5'-P triple
#   N1  - C2' - C5' - P    (contains C2'-C5'-P)
#   C2' - C5' - P   - PA   (contains C2'-C5'-P)

FAD_BEAD_DIHEDRALS_BY_ATOM = [
    ('C6',  'N10', 'N5',  'N1'),     # OK
    ('N10', 'N5',  'N1',  "C2'"),    # OK
    ('N5',  'N1',  "C2'", "C5'"),    # OK
    # SKIPPED: ('N1',  "C2'", "C5'", 'P')    # contains 161° angle
    # SKIPPED: ("C2'", "C5'", 'P',   'PA')   # contains 161° angle
    ("C5'", 'P',   'PA',  'C3B'),    # OK
    ('P',   'PA',  'C3B', 'C5A'),    # OK
]

# Alternative atom names that mdtraj might use
ATOM_NAME_ALTERNATIVES = {
    "C2'": ["C2'", "C2*"],
    "C5'": ["C5'", "C5*"],
}


def _find_fad_atom(fad_atoms_by_name, target_name):
    """Find a FAD atom by name, trying alternatives if needed."""
    if target_name in fad_atoms_by_name:
        return fad_atoms_by_name[target_name]
    alternatives = ATOM_NAME_ALTERNATIVES.get(target_name, [])
    for alt in alternatives:
        if alt in fad_atoms_by_name:
            return fad_atoms_by_name[alt]
    return None


def _get_fad_atoms(cg_top):
    """
    Find all FAD/FAN/FAH atoms in the CG topology.
    Returns a dict: atom_name -> atom object.
    """
    fad_atoms = []
    for atom in cg_top.atoms:
        if atom.residue.name in ('FAD', 'FAN', 'FAH'):
            fad_atoms.append(atom)

    if len(fad_atoms) == 0:
        print("WARNING: No FAD/FAN/FAH beads found in topology!")
        return {}

    print(f"Found {len(fad_atoms)} FAD beads:")
    for a in fad_atoms:
        print(f"  index {a.index}: name='{a.name}', res={a.residue.name}")

    if len(fad_atoms) != 10:
        print(f"WARNING: Expected 10 FAD beads, found {len(fad_atoms)}")

    fad_atoms_by_name = {}
    for atom in fad_atoms:
        fad_atoms_by_name[atom.name] = atom
    return fad_atoms_by_name


def _resolve_atom_group(fad_atoms_by_name, name_tuple):
    """
    Resolve a tuple of atom names to a list of atom indices.
    Returns list of indices or None if any atom is missing.
    """
    indices = []
    for name in name_tuple:
        atom = _find_fad_atom(fad_atoms_by_name, name)
        if atom is None:
            print(f"WARNING: Could not find FAD atom '{name}'. "
                  f"Available: {list(fad_atoms_by_name.keys())}")
            return None
        indices.append(atom.index)
    return indices


def build_bonds_topology(cg_top, top_key='CA_FAD'):
    """
    Adds bonds between FAD CG beads in the coarse-grained topology.

    Parameters
    ----------
    cg_top : mdtraj.Topology
        The CG topology object (already has CA-CA bonds).
    top_key : str
        Identifier for which bond topology to build.

    Returns
    -------
    cg_top : mdtraj.Topology
        Modified topology with FAD bonds added.
    """
    if top_key != 'CA_FAD':
        raise ValueError(f"Unknown topology key: {top_key}")

    fad_atoms_by_name = _get_fad_atoms(cg_top)
    if not fad_atoms_by_name:
        return cg_top

    n_bonds_added = 0
    for name_i, name_j in FAD_BEAD_BONDS_BY_ATOM:
        atom_i = _find_fad_atom(fad_atoms_by_name, name_i)
        atom_j = _find_fad_atom(fad_atoms_by_name, name_j)

        if atom_i is None or atom_j is None:
            continue

        cg_top.add_bond(atom_i, atom_j)
        n_bonds_added += 1
        print(f"  Bond: {name_i} ({atom_i.index}) -- {name_j} ({atom_j.index})")

    print(f"Total FAD bonds added: {n_bonds_added}")
    return cg_top


def get_fad_angle_indices(cg_top):
    """
    Returns the FAD internal angle triplets as a list of [i, j, k].
    Only includes angles that are NOT quasi-linear.
    """
    fad_atoms_by_name = _get_fad_atoms(cg_top)
    if not fad_atoms_by_name:
        return []

    angle_indices = []
    for names in FAD_BEAD_ANGLES_BY_ATOM:
        idx = _resolve_atom_group(fad_atoms_by_name, names)
        if idx is not None:
            angle_indices.append(idx)
            print(f"  Angle: {names[0]} ({idx[0]}) - "
                  f"{names[1]} ({idx[1]}) - {names[2]} ({idx[2]})")

    print(f"Total FAD angles: {len(angle_indices)}")
    return angle_indices


def get_fad_dihedral_indices(cg_top):
    """
    Returns the FAD internal dihedral quadruplets as a list of [i, j, k, l].
    Excludes dihedrals containing the quasi-linear C2'-C5'-P angle.
    """
    fad_atoms_by_name = _get_fad_atoms(cg_top)
    if not fad_atoms_by_name:
        return []

    dihedral_indices = []
    for names in FAD_BEAD_DIHEDRALS_BY_ATOM:
        idx = _resolve_atom_group(fad_atoms_by_name, names)
        if idx is not None:
            dihedral_indices.append(idx)
            print(f"  Dihedral: {names[0]} ({idx[0]}) - {names[1]} ({idx[1]}) - "
                  f"{names[2]} ({idx[2]}) - {names[3]} ({idx[3]})")

    print(f"Total FAD dihedrals: {len(dihedral_indices)}")
    return dihedral_indices
