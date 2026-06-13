"""
Utility functions for building CG bond topology with FAD cofactor beads.

The FAD has 10 beads connected sequentially:
  ISO_benz - ISO_N10 - ISO_N5 - ISO_pyr - RBT - LINK - PF - PA - RIB - ADE
        (ring part)            (tail part)

The FAD is NOT covalently bonded to the protein, so no bond
connects the FAD beads to any CA bead.
"""

from copy import deepcopy


# ============================================================
# FAD bead connectivity (sequential chain of 10 beads)
# ============================================================
#
# The beads are connected in a linear chain following the
# chemical structure of FAD:
#
#   ISO_benz -- ISO_N10 -- ISO_N5 -- ISO_pyr
#        (isoalloxazine ring)
#                                       |
#                                      RBT
#                                       |
#                                     LINK
#                                       |
#                                      PF
#                                       |
#                                      PA
#                                       |
#                                     RIB
#                                       |
#                                     ADE
#

# Ordered list of FAD bead names as they appear in the CG topology.
# This order must match the order in which atoms are selected by
# the CG mapping (i.e. the order in FAD_BEAD_ATOMS in embedding_maps.py).
FAD_BEAD_ORDER = [
    'ISO_benz', 'ISO_N10', 'ISO_N5', 'ISO_pyr',
    'RBT', 'LINK', 'PF', 'PA', 'RIB', 'ADE'
]

# Pairs of consecutive beads that should be bonded.
# Each tuple is (bead_i, bead_j) meaning there's a bond between them.
FAD_BEAD_BONDS = [
    ('ISO_benz', 'ISO_N10'),
    ('ISO_N10',  'ISO_N5'),
    ('ISO_N5',   'ISO_pyr'),
    ('ISO_pyr',  'RBT'),
    ('RBT',      'LINK'),
    ('LINK',     'PF'),
    ('PF',       'PA'),
    ('PA',       'RIB'),
    ('RIB',      'ADE'),
]


def build_bonds_topology(cg_top, top_key='CA_FAD'):
    """
    Adds bonds between FAD CG beads in the coarse-grained topology.

    The protein CA-CA bonds are already added by the standard mlcg_tk
    pipeline (sequential CA atoms in each chain). This function adds
    the internal FAD bead-bead bonds.

    Parameters
    ----------
    cg_top : mdtraj.Topology
        The CG topology object (already has CA-CA bonds).
    top_key : str
        Identifier for which bond topology to build.
        Currently only 'CA_FAD' is supported.

    Returns
    -------
    cg_top : mdtraj.Topology
        Modified topology with FAD bonds added.
    """
    if top_key != 'CA_FAD':
        raise ValueError(f"Unknown topology key: {top_key}")

    atoms = list(cg_top.atoms)

    # Find FAD bead atoms by checking if their residue name is FAD/FAN/FAH
    fad_atoms = []
    for atom in atoms:
        if atom.residue.name in ('FAD', 'FAN', 'FAH'):
            fad_atoms.append(atom)

    if len(fad_atoms) == 0:
        print("WARNING: No FAD/FAN/FAH beads found in topology!")
        return cg_top

    if len(fad_atoms) != 10:
        print(f"WARNING: Expected 10 FAD beads, found {len(fad_atoms)}")
        print(f"  Found: {[(a.name, a.residue.name) for a in fad_atoms]}")

    # Build a lookup: bead_name -> atom object
    # We match by index position (the beads appear in the order of FAD_BEAD_ORDER)
    # OR by atom name if the names match the bead names
    fad_atom_by_name = {}
    for atom in fad_atoms:
        fad_atom_by_name[atom.name] = atom

    # Add bonds between consecutive FAD beads
    n_bonds_added = 0
    for bead_i, bead_j in FAD_BEAD_BONDS:
        atom_i = fad_atom_by_name.get(bead_i, None)
        atom_j = fad_atom_by_name.get(bead_j, None)

        if atom_i is None:
            # Try matching by position if names don't match
            # (the CG atom might keep the original heavy atom name)
            print(f"WARNING: Could not find bead '{bead_i}' by name. "
                  f"Available: {list(fad_atom_by_name.keys())}")
            continue
        if atom_j is None:
            print(f"WARNING: Could not find bead '{bead_j}' by name. "
                  f"Available: {list(fad_atom_by_name.keys())}")
            continue

        cg_top.add_bond(atom_i, atom_j)
        n_bonds_added += 1
        print(f"  Bond added: {bead_i} ({atom_i.index}) -- {bead_j} ({atom_j.index})")

    print(f"Total FAD bonds added: {n_bonds_added}")
    return cg_top
