"""
Dataset classes for cryptochrome CG model with FAD cofactor.

Strategy for CG mapping:
  - apply_cg_mapping: standard slice mapping + virtual atoms for FAD beads
    (center of mass of heavy atoms in each bead, following the supervisor's
    PYPCollection pattern). Optionally includes H5 for protonated states.

Strategy for prior neighbour lists:
  - Bonds: full topology (CA-CA + FAD internal)
  - Angles: protein-only topology (remapped) + FAD angles added manually
  - Non-bonded: full topology, receiving all bond_edges and angle_edges
  - Dihedrals: protein-only topology (remapped) + FAD dihedrals added manually
"""

import mdtraj as md
import pickle
import os
from typing import List, Dict, Tuple, Optional, Union
from copy import deepcopy
import numpy as np
import torch
import warnings
import time

from mlcg.neighbor_list.neighbor_list import make_neighbor_list
from mlcg_tk.input_generator import SampleCollection
from mlcg_tk.input_generator.prior_gen import PriorBuilder
from mlcg_tk.input_generator.utils import (
    get_terminal_atoms,
    get_edges_and_orders,
    map_cg_topology,
)
from .utils import (
    build_bonds_topology,
    get_fad_angle_indices,
    get_fad_dihedral_indices,
)
from .embedding_maps import (
    FAD_BEAD_ATOMS,
    FAD_RESNAMES,
    get_fad_virtual_atoms_from_dataframe,
)

# Bead FAD che restano su atomo rappresentativo (no virtual atoms)
FAD_BEADS_NO_VIRTUAL = {} #'ISO_benz',  'ISO_N10',  'ISO_N5',  'ISO_pyr', 'RBT', 'LINK', 'PF', 'PA',  'RIB', 'ADE'}

class CRYCollection(SampleCollection):
    """
    SampleCollection for cryptochrome systems with FAD cofactor.
    """

    def apply_cg_mapping(
        self,
        cg_atoms: List[str],
        embedding_function: str,
        embedding_dict: str,
        skip_residues: Optional[List[str]] = None,
        fad_virtual_atoms: bool = True,
        fad_heavy_only: bool = True,
        fad_include_h5: bool = True,
    ):
        """
        Applies CG mapping, then optionally modifies the mapping matrix for
        FAD beads to use center-of-mass (virtual atoms) instead of single
        representative atoms.

        This follows the same pattern as the supervisor's PYPCollection:
        1. Call standard apply_cg_mapping (builds cg_map with 1-to-1 mapping)
        2. If fad_virtual_atoms is True:
           a. Find FAD bead indices in the CG dataframe
           b. For each FAD bead, replace the 1-to-1 mapping with equal weights
              over all atoms belonging to that bead

        Parameters
        ----------
        cg_atoms : List[str]
            CG atom names.
        embedding_function : str
            Embedding function name.
        embedding_dict : str
            Embedding dictionary (evaluated as Python expression).
        skip_residues : Optional[List[str]]
            Residues to skip in CG mapping.
        fad_virtual_atoms : bool, default False
            If True, FAD beads are mapped to the center-of-mass of their
            constituent atoms (virtual atom mapping).
            If False, each FAD bead stays on its single representative atom
            (standard 1-to-1 mapping).
        fad_heavy_only : bool, default True
            Only used when fad_virtual_atoms is True.
            If True, FAD bead center-of-mass uses only heavy atoms
            (non-hydrogen), with the possible exception of H5.
            If False, all atoms (including hydrogens) are used.
        fad_include_h5 : bool, default True
            Only used when fad_virtual_atoms is True and fad_heavy_only is True.
            If True, H5 is included in the center-of-mass calculation for the
            bead containing N5 (relevant for protonated/semiquinone state).
        """
        # Store flags for reproducibility / inspection
        self.fad_virtual_atoms = fad_virtual_atoms
        self.fad_heavy_only = fad_heavy_only
        self.fad_include_h5 = fad_include_h5

        # Step 1: Standard CG mapping (from SampleCollection)
        if isinstance(embedding_dict, str):
            self.embedding_dict = eval(embedding_dict)

        self.top_dataframe = self.top_dataframe.apply(
            map_cg_topology,
            axis=1,
            cg_atoms=cg_atoms,
            embedding_function=embedding_function,
            skip_residues=skip_residues,
        )

        cg_df = deepcopy(
            self.top_dataframe.loc[self.top_dataframe["mapped"] == True]
        )
        cg_atom_idx = cg_df.index.values.tolist()
        self.cg_atom_indices = cg_atom_idx

        cg_df.index = [i for i in range(len(cg_df.index))]
        cg_df.serial = [i + 1 for i in range(len(cg_df.index))]

        # Shift resSeq to avoid mdtraj bug with homo-dimers
        cg_df.resSeq = [
            cg_df.resSeq[i]
            + cg_df.value_counts("chainID")[0 : cg_df.chainID[i]].sum()
            for i in range(len(cg_df.resSeq))
        ]

        self.cg_dataframe = cg_df

        # Build standard 1-to-1 CG mapping matrix
        cg_map = np.zeros((len(cg_atom_idx), self.input_traj.n_atoms))
        cg_map[[i for i in range(len(cg_atom_idx))], cg_atom_idx] = 1

        # Step 2: Optionally apply virtual atom mapping for FAD beads
        if fad_virtual_atoms:
            fad_bead_atoms = get_fad_virtual_atoms_from_dataframe(
                self.top_dataframe
            )

            if fad_bead_atoms:
                # Step 3: Find which CG bead indices correspond to FAD beads
                fad_cg_beads = {}
                for cg_idx, row in cg_df.iterrows():
                    if row['resName'] in FAD_RESNAMES:
                        atom_name = row['name']
                        fad_cg_beads[atom_name] = cg_idx

                print(f"\nFAD CG bead indices: {fad_cg_beads}")
                print(f"FAD mapping: virtual_atoms=True, "
                      f"heavy_only={fad_heavy_only}, "
                      f"include_h5={fad_include_h5}")

                for atom_name, cg_bead_idx in fad_cg_beads.items():
                    bead_name = None
                    for bn, heavy_atoms in FAD_BEAD_ATOMS.items():
                        if atom_name in heavy_atoms:
                            bead_name = bn
                            break

                    if bead_name is None:
                        print(f"WARNING: CG atom '{atom_name}' not found "
                              f"in any FAD bead definition")
                        continue

                    if bead_name in FAD_BEADS_NO_VIRTUAL:
                        print(f"  Bead {cg_bead_idx} ({bead_name}): "
                              f"kept on representative atom {atom_name}")
                        continue

                    atom_indices = fad_bead_atoms.get(bead_name, [])
                    if len(atom_indices) == 0:
                        print(f"WARNING: No atoms found for bead "
                              f"'{bead_name}'")
                        continue

                    invalid = [i for i in atom_indices
                               if i >= self.input_traj.n_atoms]
                    if invalid:
                        warnings.warn(
                            f"WARNING: Invalid atom indices {invalid} "
                            f"for bead '{bead_name}'"
                        )
                        continue

                    if fad_heavy_only:
                        filtered_indices = self._filter_fad_bead_atoms(
                            atom_indices, bead_name, fad_include_h5
                        )
                    else:
                        filtered_indices = atom_indices

                    if len(filtered_indices) == 0:
                        warnings.warn(
                            f"WARNING: No atoms remaining after filtering "
                            f"for bead '{bead_name}'"
                        )
                        continue

                    cg_map[cg_bead_idx, :] = 0

                    n_atoms = len(filtered_indices)
                    weight = 1.0 / n_atoms

                    for atom_idx in filtered_indices:
                        cg_map[cg_bead_idx, atom_idx] = weight

                    n_excluded = len(atom_indices) - len(filtered_indices)
                    filter_info = (f", {n_excluded} H excluded"
                                   if n_excluded > 0 else "")
                    print(f"  Virtual atom: CG bead {cg_bead_idx} "
                          f"({bead_name}, rep={atom_name}) -> "
                          f"{n_atoms} atoms, weight={weight:.4f}"
                          f"{filter_info}")

                # Validation for virtual atom mapping
                virtual_bead_indices = set(fad_cg_beads.values())

                if not all(
                    [abs(sum(row) - 1.0) < 1e-10 for row in cg_map]
                ):
                    warnings.warn(
                        "WARNING: Mapping matrix rows don't sum to 1."
                    )

                for i, row in enumerate(cg_map):
                    nonzero_count = np.count_nonzero(row)
                    if i in virtual_bead_indices:
                        if nonzero_count == 0:
                            warnings.warn(
                                f"WARNING: Virtual bead {i}: "
                                f"no nonzero entries."
                            )
                    else:
                        if nonzero_count != 1:
                            warnings.warn(
                                f"WARNING: Non-virtual bead {i}: "
                                f"{nonzero_count} nonzero, expected 1."
                            )
            else:
                print("\nNo FAD bead atoms found — virtual atom mapping "
                      "requested but not applied.")
        else:
            # No virtual atoms — standard 1-to-1 validation
            print("\nFAD mapping: virtual_atoms=False "
                  "(standard representative atom mapping)")
            if not all([sum(row) == 1 for row in cg_map]):
                warnings.warn("WARNING: Mapping matrix is not unique.")
            if not all([row.tolist().count(1) == 1 for row in cg_map]):
                warnings.warn("WARNING: Mapping matrix is not linear.")

        self.cg_map = cg_map
        self.N_term = None
        self.C_term = None
        print(f"[CRYCollection] apply_cg_mapping DONE — "
              f"cg_map shape: {cg_map.shape}, "
              f"virtual_atoms={self.fad_virtual_atoms}")

    def _filter_fad_bead_atoms(
        self,
        atom_indices: List[int],
        bead_name: str,
        include_h5: bool,
    ) -> List[int]:
        """
        Filter FAD bead atom indices to keep only heavy atoms (non-hydrogen),
        with an optional exception for H5.

        Heavy atom definition: element.symbol != 'H' (via mdtraj topology).
        Falls back to atom.name.startswith('H') if element info is missing.
        """
        filtered = []
        topology = self.input_traj.topology

        for idx in atom_indices:
            atom = topology.atom(idx)
            element = atom.element

            is_hydrogen = (
                element is not None and element.symbol == 'H'
            ) or atom.name.startswith('H')

            if not is_hydrogen:
                filtered.append(idx)
            elif include_h5 and atom.name == 'H5':
                filtered.append(idx)
                print(f"    Including H5 (index {idx}) in bead '{bead_name}'")

        return filtered

    # ================================================================
    # Protein-only sub-topology builder
    # ================================================================

    def _build_protein_only_topology(self, cg_top_full):
        """
        Build a protein-only sub-topology with only CA atoms.
        Returns the sub-topology and the index mapping.
        """
        atoms = list(cg_top_full.atoms)

        protein_ca_indices = []
        for atom in atoms:
            if atom.name == "CA" and atom.residue.name not in FAD_RESNAMES:
                protein_ca_indices.append(atom.index)

        protein_top = md.Topology()

        current_chain_id = None
        current_chain = None
        sub_to_full = {}
        prev_atom = None
        prev_chain_id = None

        for sub_idx, full_idx in enumerate(protein_ca_indices):
            full_atom = atoms[full_idx]
            chain_id = full_atom.residue.chain.index

            if chain_id != current_chain_id:
                current_chain = protein_top.add_chain()
                current_chain_id = chain_id
                prev_atom = None

            res = protein_top.add_residue(
                full_atom.residue.name,
                current_chain,
                resSeq=full_atom.residue.resSeq,
            )
            new_atom = protein_top.add_atom('CA', md.element.carbon, res)
            sub_to_full[sub_idx] = full_idx

            if prev_atom is not None and chain_id == prev_chain_id:
                protein_top.add_bond(prev_atom, new_atom)

            prev_atom = new_atom
            prev_chain_id = chain_id

        return protein_top, sub_to_full, protein_ca_indices

    def _remap_edges(self, edges, sub_to_full):
        """Remap edge indices from sub-topology to full topology."""
        if isinstance(edges, np.ndarray):
            remapped = edges.copy()
        else:
            remapped = edges.clone().numpy() if hasattr(edges, 'clone') else np.array(edges)

        for i in range(remapped.shape[0]):
            for j in range(remapped.shape[1]):
                old_idx = int(remapped[i, j])
                remapped[i, j] = sub_to_full[old_idx]

        return remapped

    # ================================================================
    # Prior neighbour lists
    # ================================================================

    def get_prior_nls(
        self,
        prior_builders: List[PriorBuilder],
        save_nls: bool = True,
        **kwargs,
    ) -> Dict:
        """
        Creates neighbour lists for all prior terms.
        """
        print(f"[CRYCollection] get_prior_nls STARTED")
        t0 = time.time()

        for prior_builder in prior_builders:
            if getattr(prior_builder, "separate_termini", False):
                prior_builder = get_terminal_atoms(
                    prior_builder,
                    cg_dataframe=self.cg_dataframe,
                    N_term=self.N_term,
                    C_term=self.C_term,
                )

        # ---- Build full CG topology ----
        cg_top_full = self.input_traj.atom_slice(
            self.cg_atom_indices
        ).topology

        atoms = list(cg_top_full.atoms)

        n_protein = sum(1 for a in atoms if a.name == "CA" and
                        a.residue.name not in FAD_RESNAMES)
        n_fad = sum(1 for a in atoms if a.residue.name in FAD_RESNAMES)
        print(f"Protein CA beads: {n_protein}")
        print(f"FAD beads: {n_fad}")

        # Add CA-CA bonds
        for chain in cg_top_full.chains:
            ch_atoms = list(chain.atoms)
            for i in range(len(ch_atoms) - 1):
                if (ch_atoms[i].name == "CA" and
                    ch_atoms[i + 1].name == "CA"):
                    cg_top_full.add_bond(ch_atoms[i], ch_atoms[i + 1])

        # Add FAD internal bonds
        cg_top_full = build_bonds_topology(
            deepcopy(cg_top_full), top_key='CA_FAD'
        )

        # ---- Build protein-only sub-topology ----
        protein_top, sub_to_full, protein_ca_indices = \
            self._build_protein_only_topology(cg_top_full)

        print(f"\nProtein-only topology: {protein_top.n_atoms} atoms, "
              f"{protein_top.n_bonds} bonds")
        print(f"[TIMING] Topology setup: {time.time() - t0:.1f}s")

        # ---- Classify builders ----
        bond_builders = [pb for pb in prior_builders if pb.type == "bonds"]
        angle_builders = [pb for pb in prior_builders if pb.type == "angles"]
        nonbonded_builders = [pb for pb in prior_builders if pb.type == "non_bonded"]
        dihedral_builders = [pb for pb in prior_builders if pb.type == "dihedrals"]

        print(f"\nBuilders: {len(bond_builders)} bond, {len(angle_builders)} angle, "
              f"{len(nonbonded_builders)} non-bonded, {len(dihedral_builders)} dihedral")

        all_edges_and_orders = []
        all_bond_edges = []
        all_angle_edges = []

        # ---- 1. BONDS: full topology ----
        t1 = time.time()
        for pb in bond_builders:
            eo = pb.build_nl(cg_top_full)
            if isinstance(eo, list):
                all_edges_and_orders.extend(eo)
                all_bond_edges.extend([p[2] for p in eo])
            else:
                all_edges_and_orders.append(eo)
                all_bond_edges.append(eo[2])

        n_bond_entries = sum(
            e.shape[1] if hasattr(e, 'shape') and len(e.shape) > 1 else 0
            for e in all_bond_edges
        )
        print(f"  Bonds: {n_bond_entries} entries (full topology)")
        print(f"  [TIMING] Bonds: {time.time() - t1:.1f}s")

        # ---- 2. ANGLES: protein-only + FAD angles ----
        t2 = time.time()
        protein_angle_edges_list = []
        for pb in angle_builders:
            eo = pb.build_nl(protein_top)
            if isinstance(eo, list):
                for tag, order, edges in eo:
                    remapped = self._remap_edges(edges, sub_to_full)
                    all_edges_and_orders.append((tag, order, remapped))
                    protein_angle_edges_list.append(remapped)
                    all_angle_edges.append(remapped)
            else:
                tag, order, edges = eo
                remapped = self._remap_edges(edges, sub_to_full)
                all_edges_and_orders.append((tag, order, remapped))
                protein_angle_edges_list.append(remapped)
                all_angle_edges.append(remapped)

        n_protein_angles = sum(
            e.shape[1] if hasattr(e, 'shape') and len(e.shape) > 1 else 0
            for e in protein_angle_edges_list
        )
        print(f"  Protein angles: {n_protein_angles} entries (remapped)")

        # Add FAD internal angles
        fad_angles = get_fad_angle_indices(cg_top_full)
        if fad_angles:
            fad_angle_array = np.array(fad_angles).T
            all_angle_edges.append(fad_angle_array)

            angle_tag = None
            for idx, (tag, order, edges) in enumerate(all_edges_and_orders):
                if 'angle' in tag:
                    angle_tag = tag
                    combined = np.concatenate([edges, fad_angle_array], axis=1)
                    all_edges_and_orders[idx] = (tag, order, combined)
                    print(f"  FAD angles: {len(fad_angles)} entries added to '{tag}'")
                    break
            if angle_tag is None:
                all_edges_and_orders.append(('angles', 3, fad_angle_array))
                print(f"  FAD angles: {len(fad_angles)} entries (new 'angles' prior)")
        print(f"  [TIMING] Angles: {time.time() - t2:.1f}s")

        # ---- 3. NON-BONDED: full topology with all edges ----
        t3 = time.time()
        if len(all_bond_edges) != 0:
            all_bond_edges_concat = np.concatenate(all_bond_edges, axis=1)
        else:
            all_bond_edges_concat = []

        if len(all_angle_edges) != 0:
            all_angle_edges_concat = np.concatenate(all_angle_edges, axis=1)
        else:
            all_angle_edges_concat = []

        for pb in nonbonded_builders:
            eo = pb.build_nl(
                cg_top_full,
                bond_edges=all_bond_edges_concat,
                angle_edges=all_angle_edges_concat,
            )
            if isinstance(eo, list):
                all_edges_and_orders.extend(eo)
                for tag, order, edges in eo:
                    n = edges.shape[1] if hasattr(edges, 'shape') and len(edges.shape) > 1 else 0
                    print(f"  Non-bonded '{tag}': {n} entries")
            else:
                all_edges_and_orders.append(eo)
                tag, order, edges = eo
                n = edges.shape[1] if hasattr(edges, 'shape') and len(edges.shape) > 1 else 0
                print(f"  Non-bonded '{tag}': {n} entries")
        print(f"  [TIMING] Non-bonded: {time.time() - t3:.1f}s")

        # ---- 4. DIHEDRALS: protein-only + FAD dihedrals ----
        t4 = time.time()
        for pb in dihedral_builders:
            eo = pb.build_nl(protein_top)
            if isinstance(eo, list):
                for tag, order, edges in eo:
                    remapped = self._remap_edges(edges, sub_to_full)
                    all_edges_and_orders.append((tag, order, remapped))
                    n = remapped.shape[1] if len(remapped.shape) > 1 else 0
                    print(f"  Dihedral '{tag}': {n} entries (remapped)")
            else:
                tag, order, edges = eo
                remapped = self._remap_edges(edges, sub_to_full)
                all_edges_and_orders.append((tag, order, remapped))
                n = remapped.shape[1] if len(remapped.shape) > 1 else 0
                print(f"  Dihedral '{tag}': {n} entries (remapped)")

        # Add FAD internal dihedrals
        fad_dihedrals = get_fad_dihedral_indices(cg_top_full)
        if fad_dihedrals:
            fad_dih_array = np.array(fad_dihedrals).T

            dih_tag = None
            for idx, (tag, order, edges) in enumerate(all_edges_and_orders):
                if 'dihedral' in tag:
                    dih_tag = tag
                    combined = np.concatenate([edges, fad_dih_array], axis=1)
                    all_edges_and_orders[idx] = (tag, order, combined)
                    print(f"  FAD dihedrals: {len(fad_dihedrals)} entries added to '{tag}'")
                    break
            if dih_tag is None:
                all_edges_and_orders.append(('fad_dihedrals', 4, fad_dih_array))
                print(f"  FAD dihedrals: {len(fad_dihedrals)} entries (new prior)")
        print(f"  [TIMING] Dihedrals: {time.time() - t4:.1f}s")

        # ---- Build neighbour lists ----
        t5 = time.time()
        prior_nls = {}
        for tag, order, edges in all_edges_and_orders:
            if isinstance(edges, np.ndarray):
                edges_tensor = torch.tensor(edges).type(torch.LongTensor)
            else:
                edges_tensor = edges.type(torch.LongTensor)
            nl = make_neighbor_list(tag, order, edges_tensor)
            prior_nls[tag] = nl
        print(f"  [TIMING] Build NLs: {time.time() - t5:.1f}s")

        # ---- Save ----
        if save_nls:
            ofile = os.path.join(
                kwargs["save_dir"],
                f"{self.tag}{self.name}_prior_nls_{kwargs['prior_tag']}.pkl",
            )
            with open(ofile, "wb") as pfile:
                pickle.dump(prior_nls, pfile)
            print(f"\nSaved prior NLs to {ofile}")

        print(f"[TIMING] Total get_prior_nls: {time.time() - t0:.1f}s")
        return prior_nls


class RawDataset:
    """
    Generates a list of CRYCollection samples for a dataset.
    """

    def __init__(
        self, dataset_name: str, names: List[str], tag: str
    ) -> None:
        self.dataset_name = dataset_name
        self.names = names
        self.tag = tag
        self.dataset = []
        for name in names:
            data_samples = CRYCollection(
                name=name,
                tag=tag,
            )
            self.dataset.append(data_samples)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __len__(self):
        return len(self.dataset)
