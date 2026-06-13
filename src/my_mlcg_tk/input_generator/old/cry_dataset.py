"""
Dataset classes for cryptochrome CG model with 
D cofactor.

This module extends mlcg_tk's SampleCollection to handle:
  - CG mapping of the FAD cofactor into 10 beads
  - Bond topology between FAD beads
  - Proper handling of FAD/FAN/FAH redox state names
"""

import mdtraj as md
import pickle
import os
from typing import List, Dict, Tuple, Optional, Union
from copy import deepcopy
import numpy as np
import torch
import warnings

from mlcg.neighbor_list.neighbor_list import make_neighbor_list
from mlcg_tk.input_generator import SampleCollection
from mlcg_tk.input_generator.prior_gen import PriorBuilder
from mlcg_tk.input_generator.utils import (
    get_terminal_atoms,
    get_edges_and_orders,
    map_cg_topology,
)
from .utils import build_bonds_topology


class CRYCollection(SampleCollection):
    """
    SampleCollection for cryptochrome systems with FAD cofactor.

    Differences from the standard SampleCollection:
    - Handles FAD/FAN/FAH residues in the CG mapping
    - Builds FAD internal bond topology
    - Supports virtual atom mapping for FAD beads
    """

    def apply_cg_mapping(
        self,
        cg_atoms: List[str],
        embedding_function: str,
        embedding_dict: str,
        skip_residues: Optional[List[str]] = None,
        virtual_atoms: Optional[List[Dict]] = None,
    ):
        """
        Applies mapping from atomistic to CG representation.

        Parameters
        ----------
        cg_atoms : list of str
            Atom names to preserve (e.g. ["CA"] for protein, plus
            one representative atom per FAD bead).
        embedding_function : str
            Name of the function in embedding_maps to use.
        embedding_dict : str
            Name of the embedding dictionary in embedding_maps.
        skip_residues : list of str, optional
            Residues to skip (e.g. ["ACE", "NME"]).
        virtual_atoms : list of dict, optional
            Virtual atom definitions for FAD beads.
        """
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

        # Build CG mapping matrix
        cg_map = np.zeros((len(cg_atom_idx), self.input_traj.n_atoms))
        cg_map[[i for i in range(len(cg_atom_idx))], cg_atom_idx] = 1

        # Handle virtual atoms (for FAD beads that are centers of mass
        # of multiple atoms)
        if virtual_atoms is not None:
            if isinstance(virtual_atoms, list):
                virtual_atoms_dict = {}
                for item in virtual_atoms:
                    if isinstance(item, dict):
                        if len(item) == 1 and isinstance(
                            list(item.keys())[0], int
                        ):
                            cg_bead_idx = list(item.keys())[0]
                            atom_indices = list(item.values())[0]
                            virtual_atoms_dict[cg_bead_idx] = atom_indices
                        else:
                            cg_bead_idx = (
                                item.get("cg_bead_index")
                                or item.get("cg_bead_idx")
                                or item.get("bead_index")
                            )
                            atom_indices = (
                                item.get("atom_indices")
                                or item.get("atoms")
                                or item.get("atom_list")
                            )
                            if (
                                cg_bead_idx is not None
                                and atom_indices is not None
                            ):
                                virtual_atoms_dict[cg_bead_idx] = atom_indices
                            else:
                                warnings.warn(
                                    f"WARNING: Invalid virtual atom entry: {item}"
                                )
                virtual_atoms = virtual_atoms_dict

            embedding_dict_resolved = self.embedding_dict

            for cg_bead_idx, atom_indices in virtual_atoms.items():
                if cg_bead_idx >= len(cg_atom_idx):
                    warnings.warn(
                        f"WARNING: Virtual atom CG bead index {cg_bead_idx} "
                        f"is out of range."
                    )
                    continue

                invalid_indices = [
                    idx
                    for idx in atom_indices
                    if idx >= self.input_traj.n_atoms
                ]
                if invalid_indices:
                    warnings.warn(
                        f"WARNING: Invalid atom indices {invalid_indices}"
                    )
                    continue

                cg_bead_info = cg_df.iloc[cg_bead_idx]
                cg_bead_name = cg_bead_info["name"]
                cg_bead_res = cg_bead_info["resName"]

                bead_type_num = embedding_dict_resolved.get(cg_bead_res, "?")
                print(
                    f"\nVirtual atom mapping for CG bead {cg_bead_idx} "
                    f"(type {bead_type_num}):"
                )
                print(
                    f"  Initially: atom {cg_bead_name} of residue {cg_bead_res}"
                )

                # Clear original mapping, set equal weights
                cg_map[cg_bead_idx, :] = 0
                n_atoms = len(atom_indices)
                weight = 1.0 / n_atoms

                print(f"  Mapping to {n_atoms} atoms (weight {weight:.4f}):")
                for atom_idx in atom_indices:
                    cg_map[cg_bead_idx, atom_idx] = weight
                    atom_info = self.top_dataframe.iloc[atom_idx]
                    print(
                        f"    - Atom {atom_idx}: {atom_info['name']} "
                        f"({atom_info['resName']})"
                    )

        # Validation
        if virtual_atoms is None:
            if not all([sum(row) == 1 for row in cg_map]):
                warnings.warn("WARNING: Mapping matrix is not unique.")
            if not all([row.tolist().count(1) == 1 for row in cg_map]):
                warnings.warn("WARNING: Mapping matrix is not linear.")
        else:
            if not all([abs(sum(row) - 1.0) < 1e-10 for row in cg_map]):
                warnings.warn("WARNING: Mapping matrix rows don't sum to 1.")

            virtual_bead_indices = set(virtual_atoms.keys())
            for i, row in enumerate(cg_map):
                nonzero_count = np.count_nonzero(row)
                if i in virtual_bead_indices:
                    expected = len(virtual_atoms[i])
                    if nonzero_count != expected:
                        warnings.warn(
                            f"WARNING: Virtual bead {i}: {nonzero_count} "
                            f"nonzero, expected {expected}."
                        )
                else:
                    if nonzero_count != 1:
                        warnings.warn(
                            f"WARNING: Non-virtual bead {i}: {nonzero_count} "
                            f"nonzero, expected 1."
                        )

        self.cg_map = cg_map
        self.N_term = None
        self.C_term = None

    def get_prior_nls(
        self,
        prior_builders: List[PriorBuilder],
        save_nls: bool = True,
        **kwargs,
    ) -> Dict:
        """
        Creates neighbour lists for all prior terms.

        This builds the CG topology bonds:
        1. CA-CA bonds along each protein chain (standard)
        2. FAD internal bead-bead bonds (custom)

        FAD beads are NOT bonded to the protein (non-covalent).
        """
        for prior_builder in prior_builders:
            if getattr(prior_builder, "separate_termini", False):
                prior_builder = get_terminal_atoms(
                    prior_builder,
                    cg_dataframe=self.cg_dataframe,
                    N_term=self.N_term,
                    C_term=self.C_term,
                )

        # Build CG topology with bonds
        cg_top = self.input_traj.atom_slice(
            self.cg_atom_indices
        ).topology

        # Step 1: Add CA-CA bonds along each chain
        for chain in cg_top.chains:
            ch_atoms = list(chain.atoms)
            for i in range(len(ch_atoms) - 1):
                if (
                    ch_atoms[i].name == "CA"
                    and ch_atoms[i + 1].name == "CA"
                ):
                    cg_top.add_bond(ch_atoms[i], ch_atoms[i + 1])

        # Step 2: Add FAD internal bonds
        mod_top = deepcopy(cg_top)
        cg_top = build_bonds_topology(mod_top, top_key='CA_FAD')

        # Get edges and orders for all prior terms
        all_edges_and_orders = get_edges_and_orders(
            prior_builders,
            topology=cg_top,
        )

        tags = [x[0] for x in all_edges_and_orders]
        orders = [x[1] for x in all_edges_and_orders]
        edges = [
            (
                torch.tensor(x[2]).type(torch.LongTensor)
                if isinstance(x[2], np.ndarray)
                else x[2].type(torch.LongTensor)
            )
            for x in all_edges_and_orders
        ]

        prior_nls = {}
        for tag, order, edge in zip(tags, orders, edges):
            nl = make_neighbor_list(tag, order, edge)
            prior_nls[tag] = nl

        if save_nls:
            ofile = os.path.join(
                kwargs["save_dir"],
                f"{self.tag}{self.name}_prior_nls_{kwargs['prior_tag']}.pkl",
            )
            with open(ofile, "wb") as pfile:
                pickle.dump(prior_nls, pfile)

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
