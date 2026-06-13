import mdtraj as md
from mlcg_tk.input_generator import DatasetLoader
import numpy as np
import os
from natsort import natsorted
from glob import glob
from typing import Tuple, Optional, List
from tqdm import tqdm
from mlcg_tk.input_generator.utils import chunker

class test_loader(DatasetLoader):
    """
    Loader object for test simulation dataset
    """

    def get_traj_top(self, name: str, pdb_fn: str):
        """
        For a given name, returns a loaded MDTraj object at the input resolution
        (generally atomistic) as well as the dataframe associated with its topology.

        Parameters
        ----------
        name:
            Name of input sample
        pdb_fn:
            Path to pdb structure file
        """
        pdb = md.load(pdb_fn.format(name))
        aa_traj = pdb.atom_slice(
            [a.index for a in pdb.topology.atoms if a.residue.is_protein or 'FA' in str(a.residue) or 'IS' in str(a.residue)]
        )
        print(aa_traj)
        top_dataframe = aa_traj.topology.to_dataframe()[0]
        return aa_traj, top_dataframe

    def load_coords_forces(
        self,
        base_dir: str,
        name: str,
        stride: int = 1,
        batch: Optional[int] = None,
        n_batches: Optional[int] = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        For a given name, returns np.ndarray's of its coordinates and forces at
        the input resolution (generally atomistic)

        Parameters
        ----------
        base_dir:
            Path to coordinate and force files
        name:
            Name of input sample
        stride : int
            Interval by which to stride loaded data
        batch: int or None
            if trajectories are loaded by batch, indicates the batch index to load
            must be set if n_batches > 1
        n_batches: int
            if greater than 1, divide the total trajectories to load into n_batches chunks
        """
        coords_fns = natsorted(
            glob(
                os.path.join(base_dir, f"coords*.npy")
            )
        )

        forces_fns = natsorted(
            glob(
                os.path.join(base_dir, f"forces*.npy")
            )
        )

        coords_fns = np.array(coords_fns)
        forces_fns = np.array(forces_fns)

        if n_batches > 1:
            assert batch is not None, "batch id must be set if more than 1 batch"
            chunk_ids = chunker(
                [i for i in range(len(coords_fns))], n_batches=n_batches
            )
            coords_fns = coords_fns[np.array(chunk_ids[batch])]
            forces_fns = forces_fns[np.array(chunk_ids[batch])]

        aa_coord_list = []
        aa_force_list = []
        # load the files, checking against the mol dictionary
        for cfn, ffn in tqdm(zip(coords_fns, forces_fns), total=len(coords_fns)):
            force = np.load(ffn)  # in AA
            coord = np.load(cfn)  # in kcal/mol/AA

            assert coord.shape == force.shape
            aa_coord_list.append(coord[::stride])
            aa_force_list.append(force[::stride])
        aa_coords = np.concatenate(aa_coord_list)
        aa_forces = np.concatenate(aa_force_list)
        return aa_coords, aa_forces


