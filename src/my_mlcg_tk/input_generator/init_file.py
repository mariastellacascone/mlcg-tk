"""
my_mlcg_tk.input_generator - Custom CG mapping for cryptochrome + FAD.
"""

from .embedding_maps import (
    CGEmbeddingMapCAFAD,
    embedding_ca_fad,
    embedding_map_ca_fad,
    FAD_BEAD_ATOMS,
)
from .cry_dataset import CRYCollection, RawDataset
from .utils import build_bonds_topology
