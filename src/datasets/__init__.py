"""
ECG dataset package initialization and registration.
"""

from ..registry import register_dataset, register_dataset_builder

# Import datasets AND collate function
from .ecg import (
    ECGBaseDataset,
    PTBXLDataset,
    CPSC2018Dataset,
    G12ECDataset,
    ecg_collate_fn, 
)

# Import builder (auto-register side-effect)
from . import ecg_builder

# Register dataset classes
# (These keys match the ones used in ecg_builder.py DATASET_MAP)
register_dataset("ecg_base")(ECGBaseDataset)
register_dataset("ptbxl")(PTBXLDataset)
register_dataset("cpsc")(CPSC2018Dataset)
register_dataset("g12ec")(G12ECDataset)



__all__ = [
    "ECGBaseDataset",
    "PTBXLDataset",
    "CPSC2018Dataset",
    "G12ECDataset",
    "ecg_collate_fn", 
]