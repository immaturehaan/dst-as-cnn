"""
dst_conv -- Dempster-Shafer evidence combination as convolutional networks.

"""

from .bpa import (
    mask_to_subset,
    probs_to_bpa,
    random_bpa,
    softmax_to_bpa,
    subset_to_mask,
    validate_bpa,
)
from .conv1d import (
    DSTConv1d,
    ForwardNetwork,
    SubtractionNetwork,
    combine_sequential,
    dempster_normalize,
)
from .conv2d import DSTConv2d, h2d
from .decision import decide, pignistic, pignistic_tables
from . import rules

__version__ = "1.0.0"

__all__ = [
    # operators
    "DSTConv1d",
    "DSTConv2d",
    "ForwardNetwork",
    "SubtractionNetwork",
    # combination
    "dempster_normalize",
    "combine_sequential",
    "rules",
    "h2d",
    # mass functions
    "softmax_to_bpa",
    "probs_to_bpa",
    "random_bpa",
    "validate_bpa",
    "mask_to_subset",
    "subset_to_mask",
    # decision
    "pignistic",
    "pignistic_tables",
    "decide",
    "__version__",
]
