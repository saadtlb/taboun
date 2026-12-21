"""Lightweight neural inference and board encoding for the 1.x lineage.

Everything in this package uses only Python, ``python-chess`` and ``numpy``,
so the UCI engine and interactive server never depend on PyTorch.
"""

from src.nn.encoding import (
    DEFAULT_WDL_SCALE,
    MAX_ACTIVE_FEATURES,
    NUM_FEATURES,
    active_features,
    cp_to_wdl,
    encode_fen,
    wdl_to_cp,
)
from src.nn.mlp import SparseMLP
from src.nn.weights import DEFAULT_HF_REPO, WEIGHTS_DIR, default_weights_path, resolve_weights_path

__all__ = [
    "DEFAULT_HF_REPO",
    "DEFAULT_WDL_SCALE",
    "MAX_ACTIVE_FEATURES",
    "NUM_FEATURES",
    "SparseMLP",
    "WEIGHTS_DIR",
    "active_features",
    "cp_to_wdl",
    "default_weights_path",
    "encode_fen",
    "resolve_weights_path",
    "wdl_to_cp",
]
