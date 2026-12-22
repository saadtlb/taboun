"""Taboun1_2: Taboun1_1's search with a two-perspective NNUE and phase buckets.

One change. The single-perspective MLP of 1.1 is replaced by a two-perspective
NNUE with SCReLU activation and 8 piece-count output buckets, trained with
horizontal mirroring on 8 million quiet positions, see
src/evaluation/nnue_evaluation_function.py and src/training/train_1_2.py. The
search, move ordering, transposition table, time management and opening book
are untouched.

The weights are read from data/weights/taboun1_2/taboun1_2.npz at the first evaluation.
"""

from src.bot.taboun1_1 import Taboun1_1
from src.evaluation.nnue_evaluation_function import evaluate_nnue


class Taboun1_2(Taboun1_1):
    """1.1 search, two-perspective NNUE with phase buckets."""

    lineage = "neural"

    evaluate = staticmethod(evaluate_nnue)
