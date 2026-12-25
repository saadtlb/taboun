"""Taboun1_3: full NNUE with king buckets, lazy incremental updates and self-play.

Replaces 1.2's static evaluation with a king-bucketed, horizontally mirrored
NNUE kept up to date incrementally during search, trained on Lichess positions
plus Stockfish self-play and real game outcomes, see
src/evaluation/king_nnue_evaluation_function.py, src/training/selfplay.py and
src/training/train_1_3.py.

The weights are read from data/weights/taboun1_3/taboun1_3.npz at the first evaluation.
"""

import chess

from src.bot.taboun1_2 import Taboun1_2
from src.evaluation.king_nnue_evaluation_function import (
    WEIGHTS_PATH,
    NnueAccumulator,
    evaluate_king_nnue,
)
from src.evaluation.neural_evaluation_function import read_weights


class Taboun1_3(Taboun1_2):
    """1.2 search with an incremental king-bucketed NNUE trained on self-play."""

    lineage = "neural"

    evaluate = staticmethod(evaluate_king_nnue)

    def make_accumulator(self, board: chess.Board) -> NnueAccumulator:
        return NnueAccumulator(board, read_weights(WEIGHTS_PATH))
