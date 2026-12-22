"""Taboun1_1: Taboun0_14's search with a learned evaluation.

One change. PeSTO's tables are replaced by a small neural network trained on
positions scored by Stockfish, see src/evaluation/neural_evaluation_function.py
and src/training/. The search, move ordering, transposition table, time
management and opening book are 0.14's, untouched.

The weights are read from data/weights/taboun1_1/taboun1_1.npz at the first evaluation.
"""

from src.bot.taboun0_14 import Taboun0_14
from src.evaluation.neural_evaluation_function import evaluate_neural


class Taboun1_1(Taboun0_14):
    """0.14 search, neural evaluation."""

    lineage = "neural"

    evaluate = staticmethod(evaluate_neural)
