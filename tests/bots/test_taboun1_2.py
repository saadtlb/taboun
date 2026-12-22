import time
import unittest
from unittest import mock

import chess
import numpy as np

from src.bot.taboun1_1 import Taboun1_1
from src.bot.taboun1_2 import Taboun1_2
from src.evaluation import nnue_evaluation_function
from src.evaluation.neural_evaluation_function import INPUTS
from src.evaluation.nnue_evaluation_function import BUCKETS, evaluate_nnue
from tests.evaluation.test_nnue_evaluation import random_weights


def zero_weights(hidden1: int = 16, hidden2: int = 8) -> dict:
    return {
        "w1": np.zeros((INPUTS, hidden1), dtype=np.float32),
        "b1": np.zeros(hidden1, dtype=np.float32),
        "w2": np.zeros((2 * hidden1, hidden2), dtype=np.float32),
        "b2": np.zeros(hidden2, dtype=np.float32),
        "w3": np.zeros((BUCKETS, hidden2), dtype=np.float32),
        "b3": np.zeros(BUCKETS, dtype=np.float32),
    }


class Taboun1_2Tests(unittest.TestCase):
    def test_is_1_1_with_the_nnue_evaluation(self) -> None:
        self.assertTrue(issubclass(Taboun1_2, Taboun1_1))
        self.assertEqual(Taboun1_2.lineage, "neural")
        self.assertIs(Taboun1_2.evaluate, evaluate_nnue)

    def test_plays_a_legal_move_within_its_budget(self) -> None:
        board = chess.Board("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11")
        before = board.fen()
        bot = Taboun1_2(time_limit=0.05, use_book=False)
        with mock.patch.object(nnue_evaluation_function, "read_weights", return_value=random_weights()):
            started = time.perf_counter()
            move = bot.choose_move(board)
            elapsed = time.perf_counter() - started
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), before)
        self.assertLess(elapsed, 0.3)

    def test_finds_mate_in_one_even_with_zero_weights(self) -> None:
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        bot = Taboun1_2(depth=2, time_limit=10.0, use_book=False)
        with mock.patch.object(nnue_evaluation_function, "read_weights", return_value=zero_weights()):
            self.assertEqual(bot.choose_move(board).uci(), "h5f7")


if __name__ == "__main__":
    unittest.main()
