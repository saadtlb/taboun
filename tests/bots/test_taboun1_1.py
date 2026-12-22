import time
import unittest
from unittest import mock

import chess
import numpy as np

from src.bot.taboun0_14 import Taboun0_14
from src.bot.taboun1_1 import Taboun1_1
from src.evaluation import neural_evaluation_function
from src.evaluation.neural_evaluation_function import INPUTS, evaluate_neural
from tests.evaluation.test_neural_evaluation import random_weights


def zero_weights() -> dict:
    return {
        "w1": np.zeros((INPUTS, 16), dtype=np.float32),
        "b1": np.zeros(16, dtype=np.float32),
        "w2": np.zeros((16, 8), dtype=np.float32),
        "b2": np.zeros(8, dtype=np.float32),
        "w3": np.zeros(8, dtype=np.float32),
        "b3": np.float32(0),
    }


class Taboun1_1Tests(unittest.TestCase):
    def test_is_0_14_with_the_neural_evaluation(self) -> None:
        self.assertTrue(issubclass(Taboun1_1, Taboun0_14))
        self.assertEqual(Taboun1_1.lineage, "neural")
        self.assertIs(Taboun1_1.evaluate, evaluate_neural)

    def test_plays_a_legal_move_within_its_budget(self) -> None:
        board = chess.Board("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11")
        before = board.fen()
        bot = Taboun1_1(time_limit=0.05, use_book=False)
        with mock.patch.object(neural_evaluation_function, "read_weights", return_value=random_weights()):
            started = time.perf_counter()
            move = bot.choose_move(board)
            elapsed = time.perf_counter() - started
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), before)
        self.assertLess(elapsed, 0.3)

    def test_finds_mate_in_one_even_with_zero_weights(self) -> None:
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        bot = Taboun1_1(depth=2, time_limit=10.0, use_book=False)
        with mock.patch.object(neural_evaluation_function, "read_weights", return_value=zero_weights()):
            self.assertEqual(bot.choose_move(board).uci(), "h5f7")


if __name__ == "__main__":
    unittest.main()
