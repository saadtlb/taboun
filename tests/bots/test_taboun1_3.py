import time
import unittest
from unittest import mock

import chess
import numpy as np

from src.bot import taboun1_3
from src.bot.taboun1_2 import Taboun1_2
from src.bot.taboun1_3 import Taboun1_3
from src.evaluation import king_nnue_evaluation_function
from src.evaluation.king_nnue_evaluation_function import (
    TOTAL_INPUTS,
    evaluate_king_nnue,
)
from src.evaluation.nnue_evaluation_function import BUCKETS
from tests.evaluation.test_king_nnue_evaluation import random_weights


def zero_weights(hidden1: int = 16, hidden2: int = 8) -> dict:
    return {
        "w1": np.zeros((TOTAL_INPUTS, hidden1), dtype=np.float32),
        "b1": np.zeros(hidden1, dtype=np.float32),
        "w2": np.zeros((2 * hidden1, hidden2), dtype=np.float32),
        "b2": np.zeros(hidden2, dtype=np.float32),
        "w3": np.zeros((BUCKETS, hidden2), dtype=np.float32),
        "b3": np.zeros(BUCKETS, dtype=np.float32),
    }


class Taboun1_3Tests(unittest.TestCase):
    def test_is_1_2_with_king_nnue_evaluation(self) -> None:
        self.assertTrue(issubclass(Taboun1_3, Taboun1_2))
        self.assertEqual(Taboun1_3.lineage, "neural")
        self.assertIs(Taboun1_3.evaluate, evaluate_king_nnue)

    def test_plays_a_legal_move_within_its_budget(self) -> None:
        board = chess.Board("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11")
        before = board.fen()
        bot = Taboun1_3(time_limit=0.05, use_book=False)
        with mock.patch.object(taboun1_3, "read_weights", return_value=random_weights()):
            started = time.perf_counter()
            move = bot.choose_move(board)
            elapsed = time.perf_counter() - started
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), before)
        self.assertLess(elapsed, 0.3)

    def test_finds_mate_in_one_even_with_zero_weights(self) -> None:
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        bot = Taboun1_3(depth=2, time_limit=10.0, use_book=False)
        with mock.patch.object(taboun1_3, "read_weights", return_value=zero_weights()):
            self.assertEqual(bot.choose_move(board).uci(), "h5f7")

    def test_incremental_search_matches_scratch_search(self) -> None:
        weights = random_weights(seed=7)
        board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        incremental = Taboun1_3(depth=3, time_limit=10.0, use_book=False)
        scratch = Taboun1_3(depth=3, time_limit=10.0, use_book=False)
        with (
            mock.patch.object(taboun1_3, "read_weights", return_value=weights),
            mock.patch.object(king_nnue_evaluation_function, "read_weights", return_value=weights),
        ):
            inc_move = incremental.choose_move(board)
            with mock.patch.object(Taboun1_3, "make_accumulator", return_value=None):
                scratch_move = scratch.choose_move(board)
        self.assertEqual(inc_move, scratch_move)
        self.assertEqual(incremental.score, scratch.score)


if __name__ == "__main__":
    unittest.main()
