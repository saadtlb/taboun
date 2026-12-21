from __future__ import annotations

import io
import tempfile
import time
import unittest
from pathlib import Path

import chess
import numpy as np

from src.bot.taboun0_14 import Taboun0_14
from src.bot.taboun1_1 import Taboun1_1
from src.nn.encoding import NUM_FEATURES
from src.nn.mlp import SparseMLP
from src.uci.engine import UciEngine


def random_mlp(seed: int = 0) -> SparseMLP:
    rng = np.random.default_rng(seed)
    return SparseMLP(
        w1=rng.normal(0.0, 0.05, size=(NUM_FEATURES, 32)).astype(np.float32),
        b1=rng.normal(0.0, 0.05, size=(32,)).astype(np.float32),
        w2=rng.normal(0.0, 0.05, size=(32, 16)).astype(np.float32),
        b2=rng.normal(0.0, 0.05, size=(16,)).astype(np.float32),
        w3=rng.normal(0.0, 0.05, size=(16,)).astype(np.float32),
        b3=0.0,
    )


class Taboun1_1Tests(unittest.TestCase):
    def test_inherits_v14_search_with_neural_lineage(self) -> None:
        self.assertTrue(issubclass(Taboun1_1, Taboun0_14))
        self.assertEqual(Taboun1_1.lineage, "neural")
        self.assertIn("WeightsPath", Taboun1_1.uci_options)

    def test_loads_weights_and_plays_legal_moves_within_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "taboun1_1.npz"
            random_mlp(seed=1).save_npz(weights)

            board = chess.Board("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11")
            before = (board.fen(), tuple(board.move_stack))
            bot = Taboun1_1(time_limit=0.05, use_book=False, weights_path=str(weights))

            started = time.perf_counter()
            move = bot.choose_move(board)
            elapsed = time.perf_counter() - started

            self.assertIn(move, board.legal_moves)
            self.assertEqual((board.fen(), tuple(board.move_stack)), before)
            self.assertLess(elapsed, 0.3)

    def test_finds_mate_in_one_even_with_zero_weights(self) -> None:
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        bot = Taboun1_1(depth=2, time_limit=10.0, use_book=False, model=SparseMLP.zero(16, 8))
        self.assertEqual(bot.choose_move(board).uci(), "h5f7")

    def test_missing_weights_raises_clear_error(self) -> None:
        bot = Taboun1_1(depth=1, time_limit=1.0, use_book=False, weights_path="/no/such/weights.npz")
        with self.assertRaises(FileNotFoundError):
            bot.evaluate(chess.Board())

    def test_uci_weights_path_option_reloads_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            w1 = Path(directory) / "a.npz"
            w2 = Path(directory) / "b.npz"
            random_mlp(seed=10).save_npz(w1)
            random_mlp(seed=20).save_npz(w2)

            output = io.StringIO()
            engine = UciEngine("taboun1_1", own_book=False, output=output)
            engine.handle("uci")
            self.assertIn("option name WeightsPath type string default <empty>", output.getvalue())

            engine.handle(f"setoption name WeightsPath value {w1}")
            score_a = engine.bot.evaluate(chess.Board())
            engine.handle(f"setoption name WeightsPath value {w2}")
            score_b = engine.bot.evaluate(chess.Board())
            self.assertNotEqual(score_a, score_b)


if __name__ == "__main__":
    unittest.main()
