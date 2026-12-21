from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from src.nn.encoding import NUM_FEATURES, active_features
from src.nn.mlp import SparseMLP


class SparseMLPTests(unittest.TestCase):
    def make_model(self, seed: int = 7) -> SparseMLP:
        rng = np.random.default_rng(seed)
        return SparseMLP(
            w1=rng.normal(0.0, 0.1, size=(NUM_FEATURES, 32)).astype(np.float32),
            b1=rng.normal(0.0, 0.1, size=(32,)).astype(np.float32),
            w2=rng.normal(0.0, 0.1, size=(32, 16)).astype(np.float32),
            b2=rng.normal(0.0, 0.1, size=(16,)).astype(np.float32),
            w3=rng.normal(0.0, 0.1, size=(16,)).astype(np.float32),
            b3=0.123,
            scale=400.0,
        )

    def test_sparse_forward_matches_dense_matrix_multiply(self) -> None:
        model = self.make_model()
        board = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        feats = active_features(board)

        dense = np.zeros(NUM_FEATURES, dtype=np.float32)
        dense[feats] = 1.0
        h1 = np.maximum(dense @ model.w1 + model.b1, 0.0)
        h2 = np.maximum(h1 @ model.w2 + model.b2, 0.0)
        expected = float(h2 @ model.w3 + model.b3)

        self.assertAlmostEqual(model.forward_logit(feats), expected, places=5)

    def test_white_eval_flips_sign_for_mirrored_position(self) -> None:
        model = self.make_model()
        board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        mirrored = board.mirror()
        self.assertEqual(model.evaluate_stm(board), model.evaluate_stm(mirrored))
        self.assertEqual(model.evaluate_white(board), -model.evaluate_white(mirrored))

    def test_npz_save_and_load_round_trip(self) -> None:
        model = self.make_model()
        board = chess.Board()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model.save_npz(path)
            reloaded = SparseMLP.load_npz(path)
            self.assertEqual(reloaded.hidden_sizes, (32, 16))
            self.assertEqual(model.evaluate_white(board), reloaded.evaluate_white(board))
            self.assertAlmostEqual(
                model.forward_logit(active_features(board)),
                reloaded.forward_logit(active_features(board)),
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
