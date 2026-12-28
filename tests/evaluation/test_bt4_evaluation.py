import importlib.util
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from src.evaluation.bt4_evaluation_function import (
    META_FEATURES,
    encode_board,
    evaluate_with_session,
    meta_to_float,
    read_session,
)
from tests.evaluation.test_transformer_evaluation import POSITIONS, mirror_move

TRAINING_INSTALLED = importlib.util.find_spec("torch") is not None

if TRAINING_INSTALLED:
    import torch

    from src.training.train_1_5 import Bt4ChessTransformer, export_onnx


class Bt4EncodingTests(unittest.TestCase):
    def test_encode_board_matches_mirrored_position_including_halfmove_clock(self) -> None:
        for fen in POSITIONS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                board.halfmove_clock = 42
                squares, meta = encode_board(board)
                m_squares, m_meta = encode_board(board.mirror())
                self.assertEqual(squares.shape, (64,))
                self.assertEqual(meta.shape, (META_FEATURES,))
                self.assertEqual(int(meta[12]), 42)
                self.assertAlmostEqual(float(meta_to_float(meta)[12]), 0.42, places=5)
                self.assertTrue(np.array_equal(squares, m_squares))
                self.assertTrue(np.array_equal(meta, m_meta))

    def test_halfmove_clock_caps_at_100(self) -> None:
        board = chess.Board()
        board.halfmove_clock = 135
        _, meta = encode_board(board)
        self.assertEqual(int(meta[12]), 100)
        self.assertAlmostEqual(float(meta_to_float(meta)[12]), 1.0, places=5)


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class Bt4SessionTests(unittest.TestCase):
    def test_onnx_session_preserves_mirror_symmetry_and_valid_outputs(self) -> None:
        torch.manual_seed(0)
        network = Bt4ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=48, smol_sq=4, smol_hid=16, smol_gen=8)
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "tiny_bt4.onnx"
            export_onnx(network, model_path, {"test": True}, quantize=False)
            session = read_session(model_path)

            for fen in POSITIONS:
                with self.subTest(fen=fen):
                    board = chess.Board(fen)
                    priors, wdl, moves_left = evaluate_with_session(board, session)
                    m_priors, m_wdl, m_moves_left = evaluate_with_session(board.mirror(), session)

                    self.assertEqual(set(priors.keys()), set(board.legal_moves))
                    self.assertAlmostEqual(sum(priors.values()), 1.0, places=5)
                    self.assertAlmostEqual(sum(wdl), 1.0, places=5)
                    self.assertGreaterEqual(moves_left, 0.0)
                    self.assertAlmostEqual(moves_left, m_moves_left, places=4)
                    for a, b in zip(wdl, m_wdl):
                        self.assertAlmostEqual(a, b, places=5)
                    for move, prob in priors.items():
                        self.assertAlmostEqual(prob, m_priors[mirror_move(move)], places=5)


if __name__ == "__main__":
    unittest.main()
