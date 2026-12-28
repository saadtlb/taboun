import importlib.util
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from src.evaluation.transformer_evaluation_function import (
    META_FEATURES,
    POLICY_SIZE,
    encode_board,
    encode_move,
    evaluate_with_session,
    read_session,
)

TRAINING_INSTALLED = importlib.util.find_spec("torch") is not None

if TRAINING_INSTALLED:
    import torch

    from src.training.train_1_4 import ChessTransformer, export_onnx

POSITIONS = [
    chess.STARTING_FEN,
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "1n2k3/2P5/8/8/8/8/5p2/4K1N1 w - - 0 1",
    "1n2k3/2P5/8/8/8/8/5p2/4K1N1 b - - 0 1",
]


def mirror_move(move: chess.Move) -> chess.Move:
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


class TransformerEncodingTests(unittest.TestCase):
    def test_encode_board_matches_mirrored_position_identically(self) -> None:
        for fen in POSITIONS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                squares, meta = encode_board(board)
                m_squares, m_meta = encode_board(board.mirror())
                self.assertEqual(squares.shape, (64,))
                self.assertEqual(meta.shape, (META_FEATURES,))
                self.assertTrue(np.array_equal(squares, m_squares))
                self.assertTrue(np.array_equal(meta, m_meta))

    def test_encode_board_sets_castling_and_en_passant_flags(self) -> None:
        board = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w Kq f6 0 3")
        _, meta = encode_board(board)
        self.assertEqual(meta[:4].tolist(), [1, 0, 0, 1])  # own K, no own Q, no opp K, opp Q
        self.assertEqual(meta[4:].tolist(), [0, 0, 0, 0, 0, 1, 0, 0])  # f-file en passant

    def test_encode_move_is_unique_and_mirror_invariant_including_promotions(self) -> None:
        for fen in POSITIONS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                seen = set()
                for move in board.legal_moves:
                    index = encode_move(move, board.turn)
                    self.assertGreaterEqual(index, 0)
                    self.assertLess(index, POLICY_SIZE)
                    self.assertNotIn(index, seen)
                    seen.add(index)
                    self.assertEqual(encode_move(mirror_move(move), not board.turn), index)


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class TransformerSessionTests(unittest.TestCase):
    def test_onnx_session_preserves_mirror_symmetry_and_valid_priors(self) -> None:
        torch.manual_seed(0)
        network = ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=64)
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "tiny.onnx"
            export_onnx(network, model_path, {"test": True})
            session = read_session(model_path)

            for fen in POSITIONS:
                with self.subTest(fen=fen):
                    board = chess.Board(fen)
                    priors, value = evaluate_with_session(board, session)
                    m_priors, m_value = evaluate_with_session(board.mirror(), session)

                    self.assertEqual(set(priors.keys()), set(board.legal_moves))
                    self.assertAlmostEqual(sum(priors.values()), 1.0, places=5)
                    self.assertGreaterEqual(value, -1.0)
                    self.assertLessEqual(value, 1.0)
                    self.assertAlmostEqual(value, m_value, places=5)

                    for move, prob in priors.items():
                        self.assertAlmostEqual(prob, m_priors[mirror_move(move)], places=5)


if __name__ == "__main__":
    unittest.main()
