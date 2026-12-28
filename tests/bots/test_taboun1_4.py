import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path

import chess

from src.bot.taboun1_4 import Taboun1_4
from src.evaluation.transformer_evaluation_function import evaluate_with_session, read_session

TRAINING_INSTALLED = importlib.util.find_spec("torch") is not None

if TRAINING_INSTALLED:
    import torch

    from src.training.train_1_4 import ChessTransformer, export_onnx


def uniform_evaluator(board: chess.Board) -> tuple[dict[chess.Move, float], float]:
    """Neutral evaluator with uniform move priors and zero value for MCTS tests."""
    moves = list(board.legal_moves)
    prior = 1.0 / len(moves) if moves else 0.0
    return {move: prior for move in moves}, 0.0


class UniformTaboun1_4(Taboun1_4):
    """Taboun1_4 wired to the uniform dummy evaluator for deterministic tree tests."""

    evaluate = staticmethod(uniform_evaluator)


class Taboun1_4Tests(unittest.TestCase):
    def test_finds_mate_in_one_for_white_and_black(self) -> None:
        cases = [
            ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8"),
            ("4r1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "e8e1"),
        ]
        for fen, expected_uci in cases:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                bot = UniformTaboun1_4(time_limit=5.0, use_book=False, max_simulations=80)
                move = bot.choose_move(board)
                self.assertEqual(move.uci(), expected_uci)
                self.assertEqual(board.fen(), fen)

    def test_avoids_allowing_opponent_mate_in_one(self) -> None:
        # White king on h1, pawn on g2, rook on a1; Black rook on d8 threatens d1#.
        # Only moving the rook to the back rank (or pushing g3? wait: g3 doesn't stop Rd1#;
        # Re1/Rd1/Rc1/Rb1/Rxa1 stops Rd1#; moving rook off rank 1 allows Rd1#).
        board = chess.Board("3r2k1/5ppp/8/8/8/7P/6P1/R6K w - - 0 1")
        bot = UniformTaboun1_4(time_limit=5.0, use_book=False, max_simulations=250)
        move = bot.choose_move(board)
        board.push(move)
        black_has_mate_in_one = False
        for reply in board.legal_moves:
            board.push(reply)
            if board.is_checkmate():
                black_has_mate_in_one = True
            board.pop()
            if black_has_mate_in_one:
                break
        self.assertFalse(black_has_mate_in_one, f"Move {move.uci()} allowed mate in 1")

    def test_respects_stop_event_and_does_not_mutate_board(self) -> None:
        fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        board = chess.Board(fen)
        stop = threading.Event()
        stop.set()
        bot = UniformTaboun1_4(time_limit=10.0, use_book=False, stop_event=stop)
        move = bot.choose_move(board)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), fen)

    def test_only_legal_move_returns_immediately(self) -> None:
        board = chess.Board("4R1k1/6pp/8/8/8/8/8/6K1 b - - 0 1")
        # Black king on g8 is in check from Re8; only legal move is Kf7.
        self.assertEqual(len(list(board.legal_moves)), 1)
        bot = Taboun1_4(time_limit=0.01, use_book=False)
        self.assertEqual(bot.choose_move(board), chess.Move.from_uci("g8f7"))

    @unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
    def test_end_to_end_with_exported_onnx_model(self) -> None:
        torch.manual_seed(0)
        network = ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=64)
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "tiny.onnx"
            export_onnx(network, model_path, {"test": True})
            session = read_session(model_path)

            board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
            bot = Taboun1_4(time_limit=2.0, use_book=False, max_simulations=15)
            bot.evaluate = lambda current: evaluate_with_session(current, session)
            move = bot.choose_move(board)
            self.assertIn(move, board.legal_moves)


if __name__ == "__main__":
    unittest.main()
