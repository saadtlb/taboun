import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path

import chess

from src.bot.taboun1_5 import Bt4MctsNode, Taboun1_5, adaptive_soft_budget, is_uncertain, select_child
from src.evaluation.bt4_evaluation_function import evaluate_with_session, read_session

TRAINING_INSTALLED = importlib.util.find_spec("torch") is not None

if TRAINING_INSTALLED:
    import torch

    from src.training.train_1_5 import Bt4ChessTransformer, export_onnx


def uniform_bt4_evaluator(board: chess.Board) -> tuple[dict[chess.Move, float], tuple[float, float, float], float]:
    """Neutral WDL + uniform policy evaluator for deterministic MCTS tests."""
    moves = list(board.legal_moves)
    prior = 1.0 / len(moves) if moves else 0.0
    return {move: prior for move in moves}, (0.25, 0.50, 0.25), 40.0


class UniformTaboun1_5(Taboun1_5):
    """Taboun1_5 wired to the uniform dummy evaluator for deterministic tree tests."""

    evaluate = staticmethod(uniform_bt4_evaluator)


class CountingEvaluator:
    """Counts how many times the network evaluator is actually invoked."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, board: chess.Board):
        self.calls += 1
        return uniform_bt4_evaluator(board)


class Taboun1_5Tests(unittest.TestCase):
    def test_finds_mate_in_one_for_white_and_black(self) -> None:
        cases = [
            ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8"),
            ("4r1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "e8e1"),
        ]
        for fen, expected_uci in cases:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                bot = UniformTaboun1_5(time_limit=5.0, use_book=False, max_simulations=80)
                move = bot.choose_move(board)
                self.assertEqual(move.uci(), expected_uci)
                self.assertEqual(board.fen(), fen)

    def test_avoids_allowing_opponent_mate_in_one(self) -> None:
        board = chess.Board("3r2k1/5ppp/8/8/8/7P/6P1/R6K w - - 0 1")
        bot = UniformTaboun1_5(time_limit=5.0, use_book=False, max_simulations=250)
        move = bot.choose_move(board)
        board.push(move)
        black_has_mate = False
        for reply in board.legal_moves:
            board.push(reply)
            if board.is_checkmate():
                black_has_mate = True
            board.pop()
            if black_has_mate:
                break
        self.assertFalse(black_has_mate, f"Move {move.uci()} allowed mate in 1")

    def test_adaptive_soft_budget_and_uncertainty(self) -> None:
        short_root = Bt4MctsNode(prior=1.0)
        short_root.visits = 10
        short_root.moves_left_sum = 200.0  # 20 plies (~10 moves left -> clamped to 12)

        long_root = Bt4MctsNode(prior=1.0)
        long_root.visits = 10
        long_root.moves_left_sum = 1000.0  # 100 plies (~50 moves left)

        clock_budget = (6.0, 13.0, 180.0, 2.0)
        short_soft, short_hard = adaptive_soft_budget(short_root, clock_budget)
        long_soft, long_hard = adaptive_soft_budget(long_root, clock_budget)
        self.assertGreater(short_soft, long_soft)
        self.assertLessEqual(short_soft, short_hard)
        self.assertLessEqual(long_soft, long_hard)

        # Tiny zeitnot budget never exceeds hard_budget.
        tiny_soft, tiny_hard = adaptive_soft_budget(short_root, (0.01, 0.02, 0.1, 0.0))
        self.assertLessEqual(tiny_soft, tiny_hard)

        # Close top-2 visits are uncertain; clear leader is confident.
        root = Bt4MctsNode(prior=1.0)
        c1 = Bt4MctsNode(prior=0.5)
        c2 = Bt4MctsNode(prior=0.5)
        c1.visits, c1.value_sum = 50, 5.0
        c2.visits, c2.value_sum = 45, 4.5
        root.children = {chess.Move.from_uci("e2e4"): c1, chess.Move.from_uci("d2d4"): c2}
        self.assertTrue(is_uncertain(root))

        c1.visits, c1.value_sum = 90, 9.0
        c2.visits, c2.value_sum = 20, 2.0
        self.assertFalse(is_uncertain(root))

    def test_moves_left_utility_prefers_fast_wins_and_slow_losses(self) -> None:
        fast_move = chess.Move.from_uci("e2e4")
        slow_move = chess.Move.from_uci("d2d4")

        # Winning position: identical Q = +0.90, fast child finishes in 4 plies vs 60 plies.
        win_root = Bt4MctsNode(prior=1.0)
        win_root.visits = 20
        win_root.value_sum = -18.0
        win_root.moves_left_sum = 640.0
        fast_child = Bt4MctsNode(prior=0.5)
        fast_child.visits = 10
        fast_child.value_sum = 9.0
        fast_child.moves_left_sum = 40.0
        slow_child = Bt4MctsNode(prior=0.5)
        slow_child.visits = 10
        slow_child.value_sum = 9.0
        slow_child.moves_left_sum = 600.0
        win_root.children = {fast_move: fast_child, slow_move: slow_child}
        self.assertEqual(select_child(win_root)[0], fast_move)

        # Losing position: identical Q = -0.90, prefer slow child (60 plies) over fast loss (4 plies).
        fast_child.value_sum = -9.0
        slow_child.value_sum = -9.0
        win_root.value_sum = 18.0
        self.assertEqual(select_child(win_root)[0], slow_move)

    def test_reuses_subtree_when_opponent_plays_expected_reply(self) -> None:
        board = chess.Board()
        bot = UniformTaboun1_5(time_limit=5.0, use_book=False, max_simulations=40)
        my_move = bot.choose_move(board)
        self.assertIsNotNone(bot.saved_root)
        board.push(my_move)

        # Pick an opponent reply that was already expanded in our tree.
        expanded_reply = None
        assert bot.saved_root is not None
        for reply, child in bot.saved_root.children.items():
            if child.expanded:
                expanded_reply = reply
                break
        self.assertIsNotNone(expanded_reply)
        assert expanded_reply is not None
        board.push(expanded_reply)

        reused = bot.reuse_root(board)
        self.assertIsNotNone(reused)
        assert reused is not None
        self.assertGreater(reused.visits, 0)

    def test_transposition_cache_skips_duplicate_evaluations(self) -> None:
        counter = CountingEvaluator()
        board = chess.Board()
        bot = Taboun1_5(time_limit=5.0, use_book=False, max_simulations=20)
        bot.evaluate = counter
        bot.choose_move(board)
        first_calls = counter.calls
        # Calling again on the exact same position hits the evaluation cache.
        bot.saved_root = None
        bot.saved_board = None
        bot.choose_move(board)
        self.assertLess(counter.calls - first_calls, first_calls)

    def test_respects_stop_event_and_does_not_mutate_board(self) -> None:
        fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        board = chess.Board(fen)
        stop = threading.Event()
        stop.set()
        bot = UniformTaboun1_5(time_limit=10.0, use_book=False, stop_event=stop)
        move = bot.choose_move(board)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), fen)

    @unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
    def test_end_to_end_with_exported_fp32_and_qint8_onnx(self) -> None:
        torch.manual_seed(0)
        network = Bt4ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=48, smol_sq=4, smol_hid=16, smol_gen=8)
        with tempfile.TemporaryDirectory() as directory:
            for quantize in (False, True):
                model_path = Path(directory) / ("qint8.onnx" if quantize else "fp32.onnx")
                export_onnx(network, model_path, {"test": True}, quantize=quantize)
                session = read_session(model_path)

                board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
                bot = Taboun1_5(time_limit=2.0, use_book=False, max_simulations=15)
                bot.evaluate = lambda current: evaluate_with_session(current, session)
                move = bot.choose_move(board)
                self.assertIn(move, board.legal_moves)


if __name__ == "__main__":
    unittest.main()
