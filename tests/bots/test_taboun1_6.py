import importlib.util
import io
import tempfile
import threading
import unittest
from pathlib import Path

import chess

from src.bot.taboun1_6 import (
    PROVEN_LOSS,
    PROVEN_WIN,
    Bt4V2MctsNode,
    Taboun1_6,
    best_root_move,
    is_uncertain_v2,
    select_child,
    update_proven,
)
from src.evaluation.bt4_v2_evaluation_function import (
    encode_board_v2,
    evaluate_batch_with_session,
    evaluate_with_session,
)
from src.evaluation.transformer_evaluation_function import read_session
from src.uci.engine import UciEngine

TRAINING_INSTALLED = importlib.util.find_spec("torch") is not None

if TRAINING_INSTALLED:
    import torch

    from src.training.prepare_v6_data import material_wdl_from_cp
    from src.training.train_1_6 import (
        ARCHITECTURES,
        Bt4V2Transformer,
        distillation_policy_kl,
        export_onnx_v2,
        hl_gauss_targets,
        make_optimizers,
        wsd_lr_scale,
    )


def uniform_bt4_v2_evaluator(board: chess.Board):
    """Neutral WDL + uniform policy + moderate uncertainty evaluator for deterministic tests."""
    moves = list(board.legal_moves)
    prior = 1.0 / len(moves) if moves else 0.0
    return {move: prior for move in moves}, 0.0, (0.25, 0.50, 0.25), 40.0, 0.10


def uniform_bt4_v2_batch_evaluator(boards: list[chess.Board]):
    return [uniform_bt4_v2_evaluator(board) for board in boards]


def winning_repetition_trap_evaluator(current: chess.Board):
    """Evaluator strongly favoring d2d5 while scoring every non-terminal position as winning."""
    moves = list(current.legal_moves)
    priors = {}
    for move in moves:
        priors[move] = 0.80 if move.uci() == "d2d5" else 0.20 / max(1, len(moves) - 1)
    val = 0.85 if current.turn == chess.WHITE else -0.85
    return priors, val, (0.05, 0.05, 0.90), 20.0, 0.05


class UniformTaboun1_6(Taboun1_6):
    evaluate = staticmethod(uniform_bt4_v2_evaluator)
    evaluate_batch = staticmethod(uniform_bt4_v2_batch_evaluator)


class Taboun1_6Tests(unittest.TestCase):
    def test_finds_mate_in_one_via_solver(self) -> None:
        cases = [
            ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8"),
            ("4r1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "e8e1"),
        ]
        for fen, expected_uci in cases:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                bot = UniformTaboun1_6(time_limit=5.0, use_book=False, max_simulations=80)
                move = bot.choose_move(board)
                self.assertEqual(move.uci(), expected_uci)
                self.assertEqual(board.fen(), fen)

    def test_avoids_twofold_repetition_when_winning(self) -> None:
        # Build a position with a 1-fold history where repeating gives a 2-fold draw,
        # while the evaluator scores all non-terminal positions as strongly winning (+0.85).
        board = chess.Board("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1")
        board.push_uci("d2d5")
        board.push_uci("e8f8")
        board.push_uci("d5d2")
        board.push_uci("f8e8")
        # Playing d2d5 again repeats the position (2-fold)!

        bot = Taboun1_6(time_limit=5.0, use_book=False, max_simulations=120)
        bot.evaluate = winning_repetition_trap_evaluator
        chosen = bot.choose_move(board)
        self.assertNotEqual(chosen.uci(), "d2d5")

    def test_lcb_rejects_refuted_high_visit_move(self) -> None:
        root = Bt4V2MctsNode(prior=1.0)
        refuted = Bt4V2MctsNode(prior=0.7)
        refuted.visits = 120
        refuted.value_sum = -48.0  # Q = -0.40
        refuted.value_sq_sum = 30.0

        solid = Bt4V2MctsNode(prior=0.3)
        solid.visits = 60
        solid.value_sum = 18.0  # Q = +0.30
        solid.value_sq_sum = 6.0

        move_bad = chess.Move.from_uci("e2e4")
        move_good = chess.Move.from_uci("d2d4")
        root.children = {move_bad: refuted, move_good: solid}

        self.assertEqual(best_root_move(root), move_good)
        self.assertTrue(is_uncertain_v2(root))

    def test_lcb_never_overrides_most_visited_with_worse_q_low_visit_move(self) -> None:
        # Regression for Game 40: a deeply searched move (high empirical variance,
        # 48 visits, Q=-0.077) must never lose to a shallow worse-Q move (8-20 visits, Q=-0.094).
        root = Bt4V2MctsNode(prior=1.0)
        deep_best = Bt4V2MctsNode(prior=0.41)
        deep_best.visits = 48
        deep_best.value_sum = 48 * -0.077
        deep_best.value_sq_sum = 48 * (0.42 + 0.077 * 0.077)

        shallow_worse = Bt4V2MctsNode(prior=0.06)
        shallow_worse.visits = 20
        shallow_worse.value_sum = 20 * -0.094
        shallow_worse.value_sq_sum = 20 * (0.02 + 0.094 * 0.094)

        move_best = chess.Move.from_uci("b2b4")
        move_worse = chess.Move.from_uci("g2g3")
        root.children = {move_best: deep_best, move_worse: shallow_worse}

        self.assertEqual(best_root_move(root), move_best)

    def test_solver_propagates_proven_win_and_loss(self) -> None:
        parent = Bt4V2MctsNode(prior=1.0)
        parent.expanded = True
        c1 = Bt4V2MctsNode(prior=0.5)
        c1.proven = PROVEN_LOSS
        c1.mate_plies = 2
        c2 = Bt4V2MctsNode(prior=0.5)
        c2.proven = PROVEN_LOSS
        c2.mate_plies = 4
        parent.children = {chess.Move.from_uci("e2e4"): c1, chess.Move.from_uci("d2d4"): c2}
        update_proven(parent)
        # All replies lose for parent -> moving into parent is PROVEN_WIN for grandparent!
        self.assertEqual(parent.proven, PROVEN_WIN)
        self.assertEqual(parent.mate_plies, 5)

        parent2 = Bt4V2MctsNode(prior=1.0)
        parent2.expanded = True
        w_child = Bt4V2MctsNode(prior=0.5)
        w_child.proven = PROVEN_WIN
        w_child.mate_plies = 1
        other = Bt4V2MctsNode(prior=0.5)
        parent2.children = {chess.Move.from_uci("e2e4"): w_child, chess.Move.from_uci("d2d4"): other}
        update_proven(parent2)
        self.assertEqual(parent2.proven, PROVEN_LOSS)
        self.assertEqual(parent2.mate_plies, 2)
        self.assertEqual(select_child(parent2)[0].uci(), "e2e4")

    def test_batched_mcts_clears_virtual_loss_and_plays_mate(self) -> None:
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
        bot = UniformTaboun1_6(time_limit=5.0, use_book=False, max_simulations=80, batch_size=4)
        move = bot.choose_move(board)
        self.assertEqual(move.uci(), "e1e8")
        if bot.saved_root is not None:
            self.assertEqual(bot.saved_root.in_flight, 0)

    def test_encode_board_v2_repetition_flag(self) -> None:
        board = chess.Board()
        _, meta0 = encode_board_v2(board)
        self.assertEqual(int(meta0[13]), 0)
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
            board.push_uci(uci)
        _, meta1 = encode_board_v2(board)
        self.assertEqual(int(meta1[13]), 1)

    def test_uci_advertises_v6_options(self) -> None:
        out = io.StringIO()
        engine = UciEngine("taboun1_6", own_book=True, output=out)
        engine.handle("uci")
        text = out.getvalue()
        self.assertIn("option name OwnBook type check default true", text)
        self.assertIn("option name Move Overhead type spin default 25", text)
        self.assertIn("option name Threads type spin default 1", text)
        self.assertIn("option name AdaptiveTime type check default false", text)
        self.assertIn("option name BatchSize type spin default 1", text)
        self.assertIn("uciok", text)

    def test_respects_stop_event(self) -> None:
        fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        board = chess.Board(fen)
        stop = threading.Event()
        stop.set()
        bot = UniformTaboun1_6(time_limit=10.0, use_book=False, stop_event=stop, batch_size=4)
        move = bot.choose_move(board)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), fen)

    @unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
    def test_dynamic_batch_onnx_export_and_training_primitives(self) -> None:
        torch.manual_seed(0)
        network = Bt4V2Transformer(
            layers=2, dim=32, heads=4, ffn_dim=48, smol_sq=4, smol_hid=16, smol_gen=8, policy_dim=16
        )

        # Verify Muon + AdamW optimizer split, HL-Gauss targets, WSD schedule, and material WDL.
        opts = make_optimizers(network, use_cuda=False)
        self.assertEqual(len(opts), 2)
        hl = hl_gauss_targets(torch.tensor([-0.8, 0.0, 0.8]))
        self.assertEqual(tuple(hl.shape), (3, 128))
        self.assertAlmostEqual(float(hl[1].sum()), 1.0, places=5)
        self.assertGreater(wsd_lr_scale(50, 100), wsd_lr_scale(99, 100))

        # Verify masked top-K policy distillation KL is zero for identical logits and positive otherwise.
        t_logits = torch.full((2, 64), -20.0)
        t_logits[:, :4] = torch.tensor([[3.0, 1.0, 0.0, -1.0], [2.0, 1.5, 0.5, 0.0]])
        self.assertAlmostEqual(float(distillation_policy_kl(t_logits, t_logits, topk=8)), 0.0, places=4)
        s_logits = torch.zeros_like(t_logits)
        self.assertGreater(float(distillation_policy_kl(s_logits, t_logits, topk=8)), 1.0)
        self.assertIn("student", ARCHITECTURES)
        self.assertIn("teacher", ARCHITECTURES)

        loss_p, draw_p, win_p = material_wdl_from_cp(100.0, chess.Board())
        self.assertAlmostEqual(win_p, 0.5, places=2)
        self.assertAlmostEqual(loss_p + draw_p + win_p, 1.0, places=5)

        with tempfile.TemporaryDirectory() as directory:
            for quantize in (False, True):
                model_path = Path(directory) / ("qint8.onnx" if quantize else "fp32.onnx")
                export_onnx_v2(network, model_path, {"test": True}, quantize=quantize)
                session = read_session(model_path)

                b1 = chess.Board()
                b2 = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
                single = evaluate_with_session(b1, session)
                batch = evaluate_batch_with_session([b1, b2, b1, b2], session)
                self.assertEqual(len(batch), 4)
                self.assertAlmostEqual(single[1], batch[0][1], places=2 if quantize else 4)

                bot = Taboun1_6(time_limit=2.0, use_book=False, max_simulations=16, batch_size=4)
                bot.evaluate = lambda cur: evaluate_with_session(cur, session)
                bot.evaluate_batch = lambda cur_list: evaluate_batch_with_session(cur_list, session)
                move = bot.choose_move(b2)
                self.assertIn(move, b2.legal_moves)


if __name__ == "__main__":
    unittest.main()
