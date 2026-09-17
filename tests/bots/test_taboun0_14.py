from __future__ import annotations

import time
import unittest
from unittest.mock import patch

import chess

from src.bot.taboun0_13 import Taboun0_13
from src.bot.taboun0_14 import Search, has_non_pawn_material, tablebase_root_move, Taboun0_14
from src.evaluation.pesto_evaluation_function import evaluate_pesto
from tests.bots.test_taboun0_12_fixed_depth import DEPTH_3_MOVES


EVERY_SWITCH_OFF = {
    "killer_moves": False,
    "history_heuristic": False,
    "null_move": False,
    "pvs": False,
    "aspiration_windows": False,
    "late_move_reductions": False,
    "futility_pruning": False,
}

# Moves chosen by Taboun0_14 at depth 3 with the default switches and the book off,
# recorded on 2026-09-17 on the positions of the 0.12 fixed-depth test. They pin
# the search itself: a refactor of taboun0_14.py must not change one of them.
DEPTH_3_MOVES_V14 = [
    ("rnbqk2r/pp3ppp/2p1p3/8/P1pPn3/4PN2/1b3PPP/R2K1BR1 w kq - 0 11", "a1b1"),
    ("r3kbQ1/p4pp1/1p1p1q2/1Np1p3/2P5/4P3/PP1P1PPP/R1B1KB1R b KQq - 0 12", "e8c8"),
    ("r1bqkb1r/pp1ppppp/7n/6n1/1pP5/P1N1PP2/2QP2PP/R1BK1B1R w q - 0 14", "a3b4"),
    ("r1b2n1r/1p1n1Bpp/2pk4/p3N1B1/3PN3/P7/P4PPP/R2QK2R b KQ - 6 15", "d6c7"),
    ("5b1r/pb3p1p/k1N1pP2/2Pp2p1/3P1B2/1Q6/PP3PPP/RN2K2R w KQ - 0 17", "b3a4"),
    ("r1b1kb1r/pp1npppp/2p5/3q4/2pP4/6P1/PP3P1P/R1BK1BNR w kq - 1 11", "f2f3"),
    ("r1bq1rk1/pppn1pbp/5np1/3Pp3/2P3P1/P6P/1Pp1PP2/1RB1KB1R b K - 1 12", "c2b1q"),
    ("rn1qkbn1/p3pp1r/2p3pp/1p1p1P2/2PP4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 2 14", "f5g6"),
]

# Middlegame positions where every technique on its own searches fewer nodes
# than the bare search at depth 4. Two positions keep the margins comfortable.
NODE_COUNT_POSITIONS = [
    "rn1qkbn1/p3pp1r/2p3pp/1p1p1P2/2PP4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 2 14",
    "rnbqk2r/pp3ppp/2p1p3/8/P1pPn3/4PN2/1b3PPP/R2K1BR1 w kq - 0 11",
]

# 1. Ra6 bxa6 2. b7#. Black is in zugzwang after Ra6, the position a null move
# gets wrong, and the mating pawn move gives check, the move futility must not
# prune. Every switch on has to find it.
ZUGZWANG_MATE_IN_TWO = "kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1"


def snapshot(board: chess.Board) -> tuple[str, tuple[chess.Move, ...]]:
    return board.fen(), tuple(board.move_stack)


def nodes_at_depth(fen: str, depth: int, **switches) -> int:
    bot = Taboun0_14(depth=depth, time_limit=600.0, use_book=False, **switches)
    bot.choose_move(chess.Board(fen))
    return bot.nodes


class Taboun0_14Tests(unittest.TestCase):
    def test_is_v13_evaluation_under_a_new_search(self) -> None:
        self.assertTrue(issubclass(Taboun0_14, Taboun0_13))
        self.assertIs(Taboun0_14.evaluate, evaluate_pesto)
        self.assertIsNot(Taboun0_14.choose_move, Taboun0_13.choose_move)

    def test_every_switch_off_plays_like_v13_at_depth_three(self) -> None:
        for fen, _ in DEPTH_3_MOVES:
            with self.subTest(fen=fen):
                expected = Taboun0_13(depth=3, time_limit=600.0, use_book=False).choose_move(chess.Board(fen))
                bot = Taboun0_14(depth=3, time_limit=600.0, use_book=False, **EVERY_SWITCH_OFF)
                self.assertEqual(bot.choose_move(chess.Board(fen)), expected)

    def test_depth_three_moves_are_unchanged(self) -> None:
        for fen, expected in DEPTH_3_MOVES_V14:
            with self.subTest(fen=fen):
                bot = Taboun0_14(depth=3, time_limit=600.0, use_book=False)
                self.assertEqual(bot.choose_move(chess.Board(fen)).uci(), expected)

    def test_finds_mate_in_one_at_fixed_depth(self) -> None:
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        move = Taboun0_14(depth=2, time_limit=60.0, use_book=False).choose_move(board)
        self.assertEqual(move.uci(), "h5f7")

    def test_finds_the_zugzwang_mate_in_two_with_every_switch_on(self) -> None:
        board = chess.Board(ZUGZWANG_MATE_IN_TWO)
        before = snapshot(board)
        move = Taboun0_14(depth=3, time_limit=60.0, use_book=False).choose_move(board)
        self.assertEqual(move.uci(), "a1a6")
        self.assertEqual(snapshot(board), before)

    def test_each_technique_searches_fewer_nodes_at_depth_four(self) -> None:
        baseline = sum(nodes_at_depth(fen, 4, **EVERY_SWITCH_OFF) for fen in NODE_COUNT_POSITIONS)
        for switch in EVERY_SWITCH_OFF:
            with self.subTest(switch=switch):
                alone = dict(EVERY_SWITCH_OFF, **{switch: True})
                nodes = sum(nodes_at_depth(fen, 4, **alone) for fen in NODE_COUNT_POSITIONS)
                self.assertLess(nodes, baseline)
        everything = sum(nodes_at_depth(fen, 4) for fen in NODE_COUNT_POSITIONS)
        self.assertLess(everything, baseline // 2)

    def test_null_move_stays_off_without_real_material(self) -> None:
        self.assertFalse(has_non_pawn_material(chess.Board("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1")))
        self.assertFalse(has_non_pawn_material(chess.Board("8/8/8/4k3/8/8/2B1P3/4K3 w - - 0 1")))
        self.assertTrue(has_non_pawn_material(chess.Board("8/8/8/4k3/8/8/2BNP3/4K3 w - - 0 1")))
        self.assertTrue(has_non_pawn_material(chess.Board("8/8/8/4k3/8/8/4P3/R3K3 w - - 0 1")))
        self.assertFalse(has_non_pawn_material(chess.Board("8/8/8/4k3/8/8/4P3/R3K3 b - - 0 1")))

    def test_reports_depth_and_nodes_of_the_last_search(self) -> None:
        bot = Taboun0_14(depth=3, time_limit=60.0, use_book=False)
        bot.choose_move(chess.Board(DEPTH_3_MOVES[0][0]))
        self.assertEqual(bot.depth_reached, 3)
        self.assertGreater(bot.nodes, 0)

    def test_book_can_be_disabled_and_is_on_by_default(self) -> None:
        with patch("src.bot.taboun0_14.choose_book_move") as book:
            move = Taboun0_14(depth=1, time_limit=0.05, use_book=False).choose_move(chess.Board())
        self.assertIn(move, chess.Board().legal_moves)
        book.assert_not_called()

        book_move = chess.Move.from_uci("e2e4")
        with patch("src.bot.taboun0_14.choose_book_move", return_value=book_move) as book:
            self.assertEqual(Taboun0_14().choose_move(chess.Board()), book_move)
        book.assert_called_once()

    def test_respects_a_short_budget_and_leaves_the_board_intact(self) -> None:
        board = chess.Board("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11")
        before = snapshot(board)
        started = time.perf_counter()
        move = Taboun0_14(time_limit=0.02, use_book=False).choose_move(board)
        elapsed = time.perf_counter() - started
        self.assertIn(move, board.legal_moves)
        self.assertEqual(snapshot(board), before)
        self.assertLess(elapsed, 0.15)

    def test_missing_tablebase_folder_is_ignored(self) -> None:
        bot = Taboun0_14(depth=2, time_limit=60.0, use_book=False, syzygy_path="/no/such/folder")
        move = bot.choose_move(chess.Board("8/8/8/4k3/8/8/4P3/R3K3 w - - 0 1"))
        self.assertIsNone(bot.tablebase())
        self.assertIn(move, chess.Board("8/8/8/4k3/8/8/4P3/R3K3 w - - 0 1").legal_moves)


class FakeTablebase:
    """Answers like a tablebase for the children of one position."""

    def __init__(self, verdicts: dict[str, tuple[int, int]]) -> None:
        self.verdicts = verdicts

    def probe_wdl(self, board: chess.Board) -> int:
        return self.verdicts[board.fen()][0]

    def probe_dtz(self, board: chess.Board) -> int:
        return self.verdicts[board.fen()][1]


class TablebaseRootTests(unittest.TestCase):
    def test_prefers_the_shortest_win_then_a_draw_over_a_loss(self) -> None:
        board = chess.Board("8/8/8/8/8/4k3/8/4K2R w - - 0 1")
        verdicts = {}
        for move in board.legal_moves:
            board.push(move)
            # From the opponent's side: -2 means we win, 0 a draw, 2 we lose.
            if move.uci() == "h1h3":
                verdicts[board.fen()] = (-2, -12)
            elif move.uci() == "h1h2":
                verdicts[board.fen()] = (-2, -4)
            elif move.uci() == "e1f1":
                verdicts[board.fen()] = (2, 6)
            else:
                verdicts[board.fen()] = (0, 0)
            board.pop()
        choice = tablebase_root_move(FakeTablebase(verdicts), board)
        self.assertEqual(choice.uci(), "h1h2")

    def test_gives_up_when_a_child_is_missing(self) -> None:
        board = chess.Board("8/8/8/8/8/4k3/8/4K2R w - - 0 1")
        self.assertIsNone(tablebase_root_move(FakeTablebase({}), board))

    def test_search_reads_a_tablebase_verdict_as_a_decisive_score(self) -> None:
        board = chess.Board("8/8/8/8/8/4k3/8/4K2R b - - 0 1")
        fake = FakeTablebase({board.fen(): (2, 3)})
        search = Search(
            deadline=None,
            table={},
            max_table_entries=16,
            evaluate=evaluate_pesto,
            history=[[0] * 4096, [0] * 4096],
            killer_moves=False,
            history_heuristic=False,
            null_move=False,
            pvs=False,
            late_move_reductions=False,
            futility_pruning=False,
            tablebase=fake,
            tablebase_pieces=5,
            quiescence_depth=0,
        )
        self.assertGreater(search.probe_tablebase(board), 100_000)
        board.castling_rights = chess.BB_H1
        self.assertIsNone(search.probe_tablebase(board))


if __name__ == "__main__":
    unittest.main()
