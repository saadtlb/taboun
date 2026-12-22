import importlib.util
import unittest

import chess

TRAINING_INSTALLED = importlib.util.find_spec("datasets") is not None

if TRAINING_INSTALLED:
    from src.training.prepare_data import best_line, is_quiet, phase_of, positions


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class PrepareDataTests(unittest.TestCase):
    def test_groups_the_rows_of_each_position(self) -> None:
        rows = [
            {"fen": "8/8/8/8/8/8/8/K6k w - - 0 1"},
            {"fen": "8/8/8/8/8/8/8/K6k w - - 3 9"},  # same position, other move counters
            {"fen": "8/8/8/8/8/8/8/K6k b - - 0 1"},
        ]
        groups = list(positions(rows))
        self.assertEqual([fen for fen, group in groups], ["8/8/8/8/8/8/8/K6k w - -", "8/8/8/8/8/8/8/K6k b - -"])
        self.assertEqual([len(group) for fen, group in groups], [2, 1])

    def test_keeps_the_best_line_of_the_deepest_analysis_for_black(self) -> None:
        # Black to move. Lichess scores from White's side: +69 is Black's best line.
        fen = "7r/1p3k2/p1bPR3/5p2/2B2P1p/8/PP4P1/3K4 b - -"
        group = [
            {"line": "h8a8 d1e1", "depth": 46, "cp": 229, "mate": None},
            {"line": "f7g7 e6e2", "depth": 46, "cp": 69, "mate": None},
            {"line": "h8d8 d1e1", "depth": 46, "cp": 163, "mate": None},
            {"line": "c6d7 e6e2", "depth": 22, "cp": -50, "mate": None},  # shallower, ignored
        ]
        self.assertEqual(best_line(fen, group), (-69, "f7g7"))

    def test_rejects_shallow_analyses_and_mates(self) -> None:
        fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -"
        self.assertIsNone(best_line(fen, [{"line": "g1f3", "depth": 12, "cp": 20, "mate": None}]))
        self.assertIsNone(best_line(fen, [{"line": "g1f3", "depth": 30, "cp": None, "mate": 3}]))

    def test_quiet_means_no_check_capture_or_promotion(self) -> None:
        opening = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
        self.assertTrue(is_quiet(opening, "g1f3"))
        self.assertFalse(is_quiet(opening, "e4d5"))  # a capture
        self.assertFalse(is_quiet(opening, ""))  # no line
        in_check = chess.Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1")
        self.assertFalse(is_quiet(in_check, "e8d8"))
        promotion = chess.Board("8/4P1k1/8/8/8/8/8/4K3 w - - 0 1")
        self.assertFalse(is_quiet(promotion, "e7e8q"))

    def test_phases(self) -> None:
        self.assertEqual(phase_of(chess.Board()), "opening")
        self.assertEqual(phase_of(chess.Board("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1")), "endgame")
        self.assertEqual(phase_of(chess.Board("r2qk3/pppppppp/8/8/8/8/PPPPPPPP/R2QK3 w - - 0 1")), "middlegame")


if __name__ == "__main__":
    unittest.main()
