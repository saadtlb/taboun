import importlib.util
import random
import tempfile
import unittest
from pathlib import Path

import chess

TRAINING_INSTALLED = importlib.util.find_spec("pyarrow") is not None

if TRAINING_INSTALLED:
    from src.training.selfplay import (
        append_unique,
        extract_pgn_positions,
        is_quiet_move,
        random_opening,
    )

SAMPLE_PGN = """[Event "Test"]
[White "taboun1_2"]
[Black "taboun0_14"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d3 d6 6. O-O O-O 1-0

[Event "Other"]
[White "taboun0_13"]
[Black "taboun0_14"]
[Result "0-1"]

1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 0-1
"""


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class SelfplayTests(unittest.TestCase):
    def test_is_quiet_move(self) -> None:
        board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
        self.assertTrue(is_quiet_move(board, chess.Move.from_uci("g1f3")))
        self.assertFalse(is_quiet_move(board, chess.Move.from_uci("e4d5")))
        in_check = chess.Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1")
        self.assertFalse(is_quiet_move(in_check, chess.Move.from_uci("e8d8")))

    def test_random_opening_plays_requested_plies_without_ending_game(self) -> None:
        rng = random.Random(0)
        board = random_opening(rng, plies=8)
        self.assertEqual(len(board.move_stack), 8)
        self.assertFalse(board.is_game_over(claim_draw=True))

    def test_extract_pgn_positions_filters_bot_and_assigns_side_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pgn_path = Path(directory) / "games.pgn"
            pgn_path.write_text(SAMPLE_PGN, encoding="utf-8")
            rows = extract_pgn_positions(pgn_path, "taboun1_2")
        # Only game 1 (12 plies, plies 8..11 kept = 4 positions).
        self.assertEqual(len(rows), 4)
        # Game 1 was 1-0: White-to-move positions get 1.0, Black-to-move get 0.0.
        for fen, result in rows:
            side = fen.split()[1]
            self.assertEqual(result, 1.0 if side == "w" else 0.0)

    def test_append_unique_deduplicates_and_respects_limit(self) -> None:
        seen = set()
        train = {"fen": [], "cp": [], "result": []}
        val = {"fen": [], "cp": [], "result": []}
        rows = [
            ("4k3/8/8/8/8/8/8/4K3 w - -", 0, 0.5),
            ("4k3/8/8/8/8/8/8/4K3 w - -", 10, 1.0),  # duplicate FEN
            ("4k3/8/8/8/8/8/4P3/4K3 w - -", 120, 1.0),
            ("4k3/8/8/8/8/8/4R3/4K3 w - -", 500, 1.0),
        ]
        added = append_unique(rows, seen, train, val, limit=2)
        self.assertEqual(added, 2)
        self.assertEqual(len(train["fen"]) + len(val["fen"]), 2)


if __name__ == "__main__":
    unittest.main()
