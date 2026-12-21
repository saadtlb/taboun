from __future__ import annotations

import unittest

import chess

from src.training.prepare_data import (
    collapse_fen_group,
    collect_curated_rows,
    fen_key,
    is_quiet_position,
    phase_bucket,
    split_for_fen,
)


class PrepareDataTests(unittest.TestCase):
    def test_collapse_picks_deepest_and_best_line_for_black(self) -> None:
        # Black to move; White is slightly better (+69 is best for Black, +229 worst).
        key = "7r/1p3k2/p1bPR3/5p2/2B2P1p/8/PP4P1/3K4 b - -"
        rows = [
            {"fen": key, "line": "h8a8 d1e1", "depth": 46, "cp": 229, "mate": None},
            {"fen": key, "line": "f7g7 e6e2", "depth": 46, "cp": 69, "mate": None},
            {"fen": key, "line": "h8d8 d1e1", "depth": 46, "cp": 163, "mate": None},
            {"fen": key, "line": "f7g7 e6e2", "depth": 22, "cp": 10, "mate": None},
        ]
        record = collapse_fen_group(key, rows, min_depth=20, quiet_only=True)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record["depth"], 46)
        self.assertEqual(record["best_move"], "f7g7")
        self.assertEqual(record["cp_stm"], -69)
        self.assertEqual(record["sharpness"], 94)  # -69 - (-163)
        self.assertTrue(record["is_quiet"])

    def test_collapse_filters_mates_shallow_and_captures(self) -> None:
        key = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -"
        # e4d5 is a capture -> rejected when quiet_only=True, kept when quiet_only=False.
        capture_rows = [{"fen": key, "line": "e4d5 d8d5", "depth": 25, "cp": 30, "mate": None}]
        self.assertIsNone(collapse_fen_group(key, capture_rows, quiet_only=True))
        self.assertIsNotNone(collapse_fen_group(key, capture_rows, quiet_only=False))

        # Shallow depth and mate rows are rejected.
        self.assertIsNone(collapse_fen_group(key, [{"fen": key, "line": "g1f3", "depth": 12, "cp": 20, "mate": None}]))
        self.assertIsNone(collapse_fen_group(key, [{"fen": key, "line": "g1f3", "depth": 30, "cp": None, "mate": 3}]))

    def test_is_quiet_rejects_check(self) -> None:
        in_check = chess.Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1")
        self.assertFalse(is_quiet_position(in_check, "e8d8"))

    def test_collect_deduplicates_fens_and_splits_deterministically(self) -> None:
        fens = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
            "8/5pk1/6p1/8/8/6P1/5PK1/8 w - -",
        ]
        stream = [
            {"fen": fens[0], "line": "e7e5", "depth": 25, "cp": 25, "mate": None},
            {"fen": fens[0], "line": "c7c5", "depth": 25, "cp": 35, "mate": None},
            {"fen": fens[1], "line": "g1f3", "depth": 25, "cp": 30, "mate": None},
            # Duplicate of fens[0] appearing later in the stream must be ignored.
            {"fen": fens[0], "line": "e7e5", "depth": 30, "cp": 20, "mate": None},
            {"fen": fens[2], "line": "g2f3", "depth": 30, "cp": 0, "mate": None},
        ]
        splits = collect_curated_rows(stream, target_rows=10, min_depth=20, progress_every=0)
        all_rows = splits["train"] + splits["val"] + splits["test"]
        kept_fens = [r["fen"] for r in all_rows]
        self.assertEqual(len(kept_fens), len(set(kept_fens)))
        self.assertEqual(len(kept_fens), 3)
        for row in all_rows:
            self.assertEqual(split_for_fen(row["fen"]), split_for_fen(fen_key(row["fen"])))

    def test_phase_buckets(self) -> None:
        self.assertEqual(phase_bucket(24), "opening")
        self.assertEqual(phase_bucket(12), "middlegame")
        self.assertEqual(phase_bucket(4), "endgame")


if __name__ == "__main__":
    unittest.main()
