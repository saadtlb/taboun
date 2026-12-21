from __future__ import annotations

import unittest

import chess

from src.nn.encoding import (
    NUM_FEATURES,
    active_features,
    cp_to_wdl,
    encode_fen,
    wdl_to_cp,
)

SAMPLE_FENS = (
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "7r/1p3k2/p1bPR3/5p2/2B2P1p/8/PP4P1/3K4 b - - 0 1",
)


class EncodingTests(unittest.TestCase):
    def test_encode_fen_matches_active_features(self) -> None:
        for fen in SAMPLE_FENS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                from_board = sorted(active_features(board))
                from_fen = encode_fen(fen)
                self.assertEqual(from_board, from_fen)
                self.assertTrue(all(0 <= idx < NUM_FEATURES for idx in from_board))
                self.assertEqual(len(from_board), len(board.piece_map()))

    def test_mirror_symmetry_preserves_feature_set(self) -> None:
        for fen in SAMPLE_FENS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                mirrored = board.mirror()
                self.assertEqual(
                    sorted(active_features(board)),
                    sorted(active_features(mirrored)),
                )

    def test_cp_wdl_round_trip_and_monotonicity(self) -> None:
        self.assertAlmostEqual(cp_to_wdl(0), 0.5, places=6)
        self.assertEqual(wdl_to_cp(0.5), 0)
        for cp in (-1200, -400, -100, 0, 100, 400, 1200):
            self.assertAlmostEqual(wdl_to_cp(cp_to_wdl(cp)), cp, delta=1)
        self.assertLess(cp_to_wdl(-200), cp_to_wdl(0))
        self.assertLess(cp_to_wdl(0), cp_to_wdl(200))


if __name__ == "__main__":
    unittest.main()
