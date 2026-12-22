import unittest

import chess
import numpy as np

from src.evaluation.neural_evaluation_function import INPUTS, SCALE, input_indices
from src.evaluation.nnue_evaluation_function import (
    BUCKETS,
    both_perspectives,
    evaluate_with_weights,
    phase_bucket,
    screlu,
)

MIDDLEGAMES = [
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11",
    "8/pp3k2/2p2np1/3p1p2/3P1P1P/2P2N2/PP4K1/8 w - - 0 32",
]


def random_weights(hidden1: int = 16, hidden2: int = 8, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "w1": rng.normal(0, 0.1, (INPUTS, hidden1)).astype(np.float32),
        "b1": rng.normal(0, 0.1, hidden1).astype(np.float32),
        "w2": rng.normal(0, 0.1, (2 * hidden1, hidden2)).astype(np.float32),
        "b2": rng.normal(0, 0.1, hidden2).astype(np.float32),
        "w3": rng.normal(0, 0.1, (BUCKETS, hidden2)).astype(np.float32),
        "b3": rng.normal(0, 0.1, BUCKETS).astype(np.float32),
    }


class PerspectiveTests(unittest.TestCase):
    def test_own_perspective_matches_1_1_input_indices(self) -> None:
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                own, _ = both_perspectives(board)
                self.assertEqual(sorted(own), sorted(input_indices(board)))

    def test_mirrored_board_keeps_both_perspectives_identical(self) -> None:
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                own, opp = both_perspectives(board)
                mirrored_own, mirrored_opp = both_perspectives(board.mirror())
                self.assertEqual(sorted(own), sorted(mirrored_own))
                self.assertEqual(sorted(opp), sorted(mirrored_opp))


class PhaseBucketTests(unittest.TestCase):
    def test_start_position_is_in_the_last_bucket(self) -> None:
        self.assertEqual(phase_bucket(chess.Board()), BUCKETS - 1)

    def test_bare_kings_are_in_the_first_bucket(self) -> None:
        self.assertEqual(phase_bucket(chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")), 0)

    def test_mirrored_board_keeps_the_same_bucket(self) -> None:
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                self.assertEqual(phase_bucket(board), phase_bucket(board.mirror()))


class NnueEvaluationTests(unittest.TestCase):
    def test_screlu_clips_and_squares(self) -> None:
        values = np.array([-2.0, 0.0, 0.5, 1.0, 3.0], dtype=np.float32)
        expected = np.array([0.0, 0.0, 0.25, 1.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(screlu(values), expected)

    def test_matches_the_full_matrix_product(self) -> None:
        weights = random_weights()
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                own_indices, opp_indices = both_perspectives(board)
                own_inputs = np.zeros(INPUTS, dtype=np.float32)
                opp_inputs = np.zeros(INPUTS, dtype=np.float32)
                own_inputs[own_indices] = 1
                opp_inputs[opp_indices] = 1
                own = screlu(own_inputs @ weights["w1"] + weights["b1"])
                opp = screlu(opp_inputs @ weights["w1"] + weights["b1"])
                hidden1 = np.concatenate((own, opp))
                hidden2 = screlu(hidden1 @ weights["w2"] + weights["b2"])
                bucket = phase_bucket(board)
                score = (hidden2 @ weights["w3"][bucket] + weights["b3"][bucket]) * SCALE
                if board.turn == chess.BLACK:
                    score = -score
                self.assertAlmostEqual(evaluate_with_weights(board, weights), score, delta=1)

    def test_mirrored_position_has_the_opposite_score(self) -> None:
        weights = random_weights()
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                mirrored = evaluate_with_weights(board.mirror(), weights)
                self.assertAlmostEqual(mirrored, -evaluate_with_weights(board, weights), delta=1)


if __name__ == "__main__":
    unittest.main()
