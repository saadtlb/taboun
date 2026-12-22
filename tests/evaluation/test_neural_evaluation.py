import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from src.evaluation.neural_evaluation_function import (
    INPUTS,
    SCALE,
    evaluate_with_weights,
    input_indices,
    read_weights,
)

MIDDLEGAMES = [
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11",
    "8/pp3k2/2p2np1/3p1p2/3P1P1P/2P2N2/PP4K1/8 w - - 0 32",
]


def random_weights(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "w1": rng.normal(0, 0.1, (INPUTS, 16)).astype(np.float32),
        "b1": rng.normal(0, 0.1, 16).astype(np.float32),
        "w2": rng.normal(0, 0.1, (16, 8)).astype(np.float32),
        "b2": rng.normal(0, 0.1, 8).astype(np.float32),
        "w3": rng.normal(0, 0.1, 8).astype(np.float32),
        "b3": np.float32(0.1),
    }


class InputTests(unittest.TestCase):
    def test_start_position_has_one_input_per_piece(self) -> None:
        indices = input_indices(chess.Board())
        self.assertEqual(len(indices), 32)
        self.assertEqual(len(set(indices)), 32)
        self.assertIn(0 * 64 + chess.A2, indices)  # our pawn on a2
        self.assertIn(11 * 64 + chess.E8, indices)  # the opponent's king on e8

    def test_black_to_move_sees_the_board_from_its_side(self) -> None:
        indices = input_indices(chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1"))
        # Our king, on e8, reads as e1; the opponent's king, on e1, reads as e8.
        self.assertEqual(sorted(indices), [5 * 64 + chess.E1, 11 * 64 + chess.E8])

    def test_mirrored_position_has_the_same_inputs(self) -> None:
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                self.assertEqual(sorted(input_indices(board)), sorted(input_indices(board.mirror())))


class EvaluationTests(unittest.TestCase):
    def test_matches_the_full_matrix_product(self) -> None:
        weights = random_weights()
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                inputs = np.zeros(INPUTS, dtype=np.float32)
                inputs[input_indices(board)] = 1
                hidden1 = np.maximum(inputs @ weights["w1"] + weights["b1"], 0)
                hidden2 = np.maximum(hidden1 @ weights["w2"] + weights["b2"], 0)
                score = (hidden2 @ weights["w3"] + weights["b3"]) * SCALE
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

    def test_reads_a_weights_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.npz"
            np.savez(path, **random_weights())
            weights = read_weights(path)
        self.assertEqual(weights["w1"].shape, (INPUTS, 16))

    def test_missing_weights_raise_a_clear_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            read_weights(Path("/no/such/weights.npz"))


if __name__ == "__main__":
    unittest.main()
