import random
import unittest

import chess
import numpy as np

from src.evaluation.king_nnue_evaluation_function import (
    TOTAL_INPUTS,
    NnueAccumulator,
    evaluate_with_weights,
    king_info,
    perspective_indices,
)
from src.evaluation.neural_evaluation_function import SCALE
from src.evaluation.nnue_evaluation_function import BUCKETS, phase_bucket, screlu

MIDDLEGAMES = [
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11",
    "8/pp3k2/2p2np1/3p1p2/3P1P1P/2P2N2/PP4K1/8 w - - 0 32",
]


def random_weights(hidden1: int = 16, hidden2: int = 8, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "w1": rng.normal(0, 0.1, (TOTAL_INPUTS, hidden1)).astype(np.float32),
        "b1": rng.normal(0, 0.1, hidden1).astype(np.float32),
        "w2": rng.normal(0, 0.1, (2 * hidden1, hidden2)).astype(np.float32),
        "b2": rng.normal(0, 0.1, hidden2).astype(np.float32),
        "w3": rng.normal(0, 0.1, (BUCKETS, hidden2)).astype(np.float32),
        "b3": rng.normal(0, 0.1, BUCKETS).astype(np.float32),
    }


class KingPerspectiveTests(unittest.TestCase):
    def test_horizontal_mirror_puts_kings_on_a_to_d(self) -> None:
        # White king on g1 flips to b1 (same bucket as a White king already on b1).
        self.assertEqual(king_info(chess.WHITE, chess.G1)[0], king_info(chess.WHITE, chess.B1)[0])
        self.assertEqual(king_info(chess.WHITE, chess.E1)[0], king_info(chess.WHITE, chess.D1)[0])
        self.assertEqual(king_info(chess.WHITE, chess.G1)[1], 7)
        self.assertEqual(king_info(chess.WHITE, chess.B1)[1], 0)

    def test_horizontally_mirrored_board_reads_identically(self) -> None:
        # King on g1 + rook on f1 + pawn on h2 is the mirror of king on b1 + rook on c1 + pawn on a2.
        right = chess.Board("4k3/8/8/8/8/8/7P/5RK1 w - - 0 1")
        left = chess.Board("3k4/8/8/8/8/8/P7/1KR5 w - - 0 1")
        self.assertEqual(
            sorted(perspective_indices(right, chess.WHITE)),
            sorted(perspective_indices(left, chess.WHITE)),
        )

    def test_color_mirrored_board_swaps_white_and_black_perspectives(self) -> None:
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                mirrored = board.mirror()
                self.assertEqual(
                    sorted(perspective_indices(board, chess.WHITE)),
                    sorted(perspective_indices(mirrored, chess.BLACK)),
                )
                self.assertEqual(
                    sorted(perspective_indices(board, chess.BLACK)),
                    sorted(perspective_indices(mirrored, chess.WHITE)),
                )


class KingNnueEvaluationTests(unittest.TestCase):
    def test_matches_the_full_matrix_product(self) -> None:
        weights = random_weights()
        for fen in MIDDLEGAMES:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                white_in = np.zeros(TOTAL_INPUTS, dtype=np.float32)
                black_in = np.zeros(TOTAL_INPUTS, dtype=np.float32)
                white_in[perspective_indices(board, chess.WHITE)] = 1
                black_in[perspective_indices(board, chess.BLACK)] = 1
                white = screlu(white_in @ weights["w1"] + weights["b1"])
                black = screlu(black_in @ weights["w1"] + weights["b1"])
                hidden1 = np.concatenate((white, black)) if board.turn == chess.WHITE else np.concatenate((black, white))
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


class AccumulatorTests(unittest.TestCase):
    def assert_matches_scratch(
        self,
        board: chess.Board,
        accumulator: NnueAccumulator,
        weights: dict,
    ) -> None:
        expected = evaluate_with_weights(board, weights)
        actual = accumulator.evaluate(board)
        self.assertAlmostEqual(actual, expected, delta=1)

    def test_special_moves_match_scratch_evaluation(self) -> None:
        weights = random_weights()
        # Castling both sides, en passant, promotions, capture-promotions, king crossings.
        scenarios = [
            (
                "r3k2r/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/R3K2R w KQkq - 0 1",
                ["e1g1", "e8c8", "f1e1", "d8d2", "g1f1", "c8b8"],
            ),
            (
                "r3k2r/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/R3K2R w KQkq - 0 1",
                ["e1c1", "e8g8", "c1b1", "g8h8"],
            ),
            (
                "4k3/2p5/8/3P4/8/8/8/4K3 b - - 0 1",
                ["c7c5", "d5c6", "e8d8", "c6c7", "d8e7", "c7c8q"],
            ),
            (
                "1n2k3/2P5/8/8/4p3/8/3P4/4K3 w - - 0 1",
                ["c7b8n", "e8d7", "d2d4", "e4d3", "e1d2", "d7c6"],
            ),
        ]
        for fen, uci_moves in scenarios:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                acc = NnueAccumulator(board, weights)
                self.assert_matches_scratch(board, acc, weights)
                for uci in uci_moves:
                    move = chess.Move.from_uci(uci)
                    acc.push(board, move)
                    board.push(move)
                    self.assert_matches_scratch(board, acc, weights)
                # Pop all moves and verify every restored ply still matches.
                for _ in uci_moves:
                    board.pop()
                    acc.pop()
                    self.assert_matches_scratch(board, acc, weights)

    def test_lazy_multi_ply_pushes_and_king_refreshes_match_scratch(self) -> None:
        weights = random_weights()
        rng = random.Random(123)
        board = chess.Board("r3k2r/pppq1ppp/2npbn2/4p3/2B1P3/2NP1N2/PPP2PPP/R2QK2R w KQkq - 0 8")
        acc = NnueAccumulator(board, weights)

        # Simulate a tree search: push several plies without always evaluating, then pop and branch.
        for _ in range(40):
            depth = rng.randint(1, 5)
            pushed = 0
            for ply in range(depth):
                moves = list(board.legal_moves)
                if not moves:
                    break
                move = rng.choice(moves)
                acc.push(board, move)
                board.push(move)
                pushed += 1
                # Evaluate only on some plies (including the leaf) to exercise lazy propagation.
                if ply == depth - 1 or rng.random() < 0.4:
                    self.assert_matches_scratch(board, acc, weights)
            for _ in range(pushed):
                board.pop()
                acc.pop()
            self.assert_matches_scratch(board, acc, weights)


if __name__ == "__main__":
    unittest.main()
