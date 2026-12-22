import importlib.util
import unittest

import chess
import numpy as np

from src.evaluation.neural_evaluation_function import INPUTS, SCALE, evaluate_with_weights, input_indices

TRAINING_INSTALLED = importlib.util.find_spec("torch") is not None

if TRAINING_INSTALLED:
    import torch

    from src.training.train import make_network, network_weights


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class TrainTests(unittest.TestCase):
    def test_the_bot_scores_like_the_trained_network(self) -> None:
        torch.manual_seed(0)
        network = make_network()
        weights = network_weights(network)
        for fen in [
            chess.STARTING_FEN,
            "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ]:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                inputs = torch.zeros(INPUTS)
                inputs[input_indices(board)] = 1
                with torch.no_grad():
                    score = network(inputs).item() * SCALE
                if board.turn == chess.BLACK:
                    score = -score
                self.assertAlmostEqual(evaluate_with_weights(board, weights), score, delta=1)

    def test_weights_have_the_layout_the_bot_reads(self) -> None:
        weights = network_weights(make_network())
        self.assertEqual(weights["w1"].shape, (INPUTS, 128))
        self.assertEqual(weights["w2"].shape, (128, 32))
        self.assertEqual(weights["w3"].shape, (32,))
        self.assertEqual(weights["b3"].shape, ())
        self.assertTrue(weights["w1"].flags["C_CONTIGUOUS"])  # rows are read one by one
        self.assertEqual(weights["w1"].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
