import importlib.util
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from src.evaluation.king_nnue_evaluation_function import (
    TOTAL_INPUTS,
    evaluate_with_weights as evaluate_king_nnue_with_weights,
    perspective_indices as king_perspective_indices,
)
from src.evaluation.neural_evaluation_function import (
    INPUTS,
    SCALE,
    evaluate_with_weights as evaluate_mlp_with_weights,
    input_indices,
)
from src.evaluation.nnue_evaluation_function import (
    BUCKETS,
    both_perspectives,
    evaluate_with_weights as evaluate_nnue_with_weights,
    phase_bucket,
)

TRAINING_INSTALLED = importlib.util.find_spec("torch") is not None

if TRAINING_INSTALLED:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from src.training.train_1_1 import make_network, network_weights as mlp_weights
    from src.training.train_1_2 import (
        HIDDEN1,
        HIDDEN2,
        MAX_PIECES,
        NnueNetwork,
        mirror_files,
        network_weights as nnue_weights,
        read_positions,
    )
    from src.training.train_1_3 import (
        WDL_WEIGHT,
        KingNnueNetwork,
        blend_target,
        network_weights as king_nnue_weights,
        read_dataset,
    )

POSITIONS = [
    chess.STARTING_FEN,
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
]


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class Train1_1Tests(unittest.TestCase):
    def test_the_bot_scores_like_the_trained_network(self) -> None:
        torch.manual_seed(0)
        network = make_network()
        weights = mlp_weights(network)
        for fen in POSITIONS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                inputs = torch.zeros(INPUTS)
                inputs[input_indices(board)] = 1
                with torch.no_grad():
                    score = network(inputs).item() * SCALE
                if board.turn == chess.BLACK:
                    score = -score
                self.assertAlmostEqual(evaluate_mlp_with_weights(board, weights), score, delta=1)

    def test_weights_have_the_layout_the_bot_reads(self) -> None:
        weights = mlp_weights(make_network())
        self.assertEqual(weights["w1"].shape, (INPUTS, 128))
        self.assertEqual(weights["w2"].shape, (128, 32))
        self.assertEqual(weights["w3"].shape, (32,))
        self.assertEqual(weights["b3"].shape, ())
        self.assertTrue(weights["w1"].flags["C_CONTIGUOUS"])  # rows are read one by one
        self.assertEqual(weights["w1"].dtype, np.float32)


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class Train1_2Tests(unittest.TestCase):
    def test_the_bot_scores_like_the_trained_network(self) -> None:
        torch.manual_seed(0)
        network = NnueNetwork()
        weights = nnue_weights(network)
        for fen in POSITIONS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                own = torch.full((1, MAX_PIECES), INPUTS, dtype=torch.int32)
                opponent = torch.full((1, MAX_PIECES), INPUTS, dtype=torch.int32)
                own_indices, opponent_indices = both_perspectives(board)
                own[0, : len(own_indices)] = torch.tensor(own_indices, dtype=torch.int32)
                opponent[0, : len(opponent_indices)] = torch.tensor(opponent_indices, dtype=torch.int32)
                bucket = torch.tensor([phase_bucket(board)], dtype=torch.long)
                with torch.no_grad():
                    score = network(own, opponent, bucket).item() * SCALE
                if board.turn == chess.BLACK:
                    score = -score
                self.assertAlmostEqual(evaluate_nnue_with_weights(board, weights), score, delta=1)

    def test_weights_have_the_layout_the_bot_reads(self) -> None:
        weights = nnue_weights(NnueNetwork())
        self.assertEqual(weights["w1"].shape, (INPUTS, HIDDEN1))
        self.assertEqual(weights["b1"].shape, (HIDDEN1,))
        self.assertEqual(weights["w2"].shape, (2 * HIDDEN1, HIDDEN2))
        self.assertEqual(weights["b2"].shape, (HIDDEN2,))
        self.assertEqual(weights["w3"].shape, (BUCKETS, HIDDEN2))
        self.assertEqual(weights["b3"].shape, (BUCKETS,))
        self.assertTrue(weights["w1"].flags["C_CONTIGUOUS"])  # rows are read one by one
        self.assertEqual(weights["w1"].dtype, np.float32)

    def test_padding_row_stays_zero_after_an_optimizer_step(self) -> None:
        torch.manual_seed(0)
        network = NnueNetwork(hidden1=16, hidden2=8)
        optimizer = torch.optim.AdamW(network.parameters(), lr=1e-2, weight_decay=1e-4)
        own = torch.full((2, MAX_PIECES), INPUTS, dtype=torch.int32)
        opponent = torch.full((2, MAX_PIECES), INPUTS, dtype=torch.int32)
        own[:, 0] = 10
        opponent[:, 0] = 20
        buckets = torch.tensor([0, 7], dtype=torch.long)
        loss = network(own, opponent, buckets).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertEqual(network.features.weight[INPUTS].abs().sum().item(), 0.0)

    def test_mirror_files_flips_a_to_h_and_preserves_padding(self) -> None:
        # Our pawn on a2 (plane 0, square A2) flips to h2; opponent king on c7 (plane 11, square C7) flips to f7.
        pieces = torch.tensor(
            [
                [0 * 64 + chess.A2, 11 * 64 + chess.C7, INPUTS],
                [0 * 64 + chess.A2, 11 * 64 + chess.C7, INPUTS],
            ],
            dtype=torch.int32,
        )
        mask = torch.tensor([True, False])
        mirrored = mirror_files(pieces, mask)
        self.assertEqual(mirrored[0].tolist(), [0 * 64 + chess.H2, 11 * 64 + chess.F7, INPUTS])
        self.assertEqual(mirrored[1].tolist(), pieces[1].tolist())

    def test_read_positions_encodes_perspectives_buckets_and_mirror_flags(self) -> None:
        fens = [" ".join(fen.split()[:4]) for fen in POSITIONS]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.parquet"
            pq.write_table(pa.table({"fen": fens, "cp": [15, -40, 120]}), path)
            own, opponent, buckets, can_mirror, scores = read_positions(path)
        self.assertEqual(tuple(own.shape), (len(POSITIONS), MAX_PIECES))
        self.assertEqual(tuple(opponent.shape), (len(POSITIONS), MAX_PIECES))
        self.assertEqual(buckets.tolist(), [7, 6, 2])
        self.assertEqual(can_mirror.tolist(), [False, True, True])  # startpos has castling rights
        self.assertEqual(scores.tolist(), [15.0, -40.0, 120.0])
        # The endgame position has 10 pieces, so the remaining 22 slots are padded with INPUTS.
        self.assertEqual((own[2] == INPUTS).sum().item(), MAX_PIECES - 10)
        self.assertEqual((opponent[2] == INPUTS).sum().item(), MAX_PIECES - 10)


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class Train1_3Tests(unittest.TestCase):
    def test_merged_factorizer_scores_like_the_trained_network(self) -> None:
        torch.manual_seed(0)
        network = KingNnueNetwork()
        # Give the bucket-specific table non-zero weights too so the merge is truly tested.
        with torch.no_grad():
            network.features.weight[:TOTAL_INPUTS].uniform_(-0.02, 0.02)
        weights = king_nnue_weights(network)
        for fen in POSITIONS:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                own = torch.full((1, MAX_PIECES), TOTAL_INPUTS, dtype=torch.int32)
                opponent = torch.full((1, MAX_PIECES), TOTAL_INPUTS, dtype=torch.int32)
                own_indices = king_perspective_indices(board, board.turn)
                opp_indices = king_perspective_indices(board, not board.turn)
                own[0, : len(own_indices)] = torch.tensor(own_indices, dtype=torch.int32)
                opponent[0, : len(opp_indices)] = torch.tensor(opp_indices, dtype=torch.int32)
                bucket = torch.tensor([phase_bucket(board)], dtype=torch.long)
                with torch.no_grad():
                    score = network(own, opponent, bucket).item() * SCALE
                if board.turn == chess.BLACK:
                    score = -score
                self.assertAlmostEqual(evaluate_king_nnue_with_weights(board, weights), score, delta=1)

    def test_weights_have_the_layout_the_bot_reads(self) -> None:
        weights = king_nnue_weights(KingNnueNetwork())
        self.assertEqual(weights["w1"].shape, (TOTAL_INPUTS, HIDDEN1))
        self.assertEqual(weights["b1"].shape, (HIDDEN1,))
        self.assertEqual(weights["w2"].shape, (2 * HIDDEN1, HIDDEN2))
        self.assertEqual(weights["b2"].shape, (HIDDEN2,))
        self.assertEqual(weights["w3"].shape, (BUCKETS, HIDDEN2))
        self.assertEqual(weights["b3"].shape, (BUCKETS,))
        self.assertTrue(weights["w1"].flags["C_CONTIGUOUS"])
        self.assertEqual(weights["w1"].dtype, np.float32)

    def test_padding_rows_stay_zero_after_an_optimizer_step(self) -> None:
        torch.manual_seed(0)
        network = KingNnueNetwork(hidden1=16, hidden2=8)
        optimizer = torch.optim.AdamW(network.parameters(), lr=1e-2, weight_decay=1e-4)
        own = torch.full((2, MAX_PIECES), TOTAL_INPUTS, dtype=torch.int32)
        opponent = torch.full((2, MAX_PIECES), TOTAL_INPUTS, dtype=torch.int32)
        own[:, 0] = 10
        opponent[:, 0] = 800
        buckets = torch.tensor([0, 7], dtype=torch.long)
        loss = network(own, opponent, buckets).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertEqual(network.features.weight[TOTAL_INPUTS].abs().sum().item(), 0.0)
        self.assertEqual(network.shared.weight[INPUTS].abs().sum().item(), 0.0)

    def test_blend_target_and_read_dataset_handle_optional_result(self) -> None:
        self.assertAlmostEqual(blend_target(0.0, None), 0.5)
        self.assertAlmostEqual(blend_target(0.0, 1.0), 0.5 * (1.0 - WDL_WEIGHT) + WDL_WEIGHT)
        fens = [" ".join(fen.split()[:4]) for fen in POSITIONS]
        with tempfile.TemporaryDirectory() as directory:
            p1 = Path(directory) / "lichess.parquet"
            p2 = Path(directory) / "selfplay.parquet"
            pq.write_table(pa.table({"fen": fens, "cp": [0, 0, 0]}), p1)
            pq.write_table(pa.table({"fen": fens, "cp": [0, 0, 0], "result": [1.0, 0.5, 0.0]}), p2)
            _, _, _, _, targets_lichess = read_dataset(p1)
            _, _, _, _, targets_selfplay = read_dataset(p2)
        self.assertEqual(targets_lichess.tolist(), [0.5, 0.5, 0.5])
        self.assertAlmostEqual(targets_selfplay[0].item(), blend_target(0.0, 1.0), places=5)
        self.assertAlmostEqual(targets_selfplay[2].item(), blend_target(0.0, 0.0), places=5)


if __name__ == "__main__":
    unittest.main()
