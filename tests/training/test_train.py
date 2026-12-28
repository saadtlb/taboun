import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    from src.training import train_1_1
    from src.training.train_1_1 import HF_DATASET_REPO, ensure_dataset, make_network, network_weights as mlp_weights
    from src.training.train_1_2 import (
        HIDDEN1,
        HIDDEN2,
        MAX_PIECES,
        NnueNetwork,
        mirror_files,
        network_weights as nnue_weights,
        read_positions,
    )
    from src.training.prepare_policy_data import is_legal_uci
    from src.training.train_1_3 import (
        WDL_WEIGHT,
        KingNnueNetwork,
        blend_target,
        network_weights as king_nnue_weights,
        read_dataset,
    )
    from src.training.train_1_4 import (
        VALUE_LOSS_WEIGHT,
        ChessTransformer,
        export_onnx,
        read_policy_dataset,
    )
    from src.evaluation.bt4_evaluation_function import (
        encode_board as encode_bt4_board,
        evaluate_with_session as evaluate_bt4_session,
        meta_to_float,
    )
    from src.evaluation.transformer_evaluation_function import (
        encode_board,
        encode_move,
        evaluate_with_session,
        read_session,
    )
    from src.training.prepare_bt4_data import (
        PARQUET_SCHEMA,
        best_lines_bt4,
        mate_plies,
        soft_policy,
        wdl_from_cp,
        wdl_from_mate,
    )
    from src.training.train_1_5 import (
        MLH_LOSS_WEIGHT,
        WDL_LOSS_WEIGHT,
        Bt4ChessTransformer,
        apply_horizontal_mirror,
        build_mirror_tables,
        export_onnx as export_bt4_onnx,
        normalize_uint8_probs,
        read_bt4_dataset,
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

    def test_ensure_dataset_downloads_only_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = Path(directory) / "evals_quiet"
            with mock.patch.object(train_1_1, "snapshot_download") as download:
                ensure_dataset(dataset_dir)
                download.assert_called_once_with(
                    repo_id=HF_DATASET_REPO,
                    repo_type="dataset",
                    allow_patterns="evals_quiet/*",
                    local_dir=Path(directory),
                )
            dataset_dir.mkdir()
            (dataset_dir / "train.parquet").write_bytes(b"")
            (dataset_dir / "val.parquet").write_bytes(b"")
            with mock.patch.object(train_1_1, "snapshot_download") as download:
                ensure_dataset(dataset_dir)
                download.assert_not_called()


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


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class Train1_4Tests(unittest.TestCase):
    def test_exported_onnx_matches_pytorch_outputs(self) -> None:
        torch.manual_seed(0)
        network = ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=64).eval()
        test_fens = POSITIONS + [
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "1n2k3/2P5/8/8/8/8/5p2/4K1N1 w - - 0 1",
        ]
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "taboun1_4.onnx"
            export_onnx(network, model_path, {"best_epoch": 1})
            self.assertTrue(model_path.is_file())
            self.assertTrue(model_path.with_suffix(".json").is_file())
            self.assertFalse(Path(str(model_path) + ".data").exists())
            session = read_session(model_path)

            for fen in test_fens:
                with self.subTest(fen=fen):
                    board = chess.Board(fen)
                    sq_np, meta_np = encode_board(board)
                    with torch.no_grad():
                        pt_policy, pt_value = network(
                            torch.from_numpy(sq_np.astype(np.int64)).unsqueeze(0),
                            torch.from_numpy(meta_np.astype(np.float32)).unsqueeze(0),
                        )
                    ort_priors, ort_value = evaluate_with_session(board, session)
                    expected_value = float(torch.tanh(pt_value[0] * 0.5).item())
                    self.assertAlmostEqual(ort_value, expected_value, places=5)

                    legal_moves = list(board.legal_moves)
                    indices = [encode_move(move, board.turn) for move in legal_moves]
                    expected_probs = torch.softmax(pt_policy[0, indices], dim=0).tolist()
                    for move, expected_prob in zip(legal_moves, expected_probs):
                        self.assertAlmostEqual(ort_priors[move], expected_prob, places=5)

    def test_training_step_reduces_loss(self) -> None:
        torch.manual_seed(0)
        network = ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=64)
        optimizer = torch.optim.AdamW(network.parameters(), lr=3e-3)
        boards = [chess.Board(fen) for fen in POSITIONS]
        sq_list, meta_list, move_list = [], [], []
        for board in boards:
            sq_arr, meta_arr = encode_board(board)
            sq_list.append(sq_arr)
            meta_list.append(meta_arr)
            move_list.append(encode_move(next(iter(board.legal_moves)), board.turn))
        squares = torch.from_numpy(np.stack(sq_list)).long()
        meta = torch.from_numpy(np.stack(meta_list)).float()
        moves = torch.tensor(move_list, dtype=torch.long)
        targets = torch.tensor([0.5, 0.3, 0.7], dtype=torch.float32)

        losses = []
        for _ in range(5):
            policy_logits, value_logit = network(squares, meta)
            loss = (
                torch.nn.functional.cross_entropy(policy_logits, moves)
                + VALUE_LOSS_WEIGHT * torch.nn.functional.binary_cross_entropy_with_logits(value_logit, targets)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0])

    def test_read_policy_dataset_and_legal_uci_check(self) -> None:
        board = chess.Board("1n2k3/2P5/8/8/8/8/8/4K3 w - - 0 1")
        self.assertTrue(is_legal_uci(board, "c7b8q"))
        self.assertTrue(is_legal_uci(board, "c7b8n"))
        self.assertFalse(is_legal_uci(board, "e1e5"))
        self.assertFalse(is_legal_uci(board, ""))

        fens = [" ".join(fen.split()[:4]) for fen in POSITIONS]
        moves = [next(iter(chess.Board(fen).legal_moves)).uci() for fen in POSITIONS]
        with tempfile.TemporaryDirectory() as directory:
            p1 = Path(directory) / "lichess.parquet"
            p2 = Path(directory) / "selfplay.parquet"
            pq.write_table(pa.table({"fen": fens, "move": moves, "cp": [0, 0, 0]}), p1)
            pq.write_table(pa.table({"fen": fens, "move": moves, "cp": [0, 0, 0], "result": [1.0, 0.5, 0.0]}), p2)
            sq1, meta1, mv1, _, tgt1 = read_policy_dataset(p1)
            _, _, _, _, tgt2 = read_policy_dataset(p2)
        self.assertEqual(tuple(sq1.shape), (len(POSITIONS), 64))
        self.assertEqual(tuple(meta1.shape), (len(POSITIONS), 12))
        self.assertEqual(len(mv1), len(POSITIONS))
        self.assertEqual(tgt1.tolist(), [0.5, 0.5, 0.5])
        self.assertAlmostEqual(tgt2[0].item(), blend_target(0.0, 1.0), places=5)
        self.assertAlmostEqual(tgt2[2].item(), blend_target(0.0, 0.0), places=5)


@unittest.skipUnless(TRAINING_INSTALLED, "needs requirements-train.txt")
class Train1_5Tests(unittest.TestCase):
    def test_horizontal_mirror_tables_match_file_flip_for_all_moves_and_promotions(self) -> None:
        mirror_sq, mirror_mv = build_mirror_tables()
        test_fens = [
            "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 b - - 2 11",
            "1n2k3/2P5/8/8/3pP3/8/5p2/4K1N1 w - e3 0 1",
            "1n2k3/2P5/8/8/3pP3/8/5p2/4K1N1 b - - 0 1",
        ]
        for fen in test_fens:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                for move in board.legal_moves:
                    index = encode_move(move, board.turn)
                    flipped_move = chess.Move(
                        move.from_square ^ 7,
                        move.to_square ^ 7,
                        promotion=move.promotion,
                    )
                    expected = encode_move(flipped_move, board.turn)
                    self.assertEqual(int(mirror_mv[index].item()), expected)
                    self.assertEqual(int(mirror_mv[expected].item()), index)
        for sq in range(64):
            self.assertEqual(int(mirror_sq[mirror_sq[sq]].item()), sq)

    def test_exported_bt4_onnx_matches_pytorch_sdpa_and_non_sdpa(self) -> None:
        torch.manual_seed(0)
        network = Bt4ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=48, smol_sq=4, smol_hid=16, smol_gen=8).eval()
        test_fens = POSITIONS + [
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 12 3",
            "1n2k3/2P5/8/8/8/8/5p2/4K1N1 w - - 0 1",
        ]
        with tempfile.TemporaryDirectory() as directory:
            fp32_path = Path(directory) / "taboun1_5.onnx"
            export_bt4_onnx(network, fp32_path, {"best_epoch": 1}, quantize=False)
            self.assertTrue(fp32_path.is_file())
            self.assertTrue(fp32_path.with_suffix(".json").is_file())
            session = read_session(fp32_path)

            for fen in test_fens:
                with self.subTest(fen=fen):
                    board = chess.Board(fen)
                    sq_np, meta_np = encode_bt4_board(board)
                    sq_t = torch.from_numpy(sq_np.astype(np.int64)).unsqueeze(0)
                    meta_t = torch.from_numpy(meta_to_float(meta_np)).unsqueeze(0)
                    with torch.no_grad():
                        pt_policy, pt_wdl, pt_mlh = network(sq_t, meta_t)
                    ort_priors, ort_wdl, ort_mlh = evaluate_bt4_session(board, session)

                    expected_wdl = torch.softmax(pt_wdl[0], dim=0).tolist()
                    for a, b in zip(ort_wdl, expected_wdl):
                        self.assertAlmostEqual(a, b, places=5)
                    self.assertAlmostEqual(ort_mlh, float(pt_mlh[0].item()) * 100.0, places=3)

                    legal_moves = list(board.legal_moves)
                    indices = [encode_move(move, board.turn) for move in legal_moves]
                    expected_probs = torch.softmax(pt_policy[0, indices], dim=0).tolist()
                    for move, expected_prob in zip(legal_moves, expected_probs):
                        self.assertAlmostEqual(ort_priors[move], expected_prob, places=5)

    def test_bt4_data_helpers_and_training_step(self) -> None:
        loss0, draw0, win0 = wdl_from_cp(0.0)
        self.assertAlmostEqual(loss0, win0, places=6)
        self.assertGreater(draw0, 0.4)
        self.assertEqual(wdl_from_mate(3), (0.0, 0.0, 1.0))
        self.assertEqual(wdl_from_mate(-2), (1.0, 0.0, 0.0))
        self.assertEqual(mate_plies(1), 1)
        self.assertEqual(mate_plies(-1), 2)

        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
        group = [
            {"depth": 22, "cp": None, "mate": 1, "line": "e1e8"},
            {"depth": 22, "cp": 500, "mate": None, "line": "e1e7"},
        ]
        extracted = best_lines_bt4(board, group)
        self.assertIsNotNone(extracted)
        assert extracted is not None
        moves_text, probs_text, wdl, _, plies_left = extracted
        self.assertEqual(moves_text.split()[0], "e1e8")
        self.assertEqual(wdl, (0.0, 0.0, 1.0))
        self.assertEqual(plies_left, 1)
        self.assertAlmostEqual(sum(float(p) for p in probs_text.split()), 1.0, places=3)

        fens = [" ".join(fen.split()[:4]) for fen in POSITIONS]
        rows = {field.name: [] for field in PARQUET_SCHEMA}
        for fen in fens:
            b = chess.Board(fen + " 0 1")
            mv = next(iter(b.legal_moves)).uci()
            m_txt, p_txt = soft_policy([(mv, 0.1)])
            wl, wd, ww = wdl_from_cp(25.0)
            rows["fen"].append(fen)
            rows["halfmove"].append(10)
            rows["moves"].append(m_txt)
            rows["probs"].append(p_txt)
            rows["wdl_l"].append(wl)
            rows["wdl_d"].append(wd)
            rows["wdl_w"].append(ww)
            rows["cp"].append(25)
            rows["plies_left"].append(40)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bt4.parquet"
            pq.write_table(pa.table(rows, schema=PARQUET_SCHEMA), path)
            sq, meta, mv, pr, wdl_t, pl, _ = read_bt4_dataset(path)

        mirror_sq, mirror_mv = build_mirror_tables()
        sq_m, meta_m, mv_m = apply_horizontal_mirror(sq.long(), meta, mv.long(), mirror_sq, mirror_mv)
        self.assertEqual(sq_m.shape, (len(POSITIONS), 64))
        self.assertEqual(meta_m.shape, (len(POSITIONS), 13))
        self.assertEqual(mv_m.shape, (len(POSITIONS), 4))

        torch.manual_seed(0)
        network = Bt4ChessTransformer(layers=2, dim=32, heads=4, ffn_dim=48, smol_sq=4, smol_hid=16, smol_gen=8)
        optimizer = torch.optim.AdamW(network.parameters(), lr=3e-3)
        meta_f = meta.float()
        meta_f[:, 12] *= 0.01
        pr_f = normalize_uint8_probs(pr)
        wdl_f = normalize_uint8_probs(wdl_t)
        losses = []
        for _ in range(5):
            p_log, w_log, pred_m = network(sq.long(), meta_f)
            p_loss = -(pr_f * torch.nn.functional.log_softmax(p_log, dim=1).gather(1, mv.long())).sum(dim=1).mean()
            w_loss = -(wdl_f * torch.nn.functional.log_softmax(w_log, dim=1)).sum(dim=1).mean()
            m_loss = torch.nn.functional.huber_loss(pred_m, pl.float() * 0.01, delta=0.2)
            loss = p_loss + WDL_LOSS_WEIGHT * w_loss + MLH_LOSS_WEIGHT * m_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0])


if __name__ == "__main__":
    unittest.main()
