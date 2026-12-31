"""BT4 v2 Chess Transformer evaluation (policy, WDL, HL-Gauss, MLH, uncertainty), used by Taboun1_6.

Extends 1.5's BT4 evaluation in three ways while staying 100% pure board state:

- Adds a 14th metadata flag recording whether the current position has already
  occurred in the game history (is_repeated), so the Transformer perceives
  repetition pressure directly.
- Adds a 128-bin HL-Gauss distributional value head (DeepMind "Stop Regressing")
  alongside 3-class WDL to prevent value saturation in decisive positions and
  endgames, plus a value-error uncertainty head (measured r = 0.55 correlation
  with unseen value error on RTX 3060 ablations).
- Supports dynamic-batch ONNX inference so multi-thread Batched MCTS evaluates
  multiple leaves in a single ONNX Runtime call (measured +33% throughput at
  batch=8 on 2 CPU threads).

The model is trained with PyTorch (Muon + AdamW) and exported to QInt8 ONNX by
src/training/train_1_6.py.
"""

from pathlib import Path

import chess
import numpy as np
import onnxruntime as ort

from src.evaluation.transformer_evaluation_function import (
    POLICY_SIZE,
    SQUARE_TOKENS,
    encode_move,
    read_session,
)

WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "data" / "weights" / "taboun1_6" / "taboun1_6.onnx"

META_FEATURES = 14  # 4 castling + 8 en passant file + 50-move clock + is_repeated
HL_BINS = 128
HL_BIN_CENTERS = np.linspace(-1.0 + 1.0 / HL_BINS, 1.0 - 1.0 / HL_BINS, HL_BINS, dtype=np.float64)


def encode_board_v2(board: chess.Board, is_repeated: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Encode the board from the side to move's view as (squares, meta) uint8 arrays."""
    squares = np.zeros(64, dtype=np.uint8)
    turn = board.turn
    for square, piece in board.piece_map().items():
        oriented = square if turn == chess.WHITE else chess.square_mirror(square)
        token = piece.piece_type if piece.color == turn else piece.piece_type + 6
        squares[oriented] = token

    meta = np.zeros(META_FEATURES, dtype=np.uint8)
    meta[0] = 1 if board.has_kingside_castling_rights(turn) else 0
    meta[1] = 1 if board.has_queenside_castling_rights(turn) else 0
    meta[2] = 1 if board.has_kingside_castling_rights(not turn) else 0
    meta[3] = 1 if board.has_queenside_castling_rights(not turn) else 0
    if board.ep_square is not None:
        meta[4 + chess.square_file(board.ep_square)] = 1
    meta[12] = min(board.halfmove_clock, 100)
    repeated = board.is_repetition(2) if is_repeated is None else is_repeated
    meta[13] = 1 if repeated else 0
    return squares, meta


def meta_to_float_v2(meta: np.ndarray) -> np.ndarray:
    """Convert uint8 metadata (..., 14) to float32, scaling the 50-move clock to [0, 1]."""
    values = meta.astype(np.float32)
    values[..., 12] *= 0.01
    return values


def decode_policy_priors(board: chess.Board, logits: np.ndarray) -> dict[chess.Move, float]:
    """Convert raw policy logits into a normalized probability distribution over legal moves."""
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return {}
    indices = [encode_move(move, board.turn) for move in legal_moves]
    legal_logits = logits[indices].astype(np.float64)
    shifted = legal_logits - float(np.max(legal_logits))
    weights = np.exp(shifted)
    total = float(weights.sum())
    return {move: float(weight / total) for move, weight in zip(legal_moves, weights)}


def decode_wdl(wdl_raw: np.ndarray) -> tuple[float, float, float]:
    """Convert 3-class WDL logits to (loss, draw, win) probabilities."""
    values = wdl_raw.astype(np.float64)
    exp_vals = np.exp(values - float(np.max(values)))
    probs = exp_vals / float(exp_vals.sum())
    return float(probs[0]), float(probs[1]), float(probs[2])


def decode_hl_value(hl_raw: np.ndarray) -> float:
    """Convert 128-bin HL-Gauss logits to expected value in [-1, +1]."""
    values = hl_raw.astype(np.float64)
    exp_vals = np.exp(values - float(np.max(values)))
    probs = exp_vals / float(exp_vals.sum())
    return float(np.dot(probs, HL_BIN_CENTERS))


def evaluate_batch_with_session(
    boards: list[chess.Board],
    session: ort.InferenceSession,
) -> list[tuple[dict[chess.Move, float], float, tuple[float, float, float], float, float]]:
    """Evaluate a batch of boards in one ONNX call.

    Returns (priors, blended_value, wdl, moves_left, uncertainty) for each board.
    """
    if not boards:
        return []

    batch_size = len(boards)
    squares_batch = np.empty((batch_size, 64), dtype=np.int64)
    meta_batch = np.empty((batch_size, META_FEATURES), dtype=np.uint8)
    for index, board in enumerate(boards):
        sq, mt = encode_board_v2(board)
        squares_batch[index] = sq
        meta_batch[index] = mt

    inputs = {
        "squares": squares_batch,
        "meta": meta_to_float_v2(meta_batch),
    }
    policy_logits, wdl_logits, hl_logits, moves_left_out, uncertainty_out = session.run(None, inputs)

    results = []
    for index, board in enumerate(boards):
        priors = decode_policy_priors(board, policy_logits[index])
        wdl = decode_wdl(wdl_logits[index])
        hl_q = decode_hl_value(hl_logits[index])
        wdl_q = wdl[2] - wdl[0]
        blended_value = 0.5 * wdl_q + 0.5 * hl_q
        moves_left = max(0.0, float(moves_left_out[index]) * 100.0)
        uncertainty = max(0.0, float(uncertainty_out[index]))
        results.append((priors, blended_value, wdl, moves_left, uncertainty))
    return results


def evaluate_with_session(
    board: chess.Board,
    session: ort.InferenceSession,
) -> tuple[dict[chess.Move, float], float, tuple[float, float, float], float, float]:
    """Return (priors, value, wdl, moves_left, uncertainty) for a single board."""
    return evaluate_batch_with_session([board], session)[0]


def evaluate_bt4_v2(
    board: chess.Board,
    threads: int = 1,
) -> tuple[dict[chess.Move, float], float, tuple[float, float, float], float, float]:
    """Evaluate one board with the trained Taboun1_6 ONNX Transformer."""
    return evaluate_with_session(board, read_session(WEIGHTS_PATH, threads))


def evaluate_bt4_v2_batch(
    boards: list[chess.Board],
    threads: int = 1,
) -> list[tuple[dict[chess.Move, float], float, tuple[float, float, float], float, float]]:
    """Evaluate a batch of boards with the trained Taboun1_6 ONNX Transformer."""
    return evaluate_batch_with_session(boards, read_session(WEIGHTS_PATH, threads))
