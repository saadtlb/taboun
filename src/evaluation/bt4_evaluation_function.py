"""BT4-lite Chess Transformer evaluation (policy, WDL, moves left), used by Taboun1_5.

Extends 1.4's Transformer evaluation with a 13th global metadata feature (the
50-move halfmove clock) and two richer value heads inspired by Leela Chess Zero:

- policy: probability distribution over all legal moves (4,168 slots),
- wdl: (loss, draw, win) probabilities summing to 1 for the side to move,
- moves_left: expected remaining plies until the end of the game.

When Black is to move, squares are mirrored vertically and piece colours are
swapped, so a position and its colour-mirrored image produce identical inputs,
identical WDL and moves-left predictions, and vertically mirrored move priors.

The model is trained with PyTorch and exported to ONNX (with optional QInt8
per-channel quantization, measured 1.87x faster and 3x smaller on one CPU
thread) by src/training/train_1_5.py.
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

WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "data" / "weights" / "taboun1_5" / "taboun1_5.onnx"

META_FEATURES = 13  # 4 castling flags + 8 en passant file flags + halfmove clock


def encode_board(board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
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

    return squares, meta


def meta_to_float(meta: np.ndarray) -> np.ndarray:
    """Convert uint8 metadata (..., 13) to float32, scaling the 50-move clock to [0, 1]."""
    values = meta.astype(np.float32)
    values[..., 12] *= 0.01
    return values


def evaluate_with_session(
    board: chess.Board,
    session: ort.InferenceSession,
) -> tuple[dict[chess.Move, float], tuple[float, float, float], float]:
    """Return (legal move priors, (loss, draw, win), remaining plies) for the side to move."""
    legal_moves = list(board.legal_moves)
    squares, meta = encode_board(board)
    inputs = {
        "squares": squares.astype(np.int64)[None, :],
        "meta": meta_to_float(meta)[None, :],
    }
    policy_logits, wdl_logits, moves_left_out = session.run(None, inputs)

    wdl_raw = wdl_logits[0].astype(np.float64)
    wdl_exp = np.exp(wdl_raw - float(np.max(wdl_raw)))
    wdl_probs = wdl_exp / float(wdl_exp.sum())
    wdl = (float(wdl_probs[0]), float(wdl_probs[1]), float(wdl_probs[2]))
    moves_left = max(0.0, float(moves_left_out[0]) * 100.0)

    if not legal_moves:
        return {}, wdl, moves_left

    logits = policy_logits[0]
    indices = [encode_move(move, board.turn) for move in legal_moves]
    legal_logits = logits[indices].astype(np.float64)
    shifted = legal_logits - float(np.max(legal_logits))
    weights = np.exp(shifted)
    total = float(weights.sum())
    priors = {move: float(weight / total) for move, weight in zip(legal_moves, weights)}
    return priors, wdl, moves_left


def evaluate_bt4(
    board: chess.Board,
    threads: int = 1,
) -> tuple[dict[chess.Move, float], tuple[float, float, float], float]:
    """Evaluate the board with the trained Taboun1_5 ONNX BT4-lite Transformer."""
    return evaluate_with_session(board, read_session(WEIGHTS_PATH, threads))
