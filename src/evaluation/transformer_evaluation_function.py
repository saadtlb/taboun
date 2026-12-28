"""Chess Transformer policy and value evaluation, used by Taboun1_4.

Reads a board from the side to move's perspective as 64 square tokens plus 12
global flags (castling rights and en passant file) and runs an exported ONNX
Transformer with onnxruntime on a single CPU thread.

The network outputs two heads in one pass:

- policy: a probability distribution over all legal moves in the position,
  covering every normal move, queen promotion, and underpromotion (4,168 slots),
- value: expected game outcome in [-1, +1] for the side to move, derived from
  the network's win-probability logit via tanh(logit / 2).

When Black is to move, squares are mirrored vertically and piece colours are
swapped, so a position and its colour-mirrored image produce identical inputs,
identical values, and vertically mirrored move probabilities.

The model is trained with PyTorch and exported to ONNX by
src/training/train_1_4.py, which writes data/weights/taboun1_4/taboun1_4.onnx.
"""

import functools
import math
from pathlib import Path

import chess
import numpy as np
import onnxruntime as ort

WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "data" / "weights" / "taboun1_4" / "taboun1_4.onnx"

SQUARE_TOKENS = 13  # 0 empty, 1..6 own P/N/B/R/Q/K, 7..12 opponent P/N/B/R/Q/K
META_FEATURES = 12  # 4 castling flags + 8 en passant file flags
POLICY_SIZE = 4096 + 72  # 64 x 64 from/to moves + 8 files x 3 directions x 3 underpromotions

UNDERPROMO_OFFSET = {
    chess.KNIGHT: 0,
    chess.BISHOP: 1,
    chess.ROOK: 2,
}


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

    return squares, meta


def encode_move(move: chess.Move, turn: chess.Color) -> int:
    """Map a legal move to a policy index in 0..4167 from the side to move's view."""
    from_sq = move.from_square if turn == chess.WHITE else chess.square_mirror(move.from_square)
    to_sq = move.to_square if turn == chess.WHITE else chess.square_mirror(move.to_square)
    if move.promotion is None or move.promotion == chess.QUEEN:
        return from_sq * 64 + to_sq
    from_file = chess.square_file(from_sq)
    to_file = chess.square_file(to_sq)
    direction = to_file - from_file + 1  # 0 capture-left, 1 push, 2 capture-right
    kind = UNDERPROMO_OFFSET[move.promotion]
    return 4096 + (from_file * 3 + direction) * 3 + kind


@functools.cache
def read_session(path: Path, threads: int = 1) -> ort.InferenceSession:
    """Load an ONNX model once with the requested CPU thread count."""
    if not path.is_file():
        bot = path.stem
        version = bot.removeprefix("taboun")
        raise FileNotFoundError(
            f"No weights at {path}. Download them with "
            f'`hf download saadtaleb/taboun --include "{bot}/*" --local-dir data/weights`, '
            f"or build them with `python -m src.training.prepare_policy_data` "
            f"then `python -m src.training.train_{version}`."
        )
    options = ort.SessionOptions()
    # Default 1 thread for arena fairness; measured +28% at 2 threads, +45% at 4 threads on Taboun1_5.
    options.intra_op_num_threads = max(1, threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def evaluate_with_session(
    board: chess.Board,
    session: ort.InferenceSession,
) -> tuple[dict[chess.Move, float], float]:
    """Return (legal move probabilities, value in [-1, +1]) for the side to move."""
    legal_moves = list(board.legal_moves)
    squares, meta = encode_board(board)
    inputs = {
        "squares": squares.astype(np.int64)[None, :],
        "meta": meta.astype(np.float32)[None, :],
    }
    policy_logits, value_logit = session.run(None, inputs)
    logits = policy_logits[0]
    value = math.tanh(float(value_logit[0]) * 0.5)

    if not legal_moves:
        return {}, value

    indices = [encode_move(move, board.turn) for move in legal_moves]
    legal_logits = logits[indices].astype(np.float64)
    shifted = legal_logits - float(np.max(legal_logits))
    weights = np.exp(shifted)
    total = float(weights.sum())
    priors = {move: float(weight / total) for move, weight in zip(legal_moves, weights)}
    return priors, value


def evaluate_transformer(board: chess.Board) -> tuple[dict[chess.Move, float], float]:
    """Evaluate the board with the trained Taboun1_4 ONNX Transformer."""
    return evaluate_with_session(board, read_session(WEIGHTS_PATH))
