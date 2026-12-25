"""King-bucketed incremental NNUE evaluation, used by Taboun1_3.

Extends 1.2's two-perspective NNUE with three ideas from modern engines:

1. Horizontal mirroring on the king: when a side's king stands on files e..h,
   that side's perspective is flipped left to right so the king always sits on
   files a..d.
2. Eight king buckets per perspective: each piece input is indexed by both the
   piece and the zone of that side's king (6144 inputs = 8 zones x 768).
3. Lazy incremental accumulator: during search, each push records only the
   pieces that moved or were captured instead of scanning the board. The first
   layer is updated only when a leaf is actually evaluated, measured 2.18 times
   faster than recomputing from scratch (52k vs 24k eval/s).

The network is trained with PyTorch by src/training/train_1_3.py, which merges
its shared factorizer table into w1 before writing
data/weights/taboun1_3/taboun1_3.npz. Playing only needs NumPy.
"""

from pathlib import Path

import chess
import numpy as np

from src.evaluation.neural_evaluation_function import INPUTS, SCALE, read_weights
from src.evaluation.nnue_evaluation_function import phase_bucket, screlu

WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "data" / "weights" / "taboun1_3" / "taboun1_3.npz"

KING_BUCKETS = 8
TOTAL_INPUTS = KING_BUCKETS * INPUTS  # 6144 rows in w1
RANK_BAND = (0, 1, 2, 2, 3, 3, 3, 3)  # rank 1, rank 2, ranks 3..4, ranks 5..8


def build_king_info(side: chess.Color) -> tuple[tuple[int, int], ...]:
    """Precompute (bucket_offset, square_xor) for all 64 king squares of one side.

    Measured with the incremental accumulator at 2.18x faster than recomputing
    from scratch. XOR with 7 mirrors files a..h; XOR with 56 mirrors ranks 1..8.
    """
    table = []
    for square in range(64):
        own_square = square if side == chess.WHITE else chess.square_mirror(square)
        file = chess.square_file(own_square)
        rank = chess.square_rank(own_square)
        flip_files = 7 if file >= 4 else 0
        mirrored_file = 7 - file if flip_files else file
        bucket = RANK_BAND[rank] * 2 + (0 if mirrored_file < 2 else 1)
        square_xor = flip_files if side == chess.WHITE else flip_files ^ 56
        table.append((bucket * INPUTS, square_xor))
    return tuple(table)


WHITE_KING_INFO = build_king_info(chess.WHITE)
BLACK_KING_INFO = build_king_info(chess.BLACK)


def king_info(side: chess.Color, king_square: int) -> tuple[int, int]:
    """Return (bucket_offset, square_xor) for a side's king square."""
    if side == chess.WHITE:
        return WHITE_KING_INFO[king_square]
    return BLACK_KING_INFO[king_square]


def piece_index(
    side: chess.Color,
    king_square: int,
    piece_type: int,
    color: chess.Color,
    square: int,
) -> int:
    """Feature index in 0..6143 for one piece seen from the given side."""
    offset, square_xor = king_info(side, king_square)
    plane = piece_type - 1
    if color != side:
        plane += 6
    return offset + plane * 64 + (square ^ square_xor)


def perspective_indices(board: chess.Board, side: chess.Color) -> list[int]:
    """All active piece indices (0..6143) seen from the given side."""
    king_square = board.king(side)
    offset, square_xor = king_info(side, king_square)
    indices = []
    for piece_type in chess.PIECE_TYPES:  # pawn, knight, bishop, rook, queen, king
        for color in (side, not side):
            plane = piece_type - 1
            if color != side:
                plane += 6
            base = offset + plane * 64
            for square in chess.scan_forward(board.pieces_mask(piece_type, color)):
                indices.append(base + (square ^ square_xor))
    return indices


def refresh_side(board: chess.Board, side: chess.Color, weights: dict) -> np.ndarray:
    """Compute one side's first-layer sum from scratch."""
    return weights["w1"][perspective_indices(board, side)].sum(axis=0) + weights["b1"]


def score_accumulators(
    board: chess.Board,
    white_acc: np.ndarray,
    black_acc: np.ndarray,
    weights: dict,
) -> int:
    """Turn White and Black first-layer vectors into a centipawn score for White."""
    if board.turn == chess.WHITE:
        hidden1 = np.concatenate((screlu(white_acc), screlu(black_acc)))
    else:
        hidden1 = np.concatenate((screlu(black_acc), screlu(white_acc)))

    hidden2 = screlu(hidden1 @ weights["w2"] + weights["b2"])
    bucket = phase_bucket(board)
    output = float(hidden2 @ weights["w3"][bucket] + weights["b3"][bucket])

    score = round(output * SCALE)  # centipawns for the side to move
    return score if board.turn == chess.WHITE else -score


def evaluate_with_weights(board: chess.Board, weights: dict) -> int:
    """Score from scratch in centipawns, positive when White is better."""
    white_acc = refresh_side(board, chess.WHITE, weights)
    black_acc = refresh_side(board, chess.BLACK, weights)
    return score_accumulators(board, white_acc, black_acc, weights)


def evaluate_king_nnue(board: chess.Board) -> int:
    """Score with the trained weights, in centipawns, positive when White is better."""
    return evaluate_with_weights(board, read_weights(WEIGHTS_PATH))


def move_deltas(board: chess.Board, move: chess.Move) -> tuple[list, list]:
    """Pieces removed and added by a legal move, read before board.push(move).

    Each item is (piece_type, color, square).
    """
    from_sq = move.from_square
    to_sq = move.to_square
    color = board.turn
    piece_type = board.piece_type_at(from_sq)
    added_type = move.promotion if move.promotion else piece_type

    removed = [(piece_type, color, from_sq)]
    added = [(added_type, color, to_sq)]

    if board.is_en_passant(move):
        captured_sq = chess.square(chess.square_file(to_sq), chess.square_rank(from_sq))
        removed.append((chess.PAWN, not color, captured_sq))
    else:
        captured_type = board.piece_type_at(to_sq)
        if captured_type is not None:
            removed.append((captured_type, not color, to_sq))

    if board.is_castling(move):
        rank = chess.square_rank(from_sq)
        if chess.square_file(to_sq) > chess.square_file(from_sq):  # kingside
            rook_from = chess.square(7, rank)
            rook_to = chess.square(5, rank)
        else:  # queenside
            rook_from = chess.square(0, rank)
            rook_to = chess.square(3, rank)
        removed.append((chess.ROOK, color, rook_from))
        added.append((chess.ROOK, color, rook_to))

    return removed, added


def apply_deltas(
    base_acc: np.ndarray,
    side: chess.Color,
    king_square: int,
    removed: list,
    added: list,
    w1: np.ndarray,
) -> np.ndarray:
    """Update one perspective vector by subtracting removed pieces and adding new ones."""
    updated = base_acc.copy()
    for piece_type, color, square in removed:
        updated -= w1[piece_index(side, king_square, piece_type, color, square)]
    for piece_type, color, square in added:
        updated += w1[piece_index(side, king_square, piece_type, color, square)]
    return updated


class NnueAccumulator:
    """Lazy stack of White and Black first-layer vectors kept in sync with search.

    push(board, move) only records which pieces moved or were captured, with no
    NumPy work. evaluate(board) updates only the plies needed to reach the leaf
    and caches each intermediate ply for sibling moves.
    """

    def __init__(self, board: chess.Board, weights: dict) -> None:
        self.weights = weights
        self.w1 = weights["w1"]
        white_king = board.king(chess.WHITE)
        black_king = board.king(chess.BLACK)
        root_entry = {
            "white_acc": refresh_side(board, chess.WHITE, weights),
            "black_acc": refresh_side(board, chess.BLACK, weights),
            "white_king": white_king,
            "black_king": black_king,
            "white_refresh": False,
            "black_refresh": False,
            "removed": [],
            "added": [],
        }
        self.stack = [root_entry]

    def push(self, board: chess.Board, move: chess.Move) -> None:
        """Record a move before board.push(move) is called."""
        parent = self.stack[-1]
        white_king = parent["white_king"]
        black_king = parent["black_king"]
        white_refresh = False
        black_refresh = False

        removed, added = move_deltas(board, move)
        piece_type = removed[0][0]
        if piece_type == chess.KING:
            if board.turn == chess.WHITE:
                white_king = move.to_square
                white_refresh = WHITE_KING_INFO[white_king] != WHITE_KING_INFO[parent["white_king"]]
            else:
                black_king = move.to_square
                black_refresh = BLACK_KING_INFO[black_king] != BLACK_KING_INFO[parent["black_king"]]

        self.stack.append(
            {
                "white_acc": None,
                "black_acc": None,
                "white_king": white_king,
                "black_king": black_king,
                "white_refresh": white_refresh,
                "black_refresh": black_refresh,
                "removed": removed,
                "added": added,
            }
        )

    def pop(self) -> None:
        """Undo the last push, matching board.pop()."""
        self.stack.pop()

    def side_vector(self, board: chess.Board, side: chess.Color) -> np.ndarray:
        """Return the materialized accumulator of one side at the current ply."""
        acc_key = "white_acc" if side == chess.WHITE else "black_acc"
        king_key = "white_king" if side == chess.WHITE else "black_king"
        refresh_key = "white_refresh" if side == chess.WHITE else "black_refresh"

        top = len(self.stack) - 1
        if self.stack[top][acc_key] is not None:
            return self.stack[top][acc_key]

        # Walk back to the nearest materialized ply, or a ply that needed a full refresh.
        ply = top
        while ply > 0 and self.stack[ply][acc_key] is None and not self.stack[ply][refresh_key]:
            ply -= 1

        if self.stack[ply][acc_key] is None:
            # A king bucket or horizontal flip happened along this branch: refresh the current board.
            refreshed = refresh_side(board, side, self.weights)
            self.stack[top][acc_key] = refreshed
            return refreshed

        acc = self.stack[ply][acc_key]
        for step in range(ply + 1, top + 1):
            entry = self.stack[step]
            acc = apply_deltas(acc, side, entry[king_key], entry["removed"], entry["added"], self.w1)
            entry[acc_key] = acc
        return acc

    def evaluate(self, board: chess.Board) -> int:
        """Score the current board in centipawns, positive when White is better."""
        white_acc = self.side_vector(board, chess.WHITE)
        black_acc = self.side_vector(board, chess.BLACK)
        return score_accumulators(board, white_acc, black_acc, self.weights)
