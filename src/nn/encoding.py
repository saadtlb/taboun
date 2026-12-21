"""Shared board encoding and score conversions for neural models.

A position is encoded as a sparse set of active binary features in ``[0, 767]``
from the **side to move**'s perspective:

- planes ``0..5``: own ``PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING``,
- planes ``6..11``: opponent ``PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING``,
- squares ``0..63``: standard ``python-chess`` square index when White is to
  move, or vertically mirrored (``square ^ 56``) when Black is to move.

Because the encoding is strictly side-to-move normalized, mirroring a board
(swapping colors, ranks and turn) produces the exact same feature set.
"""

from __future__ import annotations

import math

import chess

NUM_FEATURES = 12 * 64  # 768
MAX_ACTIVE_FEATURES = 32
DEFAULT_WDL_SCALE = 400.0
MAX_EVAL_CP = 10_000

_PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)

# Maps FEN piece letter to (is_white, piece_type_index 0..5).
_FEN_PIECES: dict[str, tuple[bool, int]] = {
    "P": (True, 0),
    "N": (True, 1),
    "B": (True, 2),
    "R": (True, 3),
    "Q": (True, 4),
    "K": (True, 5),
    "p": (False, 0),
    "n": (False, 1),
    "b": (False, 2),
    "r": (False, 3),
    "q": (False, 4),
    "k": (False, 5),
}


def active_features(board: chess.Board) -> list[int]:
    """Return the active feature indices in ``[0, 767]`` for ``board``."""
    us = board.turn
    flip = 0 if us == chess.WHITE else 56
    occupied_us = board.occupied_co[us]
    occupied_them = board.occupied_co[not us]

    piece_bitboards = (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
    )
    features: list[int] = []
    append = features.append
    for plane, piece_bb in enumerate(piece_bitboards):
        bb = piece_bb & occupied_us
        base_us = plane * 64
        while bb:
            lsb = bb & -bb
            append(base_us + ((lsb.bit_length() - 1) ^ flip))
            bb ^= lsb

        bb = piece_bb & occupied_them
        base_them = (plane + 6) * 64
        while bb:
            lsb = bb & -bb
            append(base_them + ((lsb.bit_length() - 1) ^ flip))
            bb ^= lsb

    return features


def encode_fen(fen: str) -> list[int]:
    """Fast pure-Python FEN encoder matching :func:`active_features` (sorted).

    Avoids constructing a ``chess.Board`` during large dataset loading.
    """
    parts = fen.split()
    placement = parts[0]
    white_to_move = parts[1] == "w"
    flip = 0 if white_to_move else 56

    features: list[int] = []
    append = features.append
    rank = 7
    file_idx = 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file_idx = 0
        elif "1" <= ch <= "8":
            file_idx += ord(ch) - ord("0")
        else:
            is_white, piece_idx = _FEN_PIECES[ch]
            plane = piece_idx if is_white == white_to_move else piece_idx + 6
            square = (rank * 8 + file_idx) ^ flip
            append(plane * 64 + square)
            file_idx += 1

    features.sort()
    return features


def cp_to_wdl(cp: int | float, scale: float = DEFAULT_WDL_SCALE) -> float:
    """Map centipawns (side-to-move) to an expected win probability in (0, 1)."""
    x = max(-40.0, min(40.0, float(cp) / scale))
    return 1.0 / (1.0 + math.exp(-x))


def wdl_to_cp(
    wdl: float,
    scale: float = DEFAULT_WDL_SCALE,
    max_cp: int = MAX_EVAL_CP,
) -> int:
    """Inverse of :func:`cp_to_wdl`, clamped safely to ``[-max_cp, max_cp]``."""
    eps = 1e-6
    p = max(eps, min(1.0 - eps, float(wdl)))
    cp = scale * math.log(p / (1.0 - p))
    return int(round(max(-max_cp, min(max_cp, cp))))
