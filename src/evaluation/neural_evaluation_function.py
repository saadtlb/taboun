"""Neural evaluation, used by Taboun1_1.

A small network learned from Stockfish scores replaces PeSTO's tables. It reads
the board as 768 inputs, one per piece type, side and square, and has two
hidden layers:

    768 inputs -> 128 -> 32 -> 1 output

The inputs are seen from the side to move: its own pieces come first, the
opponent's after, and when Black is to move the board is flipped vertically.
A position and its mirror image with the colours swapped read the same.

At most 32 inputs are on, one per piece, so the first layer adds up the rows of
the first weight matrix that belong to the pieces on the board instead of
multiplying a whole matrix. The output times SCALE is a score in centipawns.

The network is trained with PyTorch by src/training/train_1_1.py, which writes
the weights to data/weights/taboun1_1/taboun1_1.npz. Playing only needs NumPy.
"""

import functools
from pathlib import Path

import chess
import numpy as np

WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "data" / "weights" / "taboun1_1" / "taboun1_1.npz"

INPUTS = 12 * 64  # 6 piece types, 2 sides, 64 squares

# The network learns a win probability, sigmoid(centipawns / SCALE), so its
# raw output times SCALE is back in centipawns.
SCALE = 400


def input_indices(board: chess.Board) -> list[int]:
    """The inputs that are on, one per piece, seen from the side to move."""
    indices = []
    for piece_type in chess.PIECE_TYPES:  # pawn, knight, bishop, rook, queen, king
        for color in (board.turn, not board.turn):  # our pieces, then the opponent's
            plane = piece_type - 1  # pawn 0 ... king 5
            if color != board.turn:
                plane += 6  # opponent pawn 6 ... opponent king 11
            for square in chess.scan_forward(board.pieces_mask(piece_type, color)):  # the squares of these pieces
                if board.turn == chess.BLACK:
                    square = chess.square_mirror(square)  # Black sees the board from its own side
                indices.append(plane * 64 + square)
    return indices


@functools.cache
def read_weights(path: Path) -> dict:
    """Read a weights file. The result is kept, so each file is read only once."""
    if not path.is_file():
        bot = path.stem
        version = bot.removeprefix("taboun")
        raise FileNotFoundError(
            f"No weights at {path}. Download them with "
            f'`hf download saadtaleb/taboun --include "{bot}/*" --local-dir data/weights`, '
            f"or build them with `python -m src.training.prepare_data` then `python -m src.training.train_{version}`."
        )
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def evaluate_with_weights(board: chess.Board, weights: dict) -> int:
    """Score in centipawns, positive when White is better."""
    # First layer: add up the rows of the pieces on the board, then ReLU.
    hidden1 = weights["w1"][input_indices(board)].sum(axis=0) + weights["b1"]
    hidden1 = np.maximum(hidden1, 0)
    # Second layer and output.
    hidden2 = np.maximum(hidden1 @ weights["w2"] + weights["b2"], 0)
    output = float(hidden2 @ weights["w3"] + weights["b3"])

    score = round(output * SCALE)  # centipawns for the side to move
    return score if board.turn == chess.WHITE else -score


def evaluate_neural(board: chess.Board) -> int:
    """Score with the trained weights, in centipawns, positive when White is better."""
    return evaluate_with_weights(board, read_weights(WEIGHTS_PATH))
