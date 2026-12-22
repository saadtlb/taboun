"""NNUE evaluation with phase buckets, used by Taboun1_2.

Replaces 1.1's single-perspective MLP with a two-perspective NNUE:

    Side to move (768) --\\
                          +-> shared layer (768 -> 128) -> SCReLU -> concat (256)
    Opponent     (768) --/                                        |
                                                                  v
                                           32 (SCReLU) -> 8 phase buckets -> 1 output

Each side has its own 768 inputs, seen from that side, summed through the same
first weight matrix in one pass over the board. The side to move goes first in
the concatenation and the opponent second, so a position and its mirror image
with the colours swapped read the same.

The activation is SCReLU, clip(x, 0, 1)^2. The final layer has 8 separate
weight vectors, one per game phase based on how many pieces remain on the board
(2-5 pieces in bucket 0 up to 30-32 in bucket 7).

The network is trained with PyTorch by src/training/train_1_2.py, which writes
the weights to data/weights/taboun1_2/taboun1_2.npz. Playing only needs NumPy.
"""

from pathlib import Path

import chess
import numpy as np

from src.evaluation.neural_evaluation_function import SCALE, read_weights

WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "data" / "weights" / "taboun1_2" / "taboun1_2.npz"

BUCKETS = 8


def both_perspectives(board: chess.Board) -> tuple[list[int], list[int]]:
    """Active inputs for the side to move and for the opponent, in one pass."""
    own = []
    opponent = []
    white_to_move = board.turn == chess.WHITE
    for piece_type in chess.PIECE_TYPES:  # pawn, knight, bishop, rook, queen, king
        for color in (board.turn, not board.turn):
            own_plane = piece_type - 1
            opponent_plane = piece_type - 1
            if color != board.turn:
                own_plane += 6  # opponent pieces are in planes 6..11 for us
            else:
                opponent_plane += 6  # our pieces are in planes 6..11 for the opponent
            for square in chess.scan_forward(board.pieces_mask(piece_type, color)):
                mirrored = chess.square_mirror(square)  # Black sees the board flipped vertically
                if white_to_move:
                    own.append(own_plane * 64 + square)
                    opponent.append(opponent_plane * 64 + mirrored)
                else:
                    own.append(own_plane * 64 + mirrored)
                    opponent.append(opponent_plane * 64 + square)
    return own, opponent


def phase_bucket(board: chess.Board) -> int:
    """Game phase bucket from 0 (endgame, 2-5 pieces) to 7 (opening, 30-32 pieces)."""
    return (chess.popcount(board.occupied) - 2) // 4


def screlu(values: np.ndarray) -> np.ndarray:
    """Clip to [0, 1] and square."""
    clipped = np.clip(values, 0.0, 1.0)
    return clipped * clipped


def evaluate_with_weights(board: chess.Board, weights: dict) -> int:
    """Score in centipawns, positive when White is better."""
    own_indices, opponent_indices = both_perspectives(board)
    own = screlu(weights["w1"][own_indices].sum(axis=0) + weights["b1"])
    opponent = screlu(weights["w1"][opponent_indices].sum(axis=0) + weights["b1"])

    hidden1 = np.concatenate((own, opponent))
    hidden2 = screlu(hidden1 @ weights["w2"] + weights["b2"])

    bucket = phase_bucket(board)
    output = float(hidden2 @ weights["w3"][bucket] + weights["b3"][bucket])

    score = round(output * SCALE)  # centipawns for the side to move
    return score if board.turn == chess.WHITE else -score


def evaluate_nnue(board: chess.Board) -> int:
    """Score with the trained weights, in centipawns, positive when White is better."""
    return evaluate_with_weights(board, read_weights(WEIGHTS_PATH))
