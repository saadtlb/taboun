import random

import chess


class Taboun0_1:
    """Bot that selects a random legal move on the given board."""

    lineage = "classical"

    def __init__(self, time_limit: float | None = None) -> None:
        # The random bot answers at once. It accepts the time limit every other
        # bot takes so that a caller can build any bot the same way.
        self.time_limit = time_limit

    def choose_move(self, board: chess.Board) -> chess.Move:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available.")
        return random.choice(legal_moves)
