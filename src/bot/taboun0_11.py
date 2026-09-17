from threading import Event

import chess

from src.bot.taboun0_10 import Taboun0_10
from src.opening.book import choose_book_move


class Taboun0_11(Taboun0_10):
    """0.10 with a Komodo Polyglot opening book."""

    lineage = "classical"

    def __init__(
        self,
        depth: int = 4,
        time_limit: float = 1.0,
        quiescence_depth: int = 4,
        use_book: bool = True,
        stop_event: Event | None = None,
    ) -> None:
        super().__init__(
            depth=depth,
            time_limit=time_limit,
            quiescence_depth=quiescence_depth,
            stop_event=stop_event,
        )
        self.use_book = use_book

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self.use_book:
            book_move = choose_book_move(board)
            if book_move is not None:
                return book_move

        return super().choose_move(board)
