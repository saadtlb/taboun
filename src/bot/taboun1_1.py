"""Taboun1_1: the 0.14 search on a learned sparse-input MLP evaluation.

First bot of the 1.x neural lineage. It keeps the exact search of Taboun0_14
(negamax, transposition table, quiescence, killers, history, null move,
aspiration windows, LMR, futility pruning and optional Syzygy tablebases) and
replaces the hand-tuned PeSTO tables with a small neural network
(``768 -> 128 -> 32 -> 1``) evaluated in pure NumPy.

Weights are loaded lazily from ``data/weights/taboun1_1.npz`` by default, or
from the path configured via the ``WeightsPath`` UCI option so two checkpoints
can be compared directly with SPRT.
"""

from __future__ import annotations

from threading import Event

import chess

from src.bot.taboun0_14 import Taboun0_14
from src.nn.mlp import SparseMLP
from src.nn.weights import resolve_weights_path


class Taboun1_1(Taboun0_14):
    """0.14's search guided by a sparse 768-input neural evaluation."""

    lineage = "neural"

    uci_options = {
        **Taboun0_14.uci_options,
        "WeightsPath": "weights_path",
    }

    def __init__(
        self,
        depth: int = 64,
        time_limit: float = 1.0,
        quiescence_depth: int = 6,
        max_table_entries: int = 1 << 20,
        use_book: bool = True,
        stop_event: Event | None = None,
        killer_moves: bool = True,
        history_heuristic: bool = True,
        null_move: bool = True,
        pvs: bool = False,
        aspiration_windows: bool = True,
        late_move_reductions: bool = True,
        futility_pruning: bool = True,
        syzygy_path: str = "",
        syzygy_pieces: int = 5,
        weights_path: str = "",
        model: SparseMLP | None = None,
    ) -> None:
        super().__init__(
            depth=depth,
            time_limit=time_limit,
            quiescence_depth=quiescence_depth,
            max_table_entries=max_table_entries,
            use_book=use_book,
            stop_event=stop_event,
            killer_moves=killer_moves,
            history_heuristic=history_heuristic,
            null_move=null_move,
            pvs=pvs,
            aspiration_windows=aspiration_windows,
            late_move_reductions=late_move_reductions,
            futility_pruning=futility_pruning,
            syzygy_path=syzygy_path,
            syzygy_pieces=syzygy_pieces,
        )
        self.weights_path = weights_path
        self._model: SparseMLP | None = model
        self._loaded_weights_path: str | None = "" if model is not None else None

    def model(self) -> SparseMLP:
        """Load the neural network lazily, reloading if ``weights_path`` changed."""
        if self._model is not None and self._loaded_weights_path == self.weights_path:
            return self._model

        target = resolve_weights_path("taboun1_1", self.weights_path)
        if not target.is_file():
            raise FileNotFoundError(
                f"Missing weights for taboun1_1 at {target}. "
                "Train and export them with `python -m src.training.export`, "
                "or fetch published weights with `python -m src.nn.weights taboun1_1`."
            )
        self._model = SparseMLP.load_npz(target)
        self._loaded_weights_path = self.weights_path
        return self._model

    def evaluate(self, board: chess.Board) -> int:
        """Learned static evaluation in centipawns, positive when White is better."""
        return self.model().evaluate_white(board)
