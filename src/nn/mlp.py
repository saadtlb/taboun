"""Pure-NumPy inference for a sparse-input MLP chess evaluation network.

Architecture: ``768 -> H1 (ReLU) -> H2 (ReLU) -> 1 (logit)``.

Because at most 32 of the 768 inputs are active on any legal chess board, the
first layer is simply the sum of the active rows of ``w1`` plus ``b1`` rather
than a dense matrix multiply. When trained with ``BCEWithLogitsLoss`` against
``sigmoid(cp_stm / scale)``, the raw output logit equals ``cp_stm / scale``
directly, so inference needs no ``exp`` or ``log``.
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

from src.nn.encoding import DEFAULT_WDL_SCALE, MAX_EVAL_CP, NUM_FEATURES, active_features


class SparseMLP:
    """Lightweight CPU inference model loaded from a ``.npz`` archive."""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: float,
        scale: float = DEFAULT_WDL_SCALE,
    ) -> None:
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w2 = np.ascontiguousarray(w2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        self.w3 = np.ascontiguousarray(w3, dtype=np.float32).reshape(-1)
        self.b3 = float(b3)
        self.scale = float(scale)

        if self.w1.ndim != 2 or self.w1.shape[0] != NUM_FEATURES:
            raise ValueError(f"Expected w1 shape ({NUM_FEATURES}, H1), got {self.w1.shape}")
        h1 = self.w1.shape[1]
        if self.b1.shape != (h1,):
            raise ValueError(f"Expected b1 shape ({h1},), got {self.b1.shape}")
        if self.w2.ndim != 2 or self.w2.shape[0] != h1:
            raise ValueError(f"Expected w2 shape ({h1}, H2), got {self.w2.shape}")
        h2 = self.w2.shape[1]
        if self.b2.shape != (h2,):
            raise ValueError(f"Expected b2 shape ({h2},), got {self.b2.shape}")
        if self.w3.shape != (h2,):
            raise ValueError(f"Expected w3 shape ({h2},), got {self.w3.shape}")

    @property
    def hidden_sizes(self) -> tuple[int, int]:
        return int(self.w1.shape[1]), int(self.w2.shape[1])

    def forward_logit(self, features: list[int] | np.ndarray) -> float:
        """Compute the raw side-to-move logit for a list of active feature indices."""
        if len(features) == 0:
            h1 = self.b1.copy()
        else:
            h1 = self.w1[features].sum(axis=0)
            h1 += self.b1
        np.maximum(h1, 0.0, out=h1)
        h2 = h1 @ self.w2
        h2 += self.b2
        np.maximum(h2, 0.0, out=h2)
        return float(h2 @ self.w3 + self.b3)

    def evaluate_stm(self, board: chess.Board) -> int:
        """Evaluate ``board`` in centipawns from the side to move's perspective."""
        logit = self.forward_logit(active_features(board))
        cp = logit * self.scale
        if cp > MAX_EVAL_CP:
            return MAX_EVAL_CP
        if cp < -MAX_EVAL_CP:
            return -MAX_EVAL_CP
        return int(round(cp))

    def evaluate_white(self, board: chess.Board) -> int:
        """Evaluate ``board`` in centipawns from White's perspective."""
        score = self.evaluate_stm(board)
        return score if board.turn == chess.WHITE else -score

    def save_npz(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w3=self.w3,
            b3=np.asarray(self.b3, dtype=np.float32),
            scale=np.asarray(self.scale, dtype=np.float32),
        )
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> SparseMLP:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Weights file not found: {target}")
        with np.load(target) as data:
            return cls(
                w1=data["w1"],
                b1=data["b1"],
                w2=data["w2"],
                b2=data["b2"],
                w3=data["w3"],
                b3=float(data["b3"]),
                scale=float(data["scale"]) if "scale" in data else DEFAULT_WDL_SCALE,
            )

    @classmethod
    def zero(
        cls,
        hidden1: int = 128,
        hidden2: int = 32,
        scale: float = DEFAULT_WDL_SCALE,
    ) -> SparseMLP:
        """Return an all-zero network (useful for tests and smoke benchmarks)."""
        return cls(
            w1=np.zeros((NUM_FEATURES, hidden1), dtype=np.float32),
            b1=np.zeros((hidden1,), dtype=np.float32),
            w2=np.zeros((hidden1, hidden2), dtype=np.float32),
            b2=np.zeros((hidden2,), dtype=np.float32),
            w3=np.zeros((hidden2,), dtype=np.float32),
            b3=0.0,
            scale=scale,
        )
