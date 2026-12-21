"""Fast in-memory PyTorch dataset for sparse 768-feature chess evaluations.

Each position has at most 32 active features in ``[0, 767]``. Storing the
encoded dataset as a compact ``(N, 32)`` ``int16`` matrix padded with
``PAD_INDEX = 768`` uses ~64 bytes per position (~128 MB for 2M positions) and
feeds ``torch.nn.EmbeddingBag(..., mode="sum", padding_idx=768)`` directly at
full GPU throughput.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.nn.encoding import MAX_ACTIVE_FEATURES, NUM_FEATURES, encode_fen

PAD_INDEX = NUM_FEATURES  # 768


def encode_fens_to_padded_array(fens: list[str]) -> np.ndarray:
    """Encode a list of FEN strings into an ``(N, 32)`` ``int16`` array padded with ``768``."""
    count = len(fens)
    out = np.full((count, MAX_ACTIVE_FEATURES), PAD_INDEX, dtype=np.int16)
    for row_idx, fen in enumerate(fens):
        feats = encode_fen(fen)
        n = min(len(feats), MAX_ACTIVE_FEATURES)
        out[row_idx, :n] = feats[:n]
    return out


class ChessEvalDataset(Dataset):
    """In-memory dataset of ``(padded_features, wdl, cp_stm)`` loaded from Parquet."""

    def __init__(
        self,
        features: np.ndarray,
        wdl: np.ndarray,
        cp_stm: np.ndarray,
    ) -> None:
        self.features = torch.from_numpy(features.astype(np.int64, copy=False))
        self.wdl = torch.from_numpy(wdl.astype(np.float32, copy=False))
        self.cp_stm = torch.from_numpy(cp_stm.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return int(self.wdl.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.features[index], self.wdl[index], self.cp_stm[index]

    @classmethod
    def from_parquet(cls, path: str | Path, *, max_rows: int | None = None) -> ChessEvalDataset:
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["fen", "wdl", "cp_stm"])
        if max_rows is not None and table.num_rows > max_rows:
            table = table.slice(0, max_rows)
        fens = table["fen"].to_pylist()
        wdl = table["wdl"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        cp_stm = table["cp_stm"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        features = encode_fens_to_padded_array(fens)
        return cls(features=features, wdl=wdl, cp_stm=cp_stm)


def resolve_parquet_split(
    dataset_source: str | Path,
    split: str,
    *,
    config_name: str = "evals_quiet",
) -> Path:
    """Resolve ``<split>.parquet`` from a local folder or download it from Hugging Face."""
    local = Path(dataset_source)
    if local.is_dir():
        path = local / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing local split file: {path}")
        return path

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=str(dataset_source),
        filename=f"{config_name}/{split}.parquet",
        repo_type="dataset",
    )
    return Path(downloaded)
