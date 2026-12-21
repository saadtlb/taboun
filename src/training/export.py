"""Export a trained PyTorch checkpoint to lightweight NumPy ``.npz`` weights.

Also writes a sidecar ``<bot_id>.json`` provenance manifest (architecture,
training config, validation metrics, SHA-256 checksum) and verifies numerical
equivalence between PyTorch and pure-NumPy inference on sample positions.

Example::

    python -m src.training.export \
        --checkpoint data/training/runs/taboun1_1/best.pt \
        --bot-id taboun1_1 \
        --push-to-hub saadtaleb/taboun
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch

from src.nn.encoding import DEFAULT_WDL_SCALE, NUM_FEATURES, active_features
from src.nn.mlp import SparseMLP
from src.nn.weights import DEFAULT_HF_REPO, default_weights_path
from src.training.dataset import PAD_INDEX
from src.training.train_eval import SparseEvalNet

VERIFY_FENS = (
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sparse_mlp_from_torch(model: SparseEvalNet) -> SparseMLP:
    """Convert a trained :class:`SparseEvalNet` into a pure-NumPy :class:`SparseMLP`."""
    state = model.state_dict()
    return SparseMLP(
        w1=state["emb.weight"][:NUM_FEATURES].detach().cpu().numpy(),
        b1=state["b1"].detach().cpu().numpy(),
        w2=state["fc2.weight"].detach().cpu().numpy().T,
        b2=state["fc2.bias"].detach().cpu().numpy(),
        w3=state["fc3.weight"].detach().cpu().numpy().reshape(-1),
        b3=float(state["fc3.bias"].detach().cpu().item()),
        scale=model.scale,
    )


def verify_equivalence(torch_model: SparseEvalNet, numpy_model: SparseMLP, tol: float = 1e-4) -> float:
    """Assert that PyTorch and NumPy logits match across sample positions."""
    torch_model.eval()
    max_diff = 0.0
    with torch.no_grad():
        for fen in VERIFY_FENS:
            board = chess.Board(fen)
            feats = active_features(board)
            padded = feats + [PAD_INDEX] * max(0, 32 - len(feats))
            torch_logit = float(torch_model(torch.tensor([padded], dtype=torch.long)).item())
            numpy_logit = numpy_model.forward_logit(feats)
            diff = abs(torch_logit - numpy_logit)
            max_diff = max(max_diff, diff)
            if diff > tol:
                raise AssertionError(
                    f"PyTorch/NumPy mismatch on {fen}: torch={torch_logit} numpy={numpy_logit} diff={diff}"
                )
    return max_diff


def export_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    bot_id: str,
) -> tuple[Path, Path]:
    """Export ``checkpoint_path`` to ``output_path`` (``.npz``) and a sidecar ``.json``."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hidden1 = int(ckpt["hidden1"])
    hidden2 = int(ckpt["hidden2"])
    scale = float(ckpt.get("scale", DEFAULT_WDL_SCALE))

    torch_model = SparseEvalNet(hidden1=hidden1, hidden2=hidden2, scale=scale)
    torch_model.load_state_dict(ckpt["state_dict"])
    numpy_model = sparse_mlp_from_torch(torch_model)

    max_diff = verify_equivalence(torch_model, numpy_model)
    npz_path = numpy_model.save_npz(output_path)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "bot_id": bot_id,
        "arch": ckpt.get("arch", "sparse_mlp"),
        "hidden_sizes": [hidden1, hidden2],
        "scale": scale,
        "epoch": ckpt.get("epoch"),
        "metrics": ckpt.get("metrics", {}),
        "training_config": ckpt.get("config", {}),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "weights_file": npz_path.name,
        "weights_sha256": sha256_file(npz_path),
        "weights_bytes": npz_path.stat().st_size,
        "torch_numpy_max_diff": max_diff,
    }
    manifest_path = npz_path.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Exported {npz_path} ({manifest['weights_bytes'] / 1024:.1f} KiB, "
        f"max_diff={max_diff:.2e}) and {manifest_path}",
        flush=True,
    )
    return npz_path, manifest_path


def push_weights_to_hub(
    npz_path: Path,
    manifest_path: Path,
    *,
    bot_id: str,
    repo_id: str = DEFAULT_HF_REPO,
) -> None:
    """Upload ``<bot_id>/<bot_id>.npz`` and ``.json`` to Hugging Face."""
    from huggingface_hub import HfApi

    api = HfApi()
    for path in (npz_path, manifest_path):
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{bot_id}/{path.name}",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Publish {bot_id}/{path.name}",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a PyTorch checkpoint to lightweight .npz weights.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt checkpoint.")
    parser.add_argument("--bot-id", default="taboun1_1", help="Target bot id (e.g. taboun1_1).")
    parser.add_argument("--out", type=Path, default=None, help="Output .npz path (default: data/weights/<bot_id>.npz).")
    parser.add_argument("--push-to-hub", default="", help=f"Optional HF model repo id (e.g. {DEFAULT_HF_REPO}).")
    args = parser.parse_args(argv)

    out_path = args.out or default_weights_path(args.bot_id)
    npz_path, manifest_path = export_checkpoint(args.checkpoint, out_path, bot_id=args.bot_id)

    if args.push_to_hub:
        print(f"Uploading {args.bot_id} weights to {args.push_to_hub}...", flush=True)
        push_weights_to_hub(npz_path, manifest_path, bot_id=args.bot_id, repo_id=args.push_to_hub)
        print("Upload complete.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
