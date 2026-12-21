"""Train a sparse-input MLP chess evaluation network in PyTorch.

Reusable across neural evaluation versions (``taboun1_1``, ``taboun1_2``, ...).
Reads curated Parquet splits (local folder or Hugging Face ``saadtaleb/taboun-data``),
trains ``SparseEvalNet`` with ``BCEWithLogitsLoss`` on side-to-move WDL targets,
and writes checkpoints with full provenance under ``data/training/runs/<name>/``.

Example::

    python -m src.training.train_eval \
        --name taboun1_1 \
        --dataset data/training/datasets/evals_quiet \
        --hidden1 128 --hidden2 32 \
        --epochs 20 --batch-size 4096
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.nn.encoding import DEFAULT_WDL_SCALE, NUM_FEATURES
from src.training.dataset import ChessEvalDataset, PAD_INDEX, resolve_parquet_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = REPO_ROOT / "data" / "training" / "runs"


class SparseEvalNet(nn.Module):
    """Sparse 768-input MLP matching :class:`src.nn.mlp.SparseMLP` exactly."""

    def __init__(
        self,
        hidden1: int = 128,
        hidden2: int = 32,
        scale: float = DEFAULT_WDL_SCALE,
    ) -> None:
        super().__init__()
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.scale = float(scale)

        self.emb = nn.EmbeddingBag(
            NUM_FEATURES + 1,
            hidden1,
            mode="sum",
            padding_idx=PAD_INDEX,
        )
        self.b1 = nn.Parameter(torch.zeros(hidden1))
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)

        # Small symmetric init keeps initial logits near 0 (50% WDL).
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.emb.weight[PAD_INDEX].zero_()

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.emb(indices) + self.b1)
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2).squeeze(-1)


def current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_split(
    model: SparseEvalNet,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_bce = 0.0
    total_wdl_mae = 0.0
    total_count = 0
    balanced_cp_err = 0.0
    balanced_count = 0

    for indices, wdl, cp_stm in loader:
        indices = indices.to(device, non_blocking=True)
        wdl = wdl.to(device, non_blocking=True)
        cp_stm = cp_stm.to(device, non_blocking=True)

        logits = model(indices)
        bce = F.binary_cross_entropy_with_logits(logits, wdl, reduction="sum")
        pred_wdl = torch.sigmoid(logits)
        wdl_mae = torch.abs(pred_wdl - wdl).sum()

        n = int(wdl.shape[0])
        total_bce += float(bce.item())
        total_wdl_mae += float(wdl_mae.item())
        total_count += n

        mask = torch.abs(cp_stm) <= 400.0
        if mask.any():
            pred_cp = logits[mask] * model.scale
            balanced_cp_err += float(torch.abs(pred_cp - cp_stm[mask]).sum().item())
            balanced_count += int(mask.sum().item())

    return {
        "bce": total_bce / max(1, total_count),
        "wdl_mae": total_wdl_mae / max(1, total_count),
        "balanced_cp_mae": balanced_cp_err / max(1, balanced_count),
    }


def save_checkpoint(
    path: Path,
    model: SparseEvalNet,
    *,
    epoch: int,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "sparse_mlp",
            "hidden1": model.hidden1,
            "hidden2": model.hidden2,
            "scale": model.scale,
            "epoch": epoch,
            "metrics": metrics,
            "config": config,
            "state_dict": model.state_dict(),
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a sparse MLP chess evaluation network.")
    parser.add_argument("--name", default="taboun1_1", help="Run / bot name.")
    parser.add_argument(
        "--dataset",
        default="data/training/datasets/evals_quiet",
        help="Local dataset folder or HF dataset repo id (e.g. saadtaleb/taboun-data).",
    )
    parser.add_argument("--config-name", default="evals_quiet", help="HF subset name when --dataset is a repo id.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoint output dir (default: data/training/runs/<name>).")
    parser.add_argument("--hidden1", type=int, default=128)
    parser.add_argument("--hidden2", type=int, default=32)
    parser.add_argument("--scale", type=float, default=DEFAULT_WDL_SCALE)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional cap for quick smoke runs.")
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu.")
    parser.add_argument("--export-npz", type=Path, default=None, help="Optionally export best checkpoint to .npz after training.")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = select_device(args.device)
    use_amp = device.type == "cuda"
    run_dir = args.out_dir or (DEFAULT_RUNS_DIR / args.name)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading splits from {args.dataset} on device={device}...", flush=True)
    train_path = resolve_parquet_split(args.dataset, "train", config_name=args.config_name)
    val_path = resolve_parquet_split(args.dataset, "val", config_name=args.config_name)

    train_ds = ChessEvalDataset.from_parquet(train_path, max_rows=args.max_train_rows)
    val_ds = ChessEvalDataset.from_parquet(val_path, max_rows=args.max_val_rows)
    print(f"Loaded train={len(train_ds):,} val={len(val_ds):,}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    model = SparseEvalNet(args.hidden1, args.hidden2, scale=args.scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "name": args.name,
        "dataset": str(args.dataset),
        "config_name": args.config_name,
        "hidden1": args.hidden1,
        "hidden2": args.hidden2,
        "scale": args.scale,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "git_commit": current_git_commit(),
    }

    best_bce = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        train_bce_sum = 0.0
        train_count = 0

        for indices, wdl, _ in train_loader:
            indices = indices.to(device, non_blocking=True)
            wdl = wdl.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(indices)
                loss = F.binary_cross_entropy_with_logits(logits, wdl)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            n = int(wdl.shape[0])
            train_bce_sum += float(loss.item()) * n
            train_count += n

        scheduler.step()
        val_metrics = evaluate_split(model, val_loader, device)
        train_bce = train_bce_sum / max(1, train_count)
        elapsed = time.perf_counter() - started

        row = {
            "epoch": epoch,
            "train_bce": round(train_bce, 6),
            "val_bce": round(val_metrics["bce"], 6),
            "val_wdl_mae": round(val_metrics["wdl_mae"], 6),
            "val_balanced_cp_mae": round(val_metrics["balanced_cp_mae"], 2),
            "lr": round(scheduler.get_last_lr()[0], 6),
            "seconds": round(elapsed, 2),
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_bce={row['train_bce']:.5f} val_bce={row['val_bce']:.5f} "
            f"wdl_mae={row['val_wdl_mae']:.4f} cp_mae(|cp|<=400)={row['val_balanced_cp_mae']:.1f} "
            f"({elapsed:.1f}s)",
            flush=True,
        )

        save_checkpoint(run_dir / "last.pt", model, epoch=epoch, metrics=val_metrics, config=config)
        if val_metrics["bce"] < best_bce:
            best_bce = val_metrics["bce"]
            save_checkpoint(run_dir / "best.pt", model, epoch=epoch, metrics=val_metrics, config=config)

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best checkpoint saved to {run_dir / 'best.pt'} (val_bce={best_bce:.5f})", flush=True)

    if args.export_npz is not None:
        from src.training.export import export_checkpoint

        export_checkpoint(run_dir / "best.pt", args.export_npz, bot_id=args.name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
