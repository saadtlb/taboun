"""Train the neural evaluation of Taboun1_1 with PyTorch.

Reads train.parquet and val.parquet written by prepare_data.py and teaches the
network to predict Stockfish's scores. At the end it writes the weights of the
best epoch to data/weights/taboun1_1/taboun1_1.npz, the file the bot reads with NumPy,
see src/evaluation/neural_evaluation_function.py.

The network is 768 inputs -> 128 -> 32 -> 1 output. It learns a win
probability, sigmoid(cp / SCALE), with a cross-entropy loss: the gap between
+400 and +800 counts less than the gap between 0 and +400, because an extra
pawn matters less when one side is already winning.

A JSON file next to the weights records the settings, the git commit and the
validation scores of the epoch that was kept.

    python -m src.training.train_1_1 --dataset data/training/datasets/evals_quiet
"""

import argparse
import json
import subprocess
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch import nn

from src.evaluation.neural_evaluation_function import INPUTS, SCALE, WEIGHTS_PATH, input_indices

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_DATASET_REPO = "saadtaleb/taboun-data"

HIDDEN1 = 128
HIDDEN2 = 32
BATCH_SIZE = 4096
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-4
SEED = 42


def make_network() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(INPUTS, HIDDEN1),
        nn.ReLU(),
        nn.Linear(HIDDEN1, HIDDEN2),
        nn.ReLU(),
        nn.Linear(HIDDEN2, 1),
    )


def network_weights(network: nn.Sequential) -> dict:
    """The arrays the bot reads, laid out as neural_evaluation_function.py expects."""
    first, second, third = network[0], network[2], network[4]
    tensors = {
        "w1": first.weight.T,  # 768 x 128, one row per input
        "b1": first.bias,
        "w2": second.weight.T,  # 128 x 32
        "b2": second.bias,
        "w3": third.weight[0],  # 32
        "b3": third.bias[0],
    }
    return {name: tensor.detach().cpu().contiguous().numpy() for name, tensor in tensors.items()}


def read_positions(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """The inputs as a 0/1 matrix with one row per position, and the scores."""
    table = pq.read_table(path, columns=["fen", "cp"])
    fens = table["fen"].to_pylist()
    inputs = np.zeros((len(fens), INPUTS), dtype=np.uint8)  # 768 bytes per position
    for row, fen in enumerate(fens):
        inputs[row, input_indices(chess.Board(fen + " 0 1"))] = 1
    scores = np.array(table["cp"].to_pylist(), dtype=np.float32)
    return torch.from_numpy(inputs), torch.from_numpy(scores)


def loss_and_error(network: nn.Sequential, inputs: torch.Tensor, scores: torch.Tensor) -> tuple[float, float]:
    """Mean loss, and mean error in centipawns on positions within 400 centipawns."""
    network.eval()
    total_loss = 0.0
    total_error = 0.0
    close_positions = 0
    with torch.no_grad():
        for start in range(0, len(scores), BATCH_SIZE):
            cp = scores[start : start + BATCH_SIZE]
            output = network(inputs[start : start + BATCH_SIZE].float()).squeeze(1)
            target = torch.sigmoid(cp / SCALE)
            total_loss += F.binary_cross_entropy_with_logits(output, target, reduction="sum").item()
            # Far from equality the score saturates, so the error in centipawns says little there.
            close = cp.abs() <= 400
            total_error += (output[close] * SCALE - cp[close]).abs().sum().item()
            close_positions += close.sum().item()
    return total_loss / len(scores), total_error / close_positions


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def write_weights(path: Path, weights: dict, report: dict) -> None:
    """Write the NumPy weights file and its JSON report next to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **weights)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def ensure_dataset(path: Path) -> Path:
    """Download the prepared dataset from Hugging Face if it is not on disk yet."""
    if (path / "train.parquet").is_file() and (path / "val.parquet").is_file():
        return path
    name = path.name
    print(f"Downloading {name} from {HF_DATASET_REPO}...", flush=True)
    snapshot_download(
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        allow_patterns=f"{name}/*",
        local_dir=path.parent,
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the neural evaluation.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "training" / "datasets" / "evals_quiet")
    parser.add_argument("--out", type=Path, default=WEIGHTS_PATH, help="Where to write the weights.")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ensure_dataset(args.dataset)
    print(f"Reading {args.dataset}...", flush=True)
    train_inputs, train_scores = read_positions(args.dataset / "train.parquet")
    val_inputs, val_scores = read_positions(args.dataset / "val.parquet")
    print(f"{len(train_scores):,} training and {len(val_scores):,} validation positions, on {device}", flush=True)
    train_inputs, train_scores = train_inputs.to(device), train_scores.to(device)
    val_inputs, val_scores = val_inputs.to(device), val_scores.to(device)

    network = make_network().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # The learning rate falls from LEARNING_RATE to zero along a half cosine.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best = None
    for epoch in range(1, args.epochs + 1):
        network.train()
        total_loss = 0.0
        order = torch.randperm(len(train_scores), device=device)  # a new shuffle each epoch
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            output = network(train_inputs[batch].float()).squeeze(1)
            target = torch.sigmoid(train_scores[batch] / SCALE)
            loss = F.binary_cross_entropy_with_logits(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        schedule.step()

        train_loss = total_loss / len(train_scores)
        val_loss, val_error = loss_and_error(network, val_inputs, val_scores)
        print(
            f"epoch {epoch:2d}/{args.epochs}  train loss {train_loss:.5f}  "
            f"val loss {val_loss:.5f}  val error {val_error:.1f} cp",
            flush=True,
        )
        if best is None or val_loss < best["val_loss"]:
            best = {"epoch": epoch, "val_loss": val_loss, "val_error_cp": val_error, "weights": network_weights(network)}

    report = {
        "dataset": str(args.dataset),
        "train_positions": len(train_scores),
        "val_positions": len(val_scores),
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "git_commit": git_commit(),
        "best_epoch": best["epoch"],
        "val_loss": best["val_loss"],
        "val_error_cp": best["val_error_cp"],
    }
    write_weights(args.out, best["weights"], report)
    print(f"Wrote the weights of epoch {best['epoch']} to {args.out}", flush=True)


if __name__ == "__main__":
    main()
