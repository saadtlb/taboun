"""Train the NNUE evaluation of Taboun1_2 with PyTorch.

Reads train.parquet and val.parquet written by prepare_data.py and teaches a
two-perspective NNUE with 8 phase output buckets to predict Stockfish's scores.
At the end it writes the weights of the best epoch to
data/weights/taboun1_2/taboun1_2.npz, the file the bot reads with NumPy, see
src/evaluation/nnue_evaluation_function.py.

Each side's pieces (at most 32 indices in 0..767) pass through the same
768 -> 128 layer with SCReLU activation, clip(x, 0, 1)^2. The two halves are
concatenated into 256 values, reduced to 32 with SCReLU, and scored by one of
8 output heads chosen from the remaining piece count.

During training, positions with no castling rights are randomly mirrored left
to right (files a..h reversed), which nearly doubles the training data for free.

    python -m src.training.train_1_2 --dataset data/training/datasets/evals_quiet_8m
"""

import argparse
import math
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

from src.evaluation.neural_evaluation_function import INPUTS, SCALE
from src.evaluation.nnue_evaluation_function import (
    BUCKETS,
    WEIGHTS_PATH,
    both_perspectives,
    phase_bucket,
)
from src.training.train_1_1 import REPO_ROOT, ensure_dataset, git_commit, write_weights

HIDDEN1 = 128
HIDDEN2 = 32
MAX_PIECES = 32
READ_BATCH = 100_000
BATCH_SIZE = 4096
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-4
SEED = 42


def screlu(values: torch.Tensor) -> torch.Tensor:
    """Clip to [0, 1] and square."""
    clipped = torch.clamp(values, 0.0, 1.0)
    return clipped * clipped


def mirror_files(pieces: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Flip files a..h on the active piece indices of the selected rows.

    Each index is plane * 64 + rank * 8 + file. Because 64 and 8 are multiples
    of 8, XOR with 7 replaces file with 7 - file while leaving plane and rank
    untouched. Padding slots equal INPUTS and stay untouched.
    """
    flipped = torch.where(pieces < INPUTS, pieces ^ 7, pieces)
    return torch.where(mask.unsqueeze(1), flipped, pieces)


class NnueNetwork(nn.Module):
    """Two-perspective NNUE: (768 -> 128) x 2 -> 32 -> 8 phase buckets -> 1."""

    def __init__(
        self,
        hidden1: int = HIDDEN1,
        hidden2: int = HIDDEN2,
        buckets: int = BUCKETS,
    ) -> None:
        super().__init__()
        # Row INPUTS is a fixed zero row used to pad positions with fewer than 32 pieces.
        self.features = nn.EmbeddingBag(INPUTS + 1, hidden1, mode="sum", padding_idx=INPUTS)
        self.bias = nn.Parameter(torch.zeros(hidden1))
        self.hidden = nn.Linear(2 * hidden1, hidden2)
        self.output = nn.Linear(hidden2, buckets)

        # EmbeddingBag defaults to N(0, 1), which saturates SCReLU when 32 rows are summed.
        limit = 1.0 / math.sqrt(INPUTS)
        nn.init.uniform_(self.features.weight, -limit, limit)
        with torch.no_grad():
            self.features.weight[INPUTS].zero_()

    def forward(
        self,
        own_pieces: torch.Tensor,
        opponent_pieces: torch.Tensor,
        buckets: torch.Tensor,
    ) -> torch.Tensor:
        own = screlu(self.features(own_pieces) + self.bias)
        opponent = screlu(self.features(opponent_pieces) + self.bias)
        hidden1 = torch.cat((own, opponent), dim=1)
        hidden2 = screlu(self.hidden(hidden1))
        all_outputs = self.output(hidden2)  # one score per phase bucket
        return all_outputs.gather(1, buckets.unsqueeze(1)).squeeze(1)


def network_weights(network: NnueNetwork) -> dict:
    """The arrays the bot reads, laid out as nnue_evaluation_function.py expects."""
    tensors = {
        "w1": network.features.weight[:INPUTS],  # 768 x 128, one row per input
        "b1": network.bias,
        "w2": network.hidden.weight.T,  # 256 x 32
        "b2": network.hidden.bias,
        "w3": network.output.weight,  # 8 x 32, one vector per phase bucket
        "b3": network.output.bias,  # 8
    }
    return {name: tensor.detach().cpu().contiguous().numpy() for name, tensor in tensors.items()}


def read_positions(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Piece indices for both perspectives (padded to 32), buckets, mirror flags and scores."""
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    own = np.full((total, MAX_PIECES), INPUTS, dtype=np.int16)
    opponent = np.full((total, MAX_PIECES), INPUTS, dtype=np.int16)
    buckets = np.empty(total, dtype=np.uint8)
    can_mirror = np.empty(total, dtype=np.bool_)
    scores = np.empty(total, dtype=np.float32)

    row = 0
    for batch in parquet.iter_batches(batch_size=READ_BATCH, columns=["fen", "cp"]):
        fens = batch.column("fen").to_pylist()
        cps = batch.column("cp").to_pylist()
        for fen, cp in zip(fens, cps):
            board = chess.Board(fen + " 0 1")
            own_indices, opponent_indices = both_perspectives(board)
            own[row, : len(own_indices)] = own_indices
            opponent[row, : len(opponent_indices)] = opponent_indices
            buckets[row] = phase_bucket(board)
            can_mirror[row] = board.castling_rights == 0
            scores[row] = cp
            row += 1

    return (
        torch.from_numpy(own),
        torch.from_numpy(opponent),
        torch.from_numpy(buckets),
        torch.from_numpy(can_mirror),
        torch.from_numpy(scores),
    )


def loss_and_error(
    network: NnueNetwork,
    own: torch.Tensor,
    opponent: torch.Tensor,
    buckets: torch.Tensor,
    scores: torch.Tensor,
) -> tuple[float, float]:
    """Mean loss, and mean error in centipawns on positions within 400 centipawns."""
    network.eval()
    total_loss = 0.0
    total_error = 0.0
    close_positions = 0
    with torch.no_grad():
        for start in range(0, len(scores), BATCH_SIZE):
            end = start + BATCH_SIZE
            cp = scores[start:end]
            output = network(own[start:end].int(), opponent[start:end].int(), buckets[start:end].long())
            target = torch.sigmoid(cp / SCALE)
            total_loss += F.binary_cross_entropy_with_logits(output, target, reduction="sum").item()
            # Far from equality the score saturates, so the error in centipawns says little there.
            close = cp.abs() <= 400
            total_error += (output[close] * SCALE - cp[close]).abs().sum().item()
            close_positions += close.sum().item()
    return total_loss / len(scores), total_error / close_positions


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the NNUE evaluation of Taboun1_2.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "training" / "datasets" / "evals_quiet_8m")
    parser.add_argument("--out", type=Path, default=WEIGHTS_PATH, help="Where to write the weights.")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ensure_dataset(args.dataset)
    print(f"Reading {args.dataset}...", flush=True)
    train_own, train_opp, train_buckets, train_mirror, train_scores = read_positions(args.dataset / "train.parquet")
    val_own, val_opp, val_buckets, _, val_scores = read_positions(args.dataset / "val.parquet")
    print(f"{len(train_scores):,} training and {len(val_scores):,} validation positions, on {device}", flush=True)

    train_own = train_own.to(device)
    train_opp = train_opp.to(device)
    train_buckets = train_buckets.to(device)
    train_mirror = train_mirror.to(device)
    train_scores = train_scores.to(device)
    val_own = val_own.to(device)
    val_opp = val_opp.to(device)
    val_buckets = val_buckets.to(device)
    val_scores = val_scores.to(device)

    network = NnueNetwork().to(device)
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
            own_batch = train_own[batch].int()
            opp_batch = train_opp[batch].int()
            flip = train_mirror[batch] & (torch.rand(len(batch), device=device) < 0.5)
            own_batch = mirror_files(own_batch, flip)
            opp_batch = mirror_files(opp_batch, flip)

            output = network(own_batch, opp_batch, train_buckets[batch].long())
            target = torch.sigmoid(train_scores[batch] / SCALE)
            loss = F.binary_cross_entropy_with_logits(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        schedule.step()

        train_loss = total_loss / len(train_scores)
        val_loss, val_error = loss_and_error(network, val_own, val_opp, val_buckets, val_scores)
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
        "hidden1": HIDDEN1,
        "hidden2": HIDDEN2,
        "buckets": BUCKETS,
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
