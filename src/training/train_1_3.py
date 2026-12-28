"""Train Taboun1_3's king-bucketed NNUE with a factorizer and self-play data.

Reads Lichess positions (evals_quiet_8m) and Stockfish self-play positions
(selfplay) and trains a two-perspective NNUE with horizontal mirroring on the
king, 8 king buckets and 8 phase output buckets:

    Side to move (8 x 768) --\\
                              +-> shared layer (128, SCReLU) -> concat (256)
    Opponent     (8 x 768) --/                                      |
                                                                    v
                                             32 (SCReLU) -> 8 phase buckets -> 1

During training, a shared 768 -> 128 factorizer table is added to every king
bucket so rare king zones share general piece-square knowledge instead of
overfitting. At export time the factorizer is merged into w1, so playing pays
zero extra cost, see src/evaluation/king_nnue_evaluation_function.py.

Positions with a real game outcome (from selfplay) blend Stockfish's score with
the win/draw/loss result:

    target = (1 - WDL_WEIGHT) * sigmoid(cp / SCALE) + WDL_WEIGHT * result

    python -m src.training.train_1_3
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

from src.evaluation.king_nnue_evaluation_function import (
    KING_BUCKETS,
    TOTAL_INPUTS,
    WEIGHTS_PATH,
    perspective_indices,
)
from src.evaluation.neural_evaluation_function import INPUTS, SCALE
from src.evaluation.nnue_evaluation_function import BUCKETS, phase_bucket
from src.training.train_1_1 import REPO_ROOT, ensure_dataset, git_commit, write_weights
from src.training.train_1_2 import (
    BATCH_SIZE,
    HIDDEN1,
    HIDDEN2,
    LEARNING_RATE,
    MAX_PIECES,
    READ_BATCH,
    SEED,
    WEIGHT_DECAY,
    loss_and_error,
    screlu,
)

WDL_WEIGHT = 0.25


def blend_target(cp: float, result: float | None) -> float:
    """Win probability target, blending Stockfish's score with the game outcome."""
    eval_win = 1.0 / (1.0 + math.exp(-cp / SCALE))
    if result is None:
        return eval_win
    return (1.0 - WDL_WEIGHT) * eval_win + WDL_WEIGHT * result


class KingNnueNetwork(nn.Module):
    """Two-perspective king-bucketed NNUE with a shared 768-input factorizer."""

    def __init__(
        self,
        hidden1: int = HIDDEN1,
        hidden2: int = HIDDEN2,
        buckets: int = BUCKETS,
    ) -> None:
        super().__init__()
        # Bucket-specific weights start at zero; shared weights carry general piece-square knowledge.
        self.features = nn.EmbeddingBag(TOTAL_INPUTS + 1, hidden1, mode="sum", padding_idx=TOTAL_INPUTS)
        self.shared = nn.EmbeddingBag(INPUTS + 1, hidden1, mode="sum", padding_idx=INPUTS)
        self.bias = nn.Parameter(torch.zeros(hidden1))
        self.hidden = nn.Linear(2 * hidden1, hidden2)
        self.output = nn.Linear(hidden2, buckets)

        limit = 1.0 / math.sqrt(INPUTS)
        nn.init.uniform_(self.shared.weight, -limit, limit)
        nn.init.zeros_(self.features.weight)
        with torch.no_grad():
            self.shared.weight[INPUTS].zero_()

    def encode_side(self, pieces: torch.Tensor) -> torch.Tensor:
        base = torch.where(pieces < TOTAL_INPUTS, pieces % INPUTS, INPUTS)
        return screlu(self.features(pieces) + self.shared(base) + self.bias)

    def forward(
        self,
        own_pieces: torch.Tensor,
        opponent_pieces: torch.Tensor,
        buckets: torch.Tensor,
    ) -> torch.Tensor:
        own = self.encode_side(own_pieces)
        opponent = self.encode_side(opponent_pieces)
        hidden1 = torch.cat((own, opponent), dim=1)
        hidden2 = screlu(self.hidden(hidden1))
        all_outputs = self.output(hidden2)
        return all_outputs.gather(1, buckets.unsqueeze(1)).squeeze(1)


def network_weights(network: KingNnueNetwork) -> dict:
    """Merge the factorizer into w1 and export arrays as king_nnue_evaluation_function expects."""
    bucket_weights = network.features.weight[:TOTAL_INPUTS].reshape(KING_BUCKETS, INPUTS, -1)
    shared_weights = network.shared.weight[:INPUTS].unsqueeze(0)
    merged_w1 = (bucket_weights + shared_weights).reshape(TOTAL_INPUTS, -1)
    tensors = {
        "w1": merged_w1,  # 6144 x 128, one row per (king bucket, piece, square)
        "b1": network.bias,
        "w2": network.hidden.weight.T,  # 256 x 32
        "b2": network.hidden.bias,
        "w3": network.output.weight,  # 8 x 32, one vector per phase bucket
        "b3": network.output.bias,  # 8
    }
    return {name: tensor.detach().cpu().contiguous().numpy() for name, tensor in tensors.items()}


def read_dataset(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read a Parquet split into king-bucketed indices, phase buckets, scores and targets."""
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    has_result = "result" in parquet.schema.names
    columns = ["fen", "cp", "result"] if has_result else ["fen", "cp"]

    own = np.full((total, MAX_PIECES), TOTAL_INPUTS, dtype=np.int16)
    opponent = np.full((total, MAX_PIECES), TOTAL_INPUTS, dtype=np.int16)
    buckets = np.empty(total, dtype=np.uint8)
    scores = np.empty(total, dtype=np.float32)
    targets = np.empty(total, dtype=np.float32)

    row = 0
    for batch in parquet.iter_batches(batch_size=READ_BATCH, columns=columns):
        fens = batch.column("fen").to_pylist()
        cps = batch.column("cp").to_pylist()
        results = batch.column("result").to_pylist() if has_result else [None] * len(fens)
        for fen, cp, result in zip(fens, cps, results):
            board = chess.Board(fen + " 0 1")
            own_indices = perspective_indices(board, board.turn)
            opponent_indices = perspective_indices(board, not board.turn)
            own[row, : len(own_indices)] = own_indices
            opponent[row, : len(opponent_indices)] = opponent_indices
            buckets[row] = phase_bucket(board)
            scores[row] = cp
            targets[row] = blend_target(cp, result)
            row += 1

    return (
        torch.from_numpy(own),
        torch.from_numpy(opponent),
        torch.from_numpy(buckets),
        torch.from_numpy(scores),
        torch.from_numpy(targets),
    )


def concat_datasets(parts: list[tuple]) -> tuple:
    """Stack several loaded datasets into one set of tensors."""
    return tuple(torch.cat([part[column] for part in parts], dim=0) for column in range(len(parts[0])))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Taboun1_3 on Lichess + self-play positions.")
    parser.add_argument(
        "--lichess",
        type=Path,
        default=REPO_ROOT / "data" / "training" / "datasets" / "evals_quiet_8m",
        help="Lichess quiet dataset folder.",
    )
    parser.add_argument(
        "--selfplay",
        type=Path,
        default=REPO_ROOT / "data" / "training" / "datasets" / "selfplay",
        help="Self-play dataset folder with (fen, cp, result).",
    )
    parser.add_argument("--out", type=Path, default=WEIGHTS_PATH, help="Where to write the weights.")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ensure_dataset(args.lichess)
    ensure_dataset(args.selfplay)
    print(f"Reading {args.lichess} and {args.selfplay}...", flush=True)
    lichess_train = read_dataset(args.lichess / "train.parquet")
    selfplay_train = read_dataset(args.selfplay / "train.parquet")
    train_own, train_opp, train_buckets, _, train_targets = concat_datasets([lichess_train, selfplay_train])

    val_lichess = read_dataset(args.lichess / "val.parquet")
    val_selfplay = read_dataset(args.selfplay / "val.parquet")

    print(
        f"{len(train_targets):,} training ({len(lichess_train[0]):,} Lichess + "
        f"{len(selfplay_train[0]):,} self-play), "
        f"{len(val_lichess[0]):,} Lichess val, {len(val_selfplay[0]):,} self-play val, on {device}",
        flush=True,
    )

    train_own = train_own.to(device)
    train_opp = train_opp.to(device)
    train_buckets = train_buckets.to(device)
    train_targets = train_targets.to(device)

    vl_own, vl_opp, vl_buckets, vl_scores, _ = (tensor.to(device) for tensor in val_lichess)
    vs_own, vs_opp, vs_buckets, vs_scores, _ = (tensor.to(device) for tensor in val_selfplay)

    network = KingNnueNetwork().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best = None
    for epoch in range(1, args.epochs + 1):
        network.train()
        total_loss = 0.0
        order = torch.randperm(len(train_targets), device=device)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            output = network(
                train_own[batch].int(),
                train_opp[batch].int(),
                train_buckets[batch].long(),
            )
            loss = F.binary_cross_entropy_with_logits(output, train_targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        schedule.step()

        train_loss = total_loss / len(train_targets)
        lichess_loss, lichess_err = loss_and_error(network, vl_own, vl_opp, vl_buckets, vl_scores)
        selfplay_loss, selfplay_err = loss_and_error(network, vs_own, vs_opp, vs_buckets, vs_scores)
        combined_loss = 0.5 * (lichess_loss + selfplay_loss)
        print(
            f"epoch {epoch:2d}/{args.epochs}  train {train_loss:.5f}  "
            f"lichess {lichess_loss:.5f} ({lichess_err:.1f} cp)  "
            f"selfplay {selfplay_loss:.5f} ({selfplay_err:.1f} cp)",
            flush=True,
        )
        if best is None or combined_loss < best["combined_val_loss"]:
            best = {
                "epoch": epoch,
                "combined_val_loss": combined_loss,
                "lichess_val_loss": lichess_loss,
                "lichess_val_error_cp": lichess_err,
                "selfplay_val_loss": selfplay_loss,
                "selfplay_val_error_cp": selfplay_err,
                "weights": network_weights(network),
            }

    report = {
        "lichess_dataset": str(args.lichess),
        "selfplay_dataset": str(args.selfplay),
        "train_positions": len(train_targets),
        "lichess_train_positions": len(lichess_train[0]),
        "selfplay_train_positions": len(selfplay_train[0]),
        "wdl_weight": WDL_WEIGHT,
        "king_buckets": KING_BUCKETS,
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
        "lichess_val_loss": best["lichess_val_loss"],
        "lichess_val_error_cp": best["lichess_val_error_cp"],
        "selfplay_val_loss": best["selfplay_val_loss"],
        "selfplay_val_error_cp": best["selfplay_val_error_cp"],
    }
    write_weights(args.out, best["weights"], report)
    print(f"Wrote the weights of epoch {best['epoch']} to {args.out}", flush=True)


if __name__ == "__main__":
    main()
