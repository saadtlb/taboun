"""Train Taboun1_4's Chess Transformer (policy + value) with PyTorch and export to ONNX.

Reads Lichess (policy_lichess_8m) and Stockfish self-play (policy_selfplay_2m)
datasets containing (fen, move, cp[, result]) and trains an 8-layer Pre-LN
Transformer over the 64 board squares:

    64 square tokens (piece embedding + square embedding + global castling/ep)
        -> 8 x TransformerBlock (6 heads, 192 dim, 384 FFN, learned 64x64 attention bias)
        -> Policy head: query @ key.T over 64x64 squares + underpromotion bonuses (4,168 moves)
        -> Value head: per-square 32-dim projection -> flatten (2,048) -> 128 -> 1 win logit

Training optimizes policy cross-entropy plus weighted value binary cross-entropy
using bfloat16 mixed precision on GPU, linear warmup and cosine learning-rate
decay. After each improved validation epoch, the best model is exported to
data/weights/taboun1_4/taboun1_4.onnx alongside a JSON training report.

    python -m src.training.train_1_4
"""

import argparse
import json
import math
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

from src.evaluation.neural_evaluation_function import SCALE
from src.evaluation.transformer_evaluation_function import (
    META_FEATURES,
    SQUARE_TOKENS,
    WEIGHTS_PATH,
    encode_board,
    encode_move,
)
from src.training.train_1_1 import REPO_ROOT, ensure_dataset, git_commit
from src.training.train_1_2 import READ_BATCH, SEED
from src.training.train_1_3 import WDL_WEIGHT, blend_target, concat_datasets

LAYERS = 8
DIM = 192
HEADS = 6
FFN_DIM = 384
POLICY_DIM = 64
VALUE_SQ_DIM = 32
VALUE_HIDDEN = 128

BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
MIN_LR_RATIO = 0.01
WARMUP_FRACTION = 0.05
WEIGHT_DECAY = 1e-4
VALUE_LOSS_WEIGHT = 2.0
GRAD_CLIP = 1.0


def build_underpromo_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Index tables mapping the 72 underpromotion slots to (base move, file bonus, validity bias)."""
    base_indices = []
    bonus_indices = []
    valid_bias = []
    for from_file in range(8):
        for direction in range(3):  # 0 capture-left, 1 push, 2 capture-right
            to_file = from_file + direction - 1
            is_on_board = 0 <= to_file < 8
            clamped_file = max(0, min(7, to_file))
            from_sq = 48 + from_file  # rank 7 in side-to-move orientation
            to_sq = 56 + clamped_file  # rank 8 in side-to-move orientation
            for kind in range(3):  # knight, bishop, rook
                base_indices.append(from_sq * 64 + to_sq)
                bonus_indices.append(clamped_file * 3 + kind)
                valid_bias.append(0.0 if is_on_board else -1e4)
    return (
        torch.tensor(base_indices, dtype=torch.long),
        torch.tensor(bonus_indices, dtype=torch.long),
        torch.tensor(valid_bias, dtype=torch.float32),
    )


class TransformerBlock(nn.Module):
    """Pre-LN self-attention block with a learned 64x64 pairwise chess geometry bias."""

    def __init__(self, dim: int, heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_bias = nn.Parameter(torch.zeros(1, heads, 64, 64))
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, tokens, width = x.shape
        hidden = self.norm1(x)
        qkv = self.qkv(hidden).reshape(batch_size, tokens, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=self.attn_bias)
        x = x + self.proj(attn.transpose(1, 2).reshape(batch_size, tokens, width))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class ChessTransformer(nn.Module):
    """Policy + value Chess Transformer over 64 squares."""

    def __init__(
        self,
        layers: int = LAYERS,
        dim: int = DIM,
        heads: int = HEADS,
        ffn_dim: int = FFN_DIM,
    ) -> None:
        super().__init__()
        self.piece_emb = nn.Embedding(SQUARE_TOKENS, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        self.meta_proj = nn.Linear(META_FEATURES, dim)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, ffn_dim) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

        # Policy head: dot product of from-square query and to-square key, plus rank-8 promotion bonus.
        self.pol_q = nn.Linear(dim, POLICY_DIM)
        self.pol_k = nn.Linear(dim, POLICY_DIM)
        self.promo_head = nn.Linear(dim, 3)

        # Spatial value head: keeps each square's features instead of averaging them away.
        self.val_sq = nn.Linear(dim, VALUE_SQ_DIM)
        self.val_fc1 = nn.Linear(64 * VALUE_SQ_DIM, VALUE_HIDDEN)
        self.val_fc2 = nn.Linear(VALUE_HIDDEN, 1)

        base_idx, bonus_idx, valid_bias = build_underpromo_tables()
        self.register_buffer("underpromo_base", base_idx)
        self.register_buffer("underpromo_bonus", bonus_idx)
        self.register_buffer("underpromo_bias", valid_bias)

    def forward(self, squares: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = squares.shape[0]
        x = self.piece_emb(squares) + self.pos_emb + self.meta_proj(meta).unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        q = self.pol_q(x)
        k = self.pol_k(x)
        base = torch.matmul(q, k.transpose(-2, -1)).reshape(batch_size, 4096) * (POLICY_DIM**-0.5)
        promo = self.promo_head(x[:, 56:64, :]).reshape(batch_size, 24)
        underpromo = base[:, self.underpromo_base] + promo[:, self.underpromo_bonus] + self.underpromo_bias
        policy_logits = torch.cat((base, underpromo), dim=1)

        value_squares = F.gelu(self.val_sq(x)).reshape(batch_size, 64 * VALUE_SQ_DIM)
        value_logit = self.val_fc2(F.gelu(self.val_fc1(value_squares))).squeeze(-1)
        return policy_logits, value_logit


def read_policy_dataset(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read a Parquet split into compact (squares, meta, moves, scores, targets) tensors."""
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    has_result = "result" in parquet.schema.names
    columns = ["fen", "move", "cp", "result"] if has_result else ["fen", "move", "cp"]

    squares = np.empty((total, 64), dtype=np.uint8)
    meta = np.empty((total, META_FEATURES), dtype=np.uint8)
    moves = np.empty(total, dtype=np.int16)
    scores = np.empty(total, dtype=np.float32)
    targets = np.empty(total, dtype=np.float32)

    row = 0
    for batch in parquet.iter_batches(batch_size=READ_BATCH, columns=columns):
        fens = batch.column("fen").to_pylist()
        move_texts = batch.column("move").to_pylist()
        cps = batch.column("cp").to_pylist()
        results = batch.column("result").to_pylist() if has_result else [None] * len(fens)
        for fen, move_text, cp, result in zip(fens, move_texts, cps, results):
            board = chess.Board(fen + " 0 1")
            sq_arr, meta_arr = encode_board(board)
            squares[row] = sq_arr
            meta[row] = meta_arr
            moves[row] = encode_move(chess.Move.from_uci(move_text), board.turn)
            scores[row] = cp
            targets[row] = blend_target(cp, result)
            row += 1

    return (
        torch.from_numpy(squares),
        torch.from_numpy(meta),
        torch.from_numpy(moves),
        torch.from_numpy(scores),
        torch.from_numpy(targets),
    )


def learning_rate_at(step: int, total_steps: int) -> float:
    """Linear warmup followed by cosine decay down to MIN_LR_RATIO * LEARNING_RATE."""
    warmup_steps = max(1, int(total_steps * WARMUP_FRACTION))
    if step < warmup_steps:
        return LEARNING_RATE * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LEARNING_RATE * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)


def evaluate_split(
    network: ChessTransformer,
    squares: torch.Tensor,
    meta: torch.Tensor,
    moves: torch.Tensor,
    scores: torch.Tensor,
    use_bf16: bool,
) -> dict:
    """Measure policy loss, top-1 move accuracy, value loss, and centipawn error."""
    network.eval()
    total_policy_loss = 0.0
    total_value_loss = 0.0
    correct_moves = 0
    total_cp_error = 0.0
    close_positions = 0
    total = len(scores)

    with torch.no_grad():
        for start in range(0, total, BATCH_SIZE):
            sq_batch = squares[start : start + BATCH_SIZE].long()
            meta_batch = meta[start : start + BATCH_SIZE].float()
            move_batch = moves[start : start + BATCH_SIZE].long()
            cp_batch = scores[start : start + BATCH_SIZE]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                policy_logits, value_logit = network(sq_batch, meta_batch)

            policy_logits = policy_logits.float()
            value_logit = value_logit.float()
            target_win = torch.sigmoid(cp_batch / SCALE)

            total_policy_loss += F.cross_entropy(policy_logits, move_batch, reduction="sum").item()
            total_value_loss += F.binary_cross_entropy_with_logits(value_logit, target_win, reduction="sum").item()
            correct_moves += (policy_logits.argmax(dim=1) == move_batch).sum().item()

            close = cp_batch.abs() <= 400
            total_cp_error += (value_logit[close] * SCALE - cp_batch[close]).abs().sum().item()
            close_positions += close.sum().item()

    policy_loss = total_policy_loss / total
    value_loss = total_value_loss / total
    return {
        "policy_loss": policy_loss,
        "policy_acc": correct_moves / total,
        "value_loss": value_loss,
        "value_error_cp": total_cp_error / max(1, close_positions),
        "total_loss": policy_loss + VALUE_LOSS_WEIGHT * value_loss,
    }


def export_onnx(network: ChessTransformer, path: Path, report: dict) -> None:
    """Export the model as a single self-contained ONNX file alongside its JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    export_model = ChessTransformer(
        layers=len(network.blocks),
        dim=network.piece_emb.embedding_dim,
        heads=network.blocks[0].heads,
        ffn_dim=network.blocks[0].fc1.out_features,
    )
    state = {name: tensor.detach().cpu() for name, tensor in network.state_dict().items()}
    export_model.load_state_dict(state)
    export_model.eval()

    dummy_squares = torch.zeros((1, 64), dtype=torch.int64)
    dummy_meta = torch.zeros((1, META_FEATURES), dtype=torch.float32)
    program = torch.onnx.export(
        export_model,
        (dummy_squares, dummy_meta),
        input_names=["squares", "meta"],
        output_names=["policy_logits", "value_logit"],
        dynamo=True,
    )
    program.save(str(path))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Taboun1_4's Chess Transformer.")
    parser.add_argument(
        "--lichess",
        type=Path,
        default=REPO_ROOT / "data" / "training" / "datasets" / "policy_lichess_8m",
        help="Lichess policy+value dataset folder.",
    )
    parser.add_argument(
        "--selfplay",
        type=Path,
        default=REPO_ROOT / "data" / "training" / "datasets" / "policy_selfplay_2m",
        help="Self-play policy+value dataset folder.",
    )
    parser.add_argument("--out", type=Path, default=WEIGHTS_PATH, help="Where to write the ONNX model.")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"

    ensure_dataset(args.lichess)
    ensure_dataset(args.selfplay)
    print(f"Reading {args.lichess} and {args.selfplay}...", flush=True)
    lichess_train = read_policy_dataset(args.lichess / "train.parquet")
    selfplay_train = read_policy_dataset(args.selfplay / "train.parquet")
    train_sq, train_meta, train_moves, _, train_targets = concat_datasets([lichess_train, selfplay_train])

    val_lichess = read_policy_dataset(args.lichess / "val.parquet")
    val_selfplay = read_policy_dataset(args.selfplay / "val.parquet")

    print(
        f"{len(train_targets):,} training ({len(lichess_train[0]):,} Lichess + "
        f"{len(selfplay_train[0]):,} self-play), "
        f"{len(val_lichess[0]):,} Lichess val, {len(val_selfplay[0]):,} self-play val, on {device}",
        flush=True,
    )

    train_sq = train_sq.to(device)
    train_meta = train_meta.to(device)
    train_moves = train_moves.to(device)
    train_targets = train_targets.to(device)

    vl_sq, vl_meta, vl_moves, vl_scores, _ = (tensor.to(device) for tensor in val_lichess)
    vs_sq, vs_meta, vs_moves, vs_scores, _ = (tensor.to(device) for tensor in val_selfplay)

    network = ChessTransformer().to(device)
    param_count = sum(parameter.numel() for parameter in network.parameters())
    print(f"ChessTransformer: {LAYERS} layers, {DIM} dim, {HEADS} heads, {param_count:,} params", flush=True)

    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
    )
    steps_per_epoch = math.ceil(len(train_targets) / BATCH_SIZE)
    total_steps = args.epochs * steps_per_epoch

    best = None
    step = 0
    for epoch in range(1, args.epochs + 1):
        network.train()
        total_loss = 0.0
        order = torch.randperm(len(train_targets), device=device)

        for start in range(0, len(order), BATCH_SIZE):
            lr = learning_rate_at(step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            batch = order[start : start + BATCH_SIZE]
            sq_batch = train_sq[batch].long()
            meta_batch = train_meta[batch].float()
            move_batch = train_moves[batch].long()
            target_batch = train_targets[batch]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                policy_logits, value_logit = network(sq_batch, meta_batch)
                policy_loss = F.cross_entropy(policy_logits, move_batch)
                value_loss = F.binary_cross_entropy_with_logits(value_logit, target_batch)
                loss = policy_loss + VALUE_LOSS_WEIGHT * value_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), GRAD_CLIP)
            optimizer.step()

            total_loss += loss.item() * len(batch)
            step += 1

        train_loss = total_loss / len(train_targets)
        lichess_metrics = evaluate_split(network, vl_sq, vl_meta, vl_moves, vl_scores, use_bf16)
        selfplay_metrics = evaluate_split(network, vs_sq, vs_meta, vs_moves, vs_scores, use_bf16)
        combined_loss = 0.5 * (lichess_metrics["total_loss"] + selfplay_metrics["total_loss"])

        print(
            f"epoch {epoch:2d}/{args.epochs}  train {train_loss:.4f}  "
            f"lichess pol={lichess_metrics['policy_acc']*100:.1f}% val={lichess_metrics['value_error_cp']:.1f}cp "
            f"(tot {lichess_metrics['total_loss']:.4f})  "
            f"selfplay pol={selfplay_metrics['policy_acc']*100:.1f}% val={selfplay_metrics['value_error_cp']:.1f}cp "
            f"(tot {selfplay_metrics['total_loss']:.4f})",
            flush=True,
        )

        if best is None or combined_loss < best["combined_val_loss"]:
            best = {
                "epoch": epoch,
                "combined_val_loss": combined_loss,
                "lichess": lichess_metrics,
                "selfplay": selfplay_metrics,
            }
            report = {
                "lichess_dataset": str(args.lichess),
                "selfplay_dataset": str(args.selfplay),
                "train_positions": len(train_targets),
                "lichess_train_positions": len(lichess_train[0]),
                "selfplay_train_positions": len(selfplay_train[0]),
                "wdl_weight": WDL_WEIGHT,
                "layers": LAYERS,
                "dim": DIM,
                "heads": HEADS,
                "ffn_dim": FFN_DIM,
                "parameters": param_count,
                "epochs": args.epochs,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "value_loss_weight": VALUE_LOSS_WEIGHT,
                "seed": SEED,
                "git_commit": git_commit(),
                "best_epoch": epoch,
                "lichess_policy_acc": lichess_metrics["policy_acc"],
                "lichess_policy_loss": lichess_metrics["policy_loss"],
                "lichess_value_loss": lichess_metrics["value_loss"],
                "lichess_value_error_cp": lichess_metrics["value_error_cp"],
                "selfplay_policy_acc": selfplay_metrics["policy_acc"],
                "selfplay_policy_loss": selfplay_metrics["policy_loss"],
                "selfplay_value_loss": selfplay_metrics["value_loss"],
                "selfplay_value_error_cp": selfplay_metrics["value_error_cp"],
            }
            export_onnx(network, args.out, report)
            print(f"Saved improved ONNX model of epoch {epoch} to {args.out}", flush=True)


if __name__ == "__main__":
    main()
