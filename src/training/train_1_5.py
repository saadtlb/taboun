"""Train Taboun1_5's BT4-lite Chess Transformer and export FP32 + QInt8 ONNX.

Reads the multi-PV, WDL and Moves-Left datasets (bt4_lichess_16m and
bt4_selfplay_4m) and trains a 10-layer BT4-lite Chess Transformer:

    64 square tokens (piece + square + 13 global castling/ep/50-move flags)
        -> 10 x Bt4Block (256 dim, 8 heads, 384 SwiGLU FFN, RMSNorm, Smolgen)
        -> Policy head: query @ key.T over 64x64 squares + underpromotions (4,168)
        -> WDL head: per-square 32-dim -> flatten -> 128 -> 3 (loss, draw, win)
        -> Moves-Left head: per-square 8-dim -> flatten -> 64 -> 1 (plies / 100)

Training uses bfloat16 mixed precision, torch.compile with fused AdamW
(measured 2.12x faster on RTX 3060: 5,435 vs 2,563 pos/s), and horizontal
left-right board mirroring on positions without castling rights.

After each improved validation epoch, the best model is exported to FP32 ONNX
and quantized to QInt8 per-channel ONNX (measured 1.87x faster and 3x smaller
on one CPU thread) at data/weights/taboun1_5/taboun1_5.onnx.

    python -m src.training.train_1_5
"""

import argparse
import json
import math
import os
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from src.evaluation.bt4_evaluation_function import (
    META_FEATURES,
    SQUARE_TOKENS,
    WEIGHTS_PATH,
    encode_board,
    encode_move,
)
from src.training.prepare_bt4_data import MAX_POLICY_MOVES
from src.training.train_1_1 import REPO_ROOT, ensure_dataset, git_commit
from src.training.train_1_2 import READ_BATCH, SEED
from src.training.train_1_4 import build_underpromo_tables

LAYERS = 10
DIM = 256
HEADS = 8
FFN_DIM = 384
SMOL_SQ = 16
SMOL_HID = 128
SMOL_GEN = 64
POLICY_DIM = 64
VALUE_SQ_DIM = 32
VALUE_HIDDEN = 128
MLH_SQ_DIM = 8
MLH_HIDDEN = 64

BATCH_SIZE = 1024
LEARNING_RATE = 8e-4
MIN_LR_RATIO = 0.01
WARMUP_FRACTION = 0.03
WEIGHT_DECAY = 1e-4
WDL_LOSS_WEIGHT = 1.5
MLH_LOSS_WEIGHT = 0.5
GRAD_CLIP = 1.0


def build_mirror_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup tables for left-right (a<->h) mirroring of squares and policy move indices."""
    squares = [square ^ 7 for square in range(64)]
    moves = []
    for index in range(4096):
        from_sq = index // 64
        to_sq = index % 64
        moves.append((from_sq ^ 7) * 64 + (to_sq ^ 7))
    for offset in range(72):
        slot = offset // 3
        kind = offset % 3
        from_file = slot // 3
        direction = slot % 3
        mirrored_file = 7 - from_file
        mirrored_direction = 2 - direction
        moves.append(4096 + (mirrored_file * 3 + mirrored_direction) * 3 + kind)
    return torch.tensor(squares, dtype=torch.long), torch.tensor(moves, dtype=torch.long)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class Bt4Block(nn.Module):
    """Pre-RMSNorm attention block with dynamic Smolgen bias and SwiGLU feed-forward."""

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn_dim: int,
        smol_sq: int = SMOL_SQ,
        smol_hid: int = SMOL_HID,
        smol_gen: int = SMOL_GEN,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.smol_gen = smol_gen

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.static_bias = nn.Parameter(torch.zeros(1, heads, 64, 64))

        # Smolgen: compress the board state into a per-head dynamic 64x64 attention bias.
        self.smol_compress = nn.Linear(dim, smol_sq, bias=False)
        self.smol_fc1 = nn.Linear(64 * smol_sq, smol_hid)
        self.smol_norm1 = RMSNorm(smol_hid)
        self.smol_fc2 = nn.Linear(smol_hid, heads * smol_gen)
        self.smol_norm2 = RMSNorm(heads * smol_gen)

        self.norm2 = RMSNorm(dim)
        self.gate_up = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, smol_out: nn.Linear, use_sdpa: bool = True) -> torch.Tensor:
        batch_size, tokens, width = x.shape
        hidden = self.norm1(x)

        smol = self.smol_compress(hidden).reshape(batch_size, -1)
        smol = F.silu(self.smol_norm1(self.smol_fc1(smol)))
        smol = F.silu(self.smol_norm2(self.smol_fc2(smol))).reshape(batch_size, self.heads, self.smol_gen)
        bias = self.static_bias + smol_out(smol).reshape(batch_size, self.heads, 64, 64)

        qkv = self.qkv(hidden).reshape(batch_size, tokens, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if use_sdpa:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + bias
            attn = torch.matmul(F.softmax(scores, dim=-1), v)
        x = x + self.proj(attn.transpose(1, 2).reshape(batch_size, tokens, width))

        gate, up = self.gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Bt4ChessTransformer(nn.Module):
    """BT4-lite Chess Transformer outputting policy logits, WDL logits and moves left."""

    def __init__(
        self,
        layers: int = LAYERS,
        dim: int = DIM,
        heads: int = HEADS,
        ffn_dim: int = FFN_DIM,
        smol_sq: int = SMOL_SQ,
        smol_hid: int = SMOL_HID,
        smol_gen: int = SMOL_GEN,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.use_sdpa = use_sdpa
        self.smol_sq = smol_sq
        self.smol_hid = smol_hid
        self.smol_gen = smol_gen

        self.piece_emb = nn.Embedding(SQUARE_TOKENS, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        self.meta_proj = nn.Linear(META_FEATURES, dim)
        self.smol_out = nn.Linear(smol_gen, 4096, bias=False)
        self.blocks = nn.ModuleList(
            [Bt4Block(dim, heads, ffn_dim, smol_sq, smol_hid, smol_gen) for _ in range(layers)]
        )
        self.norm = RMSNorm(dim)

        self.pol_q = nn.Linear(dim, POLICY_DIM, bias=False)
        self.pol_k = nn.Linear(dim, POLICY_DIM, bias=False)
        self.promo_head = nn.Linear(dim, 3)

        self.val_sq = nn.Linear(dim, VALUE_SQ_DIM)
        self.val_fc1 = nn.Linear(64 * VALUE_SQ_DIM, VALUE_HIDDEN)
        self.val_fc2 = nn.Linear(VALUE_HIDDEN, 3)

        self.mlh_sq = nn.Linear(dim, MLH_SQ_DIM)
        self.mlh_fc1 = nn.Linear(64 * MLH_SQ_DIM, MLH_HIDDEN)
        self.mlh_fc2 = nn.Linear(MLH_HIDDEN, 1)

        base_idx, bonus_idx, valid_bias = build_underpromo_tables()
        self.register_buffer("underpromo_base", base_idx)
        self.register_buffer("underpromo_bonus", bonus_idx)
        self.register_buffer("underpromo_bias", valid_bias)

    def forward(
        self,
        squares: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = squares.shape[0]
        x = self.piece_emb(squares) + self.pos_emb + self.meta_proj(meta).unsqueeze(1)
        for block in self.blocks:
            x = block(x, self.smol_out, self.use_sdpa)
        x = self.norm(x)

        q = self.pol_q(x)
        k = self.pol_k(x)
        base = torch.matmul(q, k.transpose(-2, -1)).reshape(batch_size, 4096) * (POLICY_DIM**-0.5)
        promo = self.promo_head(x[:, 56:64, :]).reshape(batch_size, 24)
        underpromo = base[:, self.underpromo_base] + promo[:, self.underpromo_bonus] + self.underpromo_bias
        policy_logits = torch.cat((base, underpromo), dim=1)

        val_features = F.silu(self.val_sq(x)).reshape(batch_size, 64 * VALUE_SQ_DIM)
        wdl_logits = self.val_fc2(F.silu(self.val_fc1(val_features)))

        mlh_features = F.silu(self.mlh_sq(x)).reshape(batch_size, 64 * MLH_SQ_DIM)
        moves_left = F.softplus(self.mlh_fc2(F.silu(self.mlh_fc1(mlh_features))).squeeze(-1))
        return policy_logits, wdl_logits, moves_left


def read_bt4_dataset(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read a Parquet split into compact (squares, meta, moves, probs, wdl, plies_left, cp) tensors."""
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows

    squares = np.empty((total, 64), dtype=np.uint8)
    meta = np.empty((total, META_FEATURES), dtype=np.uint8)
    moves = np.zeros((total, MAX_POLICY_MOVES), dtype=np.int16)
    probs = np.zeros((total, MAX_POLICY_MOVES), dtype=np.uint8)
    wdl = np.empty((total, 3), dtype=np.uint8)
    plies_left = np.empty(total, dtype=np.int16)
    cps = np.empty(total, dtype=np.int16)

    row = 0
    for batch in parquet.iter_batches(batch_size=READ_BATCH):
        fens = batch.column("fen").to_pylist()
        halfmoves = batch.column("halfmove").to_pylist()
        move_lists = batch.column("moves").to_pylist()
        prob_lists = batch.column("probs").to_pylist()
        wdl_l = batch.column("wdl_l").to_pylist()
        wdl_d = batch.column("wdl_d").to_pylist()
        wdl_w = batch.column("wdl_w").to_pylist()
        cp_col = batch.column("cp").to_pylist()
        plies_col = batch.column("plies_left").to_pylist()

        for fen, hm, mv_text, pr_text, wl, wd, ww, cp, pl in zip(
            fens, halfmoves, move_lists, prob_lists, wdl_l, wdl_d, wdl_w, cp_col, plies_col
        ):
            board = chess.Board(f"{fen} {hm} 1")
            sq_arr, meta_arr = encode_board(board)
            squares[row] = sq_arr
            meta[row] = meta_arr

            turn = board.turn
            for slot, (uci, prob_str) in enumerate(zip(mv_text.split(), pr_text.split())):
                if slot >= MAX_POLICY_MOVES:
                    break
                moves[row, slot] = encode_move(chess.Move.from_uci(uci), turn)
                probs[row, slot] = round(float(prob_str) * 255.0)

            wdl[row, 0] = round(wl * 255.0)
            wdl[row, 1] = round(wd * 255.0)
            wdl[row, 2] = round(ww * 255.0)
            plies_left[row] = pl
            cps[row] = cp
            row += 1

    return (
        torch.from_numpy(squares),
        torch.from_numpy(meta),
        torch.from_numpy(moves),
        torch.from_numpy(probs),
        torch.from_numpy(wdl),
        torch.from_numpy(plies_left),
        torch.from_numpy(cps),
    )


def apply_horizontal_mirror(
    squares: torch.Tensor,
    meta: torch.Tensor,
    moves: torch.Tensor,
    mirror_squares: torch.Tensor,
    mirror_moves: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly flip 50% of castling-free positions left-to-right on GPU."""
    no_castling = meta[:, :4].sum(dim=1) == 0
    flip = no_castling & (torch.rand(len(squares), device=squares.device) < 0.5)
    if not flip.any():
        return squares, meta, moves

    squares = squares.clone()
    meta = meta.clone()
    moves = moves.clone()
    squares[flip] = squares[flip][:, mirror_squares]
    meta[flip, 4:12] = torch.flip(meta[flip, 4:12], dims=[1])
    moves[flip] = mirror_moves[moves[flip]]
    return squares, meta, moves


def normalize_uint8_probs(raw: torch.Tensor) -> torch.Tensor:
    """Convert quantized 0..255 probability rows back to normalized float32 distributions."""
    values = raw.float()
    return values / values.sum(dim=1, keepdim=True).clamp(min=1.0)


def learning_rate_at(step: int, total_steps: int) -> float:
    """Linear warmup followed by cosine decay down to MIN_LR_RATIO * LEARNING_RATE."""
    warmup_steps = max(1, int(total_steps * WARMUP_FRACTION))
    if step < warmup_steps:
        return LEARNING_RATE * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LEARNING_RATE * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)


def evaluate_split(
    network: nn.Module,
    squares: torch.Tensor,
    meta: torch.Tensor,
    moves: torch.Tensor,
    probs: torch.Tensor,
    wdl: torch.Tensor,
    plies_left: torch.Tensor,
    use_bf16: bool,
) -> dict:
    """Measure soft policy loss, top-1 accuracy, WDL loss, expected-score MAE and MLH MAE."""
    network.eval()
    total_policy_loss = 0.0
    total_wdl_loss = 0.0
    total_mlh_loss = 0.0
    total_mlh_abs = 0.0
    mlh_count = 0
    correct_top1 = 0
    total_q_abs = 0.0
    total = len(squares)

    with torch.no_grad():
        for start in range(0, total, BATCH_SIZE):
            sq_b = squares[start : start + BATCH_SIZE].long()
            meta_b = meta[start : start + BATCH_SIZE].float()
            meta_b[:, 12] *= 0.01
            mv_b = moves[start : start + BATCH_SIZE].long()
            pr_b = normalize_uint8_probs(probs[start : start + BATCH_SIZE])
            wdl_b = normalize_uint8_probs(wdl[start : start + BATCH_SIZE])
            pl_b = plies_left[start : start + BATCH_SIZE]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                policy_logits, wdl_logits, pred_mlh = network(sq_b, meta_b)

            policy_logits = policy_logits.float()
            wdl_logits = wdl_logits.float()
            pred_mlh = pred_mlh.float()

            log_pol = F.log_softmax(policy_logits, dim=1)
            total_policy_loss += -(pr_b * log_pol.gather(1, mv_b)).sum().item()
            correct_top1 += (policy_logits.argmax(dim=1) == mv_b[:, 0]).sum().item()

            log_wdl = F.log_softmax(wdl_logits, dim=1)
            total_wdl_loss += -(wdl_b * log_wdl).sum().item()
            pred_wdl = log_wdl.exp()
            pred_q = pred_wdl[:, 2] - pred_wdl[:, 0]
            true_q = wdl_b[:, 2] - wdl_b[:, 0]
            total_q_abs += (pred_q - true_q).abs().sum().item()

            has_mlh = pl_b >= 0
            if has_mlh.any():
                target_mlh = pl_b[has_mlh].float() * 0.01
                total_mlh_loss += F.huber_loss(pred_mlh[has_mlh], target_mlh, delta=0.2, reduction="sum").item()
                total_mlh_abs += (pred_mlh[has_mlh] * 100.0 - pl_b[has_mlh].float()).abs().sum().item()
                mlh_count += int(has_mlh.sum().item())

    policy_loss = total_policy_loss / total
    wdl_loss = total_wdl_loss / total
    mlh_loss = total_mlh_loss / max(1, mlh_count)
    return {
        "policy_loss": policy_loss,
        "policy_acc": correct_top1 / total,
        "wdl_loss": wdl_loss,
        "q_mae": total_q_abs / total,
        "mlh_loss": mlh_loss,
        "mlh_mae_plies": total_mlh_abs / max(1, mlh_count),
        "total_loss": policy_loss + WDL_LOSS_WEIGHT * wdl_loss + MLH_LOSS_WEIGHT * mlh_loss,
    }


def export_onnx(
    network: Bt4ChessTransformer,
    path: Path,
    report: dict,
    quantize: bool = False,
) -> None:
    """Export to a self-contained ONNX file (FP32, or QInt8 per-channel when quantize=True)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    export_model = Bt4ChessTransformer(
        layers=len(network.blocks),
        dim=network.piece_emb.embedding_dim,
        heads=network.blocks[0].heads,
        ffn_dim=network.blocks[0].down.in_features,
        smol_sq=network.smol_sq,
        smol_hid=network.smol_hid,
        smol_gen=network.smol_gen,
        use_sdpa=False,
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
        output_names=["policy_logits", "wdl_logits", "moves_left"],
        dynamo=True,
    )

    if quantize:
        fp32_path = path.with_name(path.stem + "_fp32.onnx")
        program.save(str(fp32_path))
        quantize_dynamic(
            str(fp32_path),
            str(path),
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
    else:
        program.save(str(path))

    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Taboun1_5's BT4-lite Chess Transformer.")
    parser.add_argument(
        "--lichess",
        type=Path,
        default=REPO_ROOT / "data" / "training" / "datasets" / "bt4_lichess_16m",
        help="Lichess BT4 dataset folder.",
    )
    parser.add_argument(
        "--selfplay",
        type=Path,
        default=REPO_ROOT / "data" / "training" / "datasets" / "bt4_selfplay_4m",
        help="Self-play + arena BT4 dataset folder.",
    )
    parser.add_argument("--out", type=Path, default=WEIGHTS_PATH, help="Where to write the quantized ONNX model.")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"

    ensure_dataset(args.lichess)
    ensure_dataset(args.selfplay)
    print(f"Reading {args.lichess} and {args.selfplay}...", flush=True)
    lichess_train = read_bt4_dataset(args.lichess / "train.parquet")
    selfplay_train = read_bt4_dataset(args.selfplay / "train.parquet")
    train_sq, train_meta, train_mv, train_pr, train_wdl, train_pl, _ = [
        torch.cat((lichess_train[i], selfplay_train[i]), dim=0) for i in range(7)
    ]

    val_lichess = read_bt4_dataset(args.lichess / "val.parquet")
    val_selfplay = read_bt4_dataset(args.selfplay / "val.parquet")

    print(
        f"{len(train_sq):,} training ({len(lichess_train[0]):,} Lichess + "
        f"{len(selfplay_train[0]):,} self-play/arena), "
        f"{len(val_lichess[0]):,} Lichess val, {len(val_selfplay[0]):,} self-play val, on {device}",
        flush=True,
    )

    train_sq = train_sq.to(device)
    train_meta = train_meta.to(device)
    train_mv = train_mv.to(device)
    train_pr = train_pr.to(device)
    train_wdl = train_wdl.to(device)
    train_pl = train_pl.to(device)

    vl = [tensor.to(device) for tensor in val_lichess[:6]]
    vs = [tensor.to(device) for tensor in val_selfplay[:6]]
    mirror_squares, mirror_moves = build_mirror_tables()
    mirror_squares = mirror_squares.to(device)
    mirror_moves = mirror_moves.to(device)

    base_network = Bt4ChessTransformer().to(device)
    param_count = sum(parameter.numel() for parameter in base_network.parameters())
    print(
        f"Bt4ChessTransformer: {LAYERS}L x {DIM}D x {HEADS}H, FFN={FFN_DIM}, "
        f"Smolgen({SMOL_SQ},{SMOL_HID},{SMOL_GEN}), {param_count:,} params",
        flush=True,
    )

    # Measured 2.12x faster on RTX 3060 (5,435 vs 2,563 pos/s) with torch.compile + fused AdamW.
    network = torch.compile(base_network) if device == "cuda" else base_network
    optimizer = torch.optim.AdamW(
        base_network.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
        fused=(device == "cuda"),
    )

    steps_per_epoch = len(train_sq) // BATCH_SIZE
    total_steps = max(1, args.epochs * steps_per_epoch)

    best = None
    step = 0
    for epoch in range(1, args.epochs + 1):
        network.train()
        total_loss = 0.0
        seen_samples = 0
        order = torch.randperm(len(train_sq), device=device)

        # Keep every compiled training batch at fixed BATCH_SIZE to avoid Inductor recompilation.
        for start in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
            lr = learning_rate_at(step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            batch = order[start : start + BATCH_SIZE]
            sq_b = train_sq[batch].long()
            meta_u8 = train_meta[batch]
            mv_b = train_mv[batch].long()
            sq_b, meta_u8, mv_b = apply_horizontal_mirror(sq_b, meta_u8, mv_b, mirror_squares, mirror_moves)

            meta_b = meta_u8.float()
            meta_b[:, 12] *= 0.01
            pr_b = normalize_uint8_probs(train_pr[batch])
            wdl_b = normalize_uint8_probs(train_wdl[batch])
            pl_b = train_pl[batch]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                policy_logits, wdl_logits, pred_mlh = network(sq_b, meta_b)
                policy_loss = -(pr_b * F.log_softmax(policy_logits, dim=1).gather(1, mv_b)).sum(dim=1).mean()
                wdl_loss = -(wdl_b * F.log_softmax(wdl_logits, dim=1)).sum(dim=1).mean()
                has_mlh = pl_b >= 0
                if has_mlh.any():
                    mlh_loss = F.huber_loss(pred_mlh[has_mlh], pl_b[has_mlh].float() * 0.01, delta=0.2)
                else:
                    mlh_loss = pred_mlh.sum() * 0.0
                loss = policy_loss + WDL_LOSS_WEIGHT * wdl_loss + MLH_LOSS_WEIGHT * mlh_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_network.parameters(), GRAD_CLIP)
            optimizer.step()

            total_loss += loss.item() * len(batch)
            seen_samples += len(batch)
            step += 1

        train_loss = total_loss / max(1, seen_samples)
        lichess_metrics = evaluate_split(base_network, *vl, use_bf16)
        selfplay_metrics = evaluate_split(base_network, *vs, use_bf16)
        combined_loss = 0.5 * (lichess_metrics["total_loss"] + selfplay_metrics["total_loss"])

        print(
            f"epoch {epoch:2d}/{args.epochs}  train {train_loss:.4f}  "
            f"lichess pol={lichess_metrics['policy_acc']*100:.1f}% q_mae={lichess_metrics['q_mae']:.4f} "
            f"(tot {lichess_metrics['total_loss']:.4f})  "
            f"selfplay pol={selfplay_metrics['policy_acc']*100:.1f}% q_mae={selfplay_metrics['q_mae']:.4f} "
            f"mlh={selfplay_metrics['mlh_mae_plies']:.1f}p (tot {selfplay_metrics['total_loss']:.4f})",
            flush=True,
        )

        if best is None or combined_loss < best["combined_val_loss"]:
            best = {"epoch": epoch, "combined_val_loss": combined_loss}
            report = {
                "lichess_dataset": str(args.lichess),
                "selfplay_dataset": str(args.selfplay),
                "train_positions": len(train_sq),
                "lichess_train_positions": len(lichess_train[0]),
                "selfplay_train_positions": len(selfplay_train[0]),
                "layers": LAYERS,
                "dim": DIM,
                "heads": HEADS,
                "ffn_dim": FFN_DIM,
                "smol_sq": SMOL_SQ,
                "smol_hid": SMOL_HID,
                "smol_gen": SMOL_GEN,
                "parameters": param_count,
                "epochs": args.epochs,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "wdl_loss_weight": WDL_LOSS_WEIGHT,
                "mlh_loss_weight": MLH_LOSS_WEIGHT,
                "quantization": "QInt8 per_channel",
                "seed": SEED,
                "git_commit": git_commit(),
                "best_epoch": epoch,
                "lichess_policy_acc": lichess_metrics["policy_acc"],
                "lichess_policy_loss": lichess_metrics["policy_loss"],
                "lichess_wdl_loss": lichess_metrics["wdl_loss"],
                "lichess_q_mae": lichess_metrics["q_mae"],
                "selfplay_policy_acc": selfplay_metrics["policy_acc"],
                "selfplay_policy_loss": selfplay_metrics["policy_loss"],
                "selfplay_wdl_loss": selfplay_metrics["wdl_loss"],
                "selfplay_q_mae": selfplay_metrics["q_mae"],
                "selfplay_mlh_mae_plies": selfplay_metrics["mlh_mae_plies"],
            }
            export_onnx(base_network, args.out, report, quantize=True)
            print(f"Saved improved FP32 + QInt8 ONNX models of epoch {epoch} to {args.out}", flush=True)


if __name__ == "__main__":
    main()
