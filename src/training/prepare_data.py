"""Stream, filter, deduplicate and balance Lichess evaluations into Parquet.

Reads ``Lichess/chess-position-evaluations`` in streaming mode (no full
download required), collapses consecutive MultiPV rows per unique 4-field FEN
into the deepest best line, normalises scores to the side to move, balances
game phases and score magnitudes, splits deterministically into ``train``,
``val`` and ``test`` by FEN hash, and writes local Parquet files under
``data/training/datasets/<name>/``.

Example::

    python -m src.training.prepare_data \
        --name evals_quiet \
        --target-rows 2000000 \
        --min-depth 20 \
        --push-to-hub saadtaleb/taboun-data
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import chess

from src.evaluation.pesto_evaluation_function import game_phase
from src.nn.encoding import DEFAULT_WDL_SCALE, cp_to_wdl

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = REPO_ROOT / "data" / "training" / "datasets"
DEFAULT_SOURCE = "Lichess/chess-position-evaluations"
DEFAULT_HUB_REPO = "saadtaleb/taboun-data"

# Default phase mix: 20% opening, 50% middlegame, 30% endgame.
PHASE_SHARES = {
    "opening": 0.20,
    "middlegame": 0.50,
    "endgame": 0.30,
}


def fen_key(fen: str) -> str:
    """Canonical 4-field FEN used for deduplication and deterministic splitting."""
    return " ".join(fen.strip().split()[:4])


def fen_digest(key: str) -> bytes:
    """64-bit stable digest of a 4-field FEN."""
    return hashlib.blake2b(key.encode("ascii"), digest_size=8).digest()


def split_for_fen(key: str, *, val_ratio: float = 0.025, test_ratio: float = 0.025) -> str:
    """Assign a FEN deterministically to ``train``, ``val`` or ``test``."""
    bucket = int.from_bytes(fen_digest(key), "big") / float(1 << 64)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def phase_bucket(phase: int) -> str:
    """Bucket PeSTO phase (0..24) into opening, middlegame or endgame."""
    if phase >= 18:
        return "opening"
    if phase >= 7:
        return "middlegame"
    return "endgame"


def is_quiet_position(board: chess.Board, best_move_uci: str) -> bool:
    """True when the side to move is not in check and ``best_move`` is quiet."""
    if board.is_check():
        return False
    if not best_move_uci:
        return True
    try:
        move = chess.Move.from_uci(best_move_uci)
    except ValueError:
        return False
    if move not in board.legal_moves:
        return False
    if move.promotion is not None:
        return False
    return not board.is_capture(move)


def collapse_fen_group(
    key: str,
    rows: list[dict[str, Any]],
    *,
    min_depth: int = 20,
    max_cp: int = 1500,
    quiet_only: bool = True,
    wdl_scale: float = DEFAULT_WDL_SCALE,
) -> dict[str, Any] | None:
    """Collapse all Stockfish rows for one FEN into a single clean training example.

    Lichess stores ``cp`` from White's point of view and may include multiple
    depths / MultiPV lines per FEN. We keep only the highest depth available,
    convert every ``cp`` to side-to-move perspective, and pick the best line
    (highest ``cp_stm``). When multiple lines exist at that depth, we also
    record ``sharpness = pv1_cp_stm - pv2_cp_stm``.
    """
    parts = key.split()
    if len(parts) < 4 or parts[1] not in ("w", "b"):
        return None
    white_to_move = parts[1] == "w"

    valid: list[tuple[int, int, str]] = []
    for row in rows:
        depth = row.get("depth")
        cp = row.get("cp")
        mate = row.get("mate")
        if depth is None or depth < min_depth:
            continue
        if mate is not None or cp is None:
            continue
        cp_stm = int(cp) if white_to_move else -int(cp)
        line = (row.get("line") or "").strip()
        first_move = line.split()[0] if line else ""
        valid.append((int(depth), cp_stm, first_move))

    if not valid:
        return None

    max_depth = max(item[0] for item in valid)
    at_max = [item for item in valid if item[0] == max_depth]
    at_max.sort(key=lambda item: item[1], reverse=True)

    _, best_cp_stm, best_move = at_max[0]
    if abs(best_cp_stm) > max_cp:
        return None

    sharpness = -1
    if len(at_max) >= 2:
        # Distinct first moves at the same depth give a MultiPV sharpness signal.
        for _, second_cp, second_move in at_max[1:]:
            if second_move != best_move:
                sharpness = max(0, best_cp_stm - second_cp)
                break

    try:
        board = chess.Board(f"{key} 0 1")
    except ValueError:
        return None
    if not board.is_valid():
        return None

    quiet = is_quiet_position(board, best_move)
    if quiet_only and not quiet:
        return None

    phase = game_phase(board)
    return {
        "fen": key,
        "cp_stm": best_cp_stm,
        "wdl": round(cp_to_wdl(best_cp_stm, scale=wdl_scale), 6),
        "best_move": best_move,
        "depth": max_depth,
        "phase": phase,
        "is_quiet": quiet,
        "sharpness": sharpness,
    }


def collect_curated_rows(
    stream: Iterable[dict[str, Any]],
    *,
    target_rows: int,
    min_depth: int = 20,
    max_cp: int = 1500,
    extreme_cp_threshold: int = 600,
    max_extreme_share: float = 0.20,
    quiet_only: bool = True,
    wdl_scale: float = DEFAULT_WDL_SCALE,
    progress_every: int = 100_000,
) -> dict[str, list[dict[str, Any]]]:
    """Stream raw Lichess rows and return balanced ``train`` / ``val`` / ``test`` lists."""
    phase_limits = {
        name: max(1, int(round(target_rows * share)))
        for name, share in PHASE_SHARES.items()
    }
    # Ensure bucket caps sum to at least target_rows.
    phase_limits["middlegame"] += max(0, target_rows - sum(phase_limits.values()))
    phase_counts = {name: 0 for name in PHASE_SHARES}

    extreme_limit = int(round(target_rows * max_extreme_share))
    extreme_count = 0

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen: set[bytes] = set()
    accepted = 0
    raw_seen = 0

    current_key: str | None = None
    group: list[dict[str, Any]] = []

    def flush_group(key: str, rows: list[dict[str, Any]]) -> bool:
        nonlocal accepted, extreme_count
        digest = fen_digest(key)
        if digest in seen:
            return False
        seen.add(digest)

        record = collapse_fen_group(
            key,
            rows,
            min_depth=min_depth,
            max_cp=max_cp,
            quiet_only=quiet_only,
            wdl_scale=wdl_scale,
        )
        if record is None:
            return False

        bucket = phase_bucket(record["phase"])
        if phase_counts[bucket] >= phase_limits[bucket]:
            return False

        is_extreme = abs(record["cp_stm"]) > extreme_cp_threshold
        if is_extreme and extreme_count >= extreme_limit:
            return False

        phase_counts[bucket] += 1
        if is_extreme:
            extreme_count += 1

        split = split_for_fen(key)
        splits[split].append(record)
        accepted += 1
        return True

    for row in stream:
        raw_seen += 1
        raw_fen = row.get("fen")
        if not raw_fen:
            continue
        key = fen_key(raw_fen)
        if current_key is None:
            current_key = key
            group = [row]
        elif key == current_key:
            group.append(row)
        else:
            flush_group(current_key, group)
            if accepted >= target_rows:
                current_key = None
                group = []
                break
            current_key = key
            group = [row]

        if progress_every and raw_seen % progress_every == 0:
            print(
                f"streamed={raw_seen:,} unique_fens={len(seen):,} "
                f"kept={accepted:,}/{target_rows:,} phases={phase_counts}",
                flush=True,
            )

    if current_key is not None and group and accepted < target_rows:
        flush_group(current_key, group)

    return splits


def write_parquet_splits(splits: dict[str, list[dict[str, Any]]], out_dir: Path) -> dict[str, Path]:
    """Write ``train.parquet``, ``val.parquet``, ``test.parquet`` into ``out_dir``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("fen", pa.string()),
            ("cp_stm", pa.int16()),
            ("wdl", pa.float32()),
            ("best_move", pa.string()),
            ("depth", pa.uint8()),
            ("phase", pa.uint8()),
            ("is_quiet", pa.bool_()),
            ("sharpness", pa.int16()),
        ]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split_name, rows in splits.items():
        path = out_dir / f"{split_name}.parquet"
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, path, compression="zstd")
        written[split_name] = path
    return written


def push_splits_to_hub(
    written: dict[str, Path],
    *,
    repo_id: str,
    config_name: str,
    metadata: dict[str, Any],
) -> None:
    """Upload curated Parquet splits to ``<repo_id>/<config_name>/`` on Hugging Face."""
    from huggingface_hub import HfApi

    api = HfApi()
    for split_name, path in written.items():
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{config_name}/{split_name}.parquet",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {config_name}/{split_name}.parquet ({metadata['counts'][split_name]} rows)",
        )
    api.upload_file(
        path_or_fileobj=json.dumps(metadata, indent=2).encode("utf-8"),
        path_in_repo=f"{config_name}/metadata.json",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload {config_name}/metadata.json",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a curated, balanced chess evaluation dataset from Lichess."
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Source HF dataset id.")
    parser.add_argument("--name", default="evals_quiet", help="Subset / folder name.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to data/training/datasets/<name>).")
    parser.add_argument("--target-rows", type=int, default=1_000_000, help="Total curated unique FENs to collect.")
    parser.add_argument("--min-depth", type=int, default=20, help="Minimum Stockfish depth.")
    parser.add_argument("--max-cp", type=int, default=1500, help="Maximum |cp| to include.")
    parser.add_argument("--include-tactical", action="store_true", help="Keep checks and capture/promotion positions too.")
    parser.add_argument("--skip-rows", type=int, default=0, help="Skip initial rows in the source stream.")
    parser.add_argument("--push-to-hub", default="", help=f"Optional HF dataset repo id (e.g. {DEFAULT_HUB_REPO}).")
    args = parser.parse_args(argv)

    from datasets import load_dataset

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / args.name)
    print(f"Streaming {args.source} -> target {args.target_rows:,} unique FENs...", flush=True)
    stream = load_dataset(args.source, split="train", streaming=True)
    if args.skip_rows > 0:
        stream = stream.skip(args.skip_rows)

    splits = collect_curated_rows(
        stream,
        target_rows=args.target_rows,
        min_depth=args.min_depth,
        max_cp=args.max_cp,
        quiet_only=not args.include_tactical,
    )
    written = write_parquet_splits(splits, out_dir)
    counts = {k: len(v) for k, v in splits.items()}
    metadata = {
        "source": args.source,
        "name": args.name,
        "min_depth": args.min_depth,
        "max_cp": args.max_cp,
        "quiet_only": not args.include_tactical,
        "wdl_scale": DEFAULT_WDL_SCALE,
        "counts": counts,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote splits to {out_dir}: {counts}", flush=True)

    if args.push_to_hub:
        print(f"Uploading {args.name} to {args.push_to_hub}...", flush=True)
        push_splits_to_hub(written, repo_id=args.push_to_hub, config_name=args.name, metadata=metadata)
        print("Upload complete.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
