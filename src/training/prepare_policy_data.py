"""Build policy + value training datasets for Taboun1_4's Chess Transformer.

Unlike the quiet-only NNUE datasets of 1.1-1.3, a policy + value network used
with MCTS must see tactical positions too (captures, checks and promotions).
This script supports two sources, written to separate dataset folders under
data/training/datasets/:

1. Lichess (--source lichess): streams Lichess/chess-position-evaluations and
   keeps (fen, move, cp) for valid positions with depth >= 20, no forced mate,
   score within MAX_CP, a legal best move, and balanced game phases.
2. Self-play (--source selfplay): plays fast Stockfish games from random 8-ply
   openings and keeps (fen, move, cp, result) for every non-mate position
   within MAX_CP so the Transformer also sees early material imbalances and
   real win/draw/loss outcomes.

    python -m src.training.prepare_policy_data --source lichess --name policy_lichess_8m --positions 8000000
    python -m src.training.prepare_policy_data --source selfplay --stockfish ~/.local/bin/stockfish --name policy_selfplay_2m --positions 2000000
"""

import argparse
import hashlib
import os
import random
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from src.training.prepare_data import (
    DATASETS_DIR,
    MAX_CP,
    PHASE_SHARES,
    SOURCE,
    VALIDATION_ONE_IN,
    best_line,
    phase_of,
    positions,
)
from src.training.selfplay import (
    DRAW_CP,
    DRAW_MIN_PLY,
    DRAW_PLIES,
    GAMES_PER_CHUNK,
    MAX_PLIES,
    NODES,
    RESIGN_CP,
    RESIGN_PLIES,
    SEED,
    outcome_for_white,
    random_opening,
)


def is_legal_uci(board: chess.Board, move_text: str) -> bool:
    """True when move_text parses to a legal move on board."""
    try:
        move = chess.Move.from_uci(move_text)
    except ValueError:
        return False
    return board.is_legal(move)


def play_policy_game(
    engine: chess.engine.SimpleEngine,
    rng: random.Random,
    nodes: int,
) -> list[tuple[str, str, int, float]]:
    """Play one Stockfish game from a random opening and return (fen, move, cp, result)."""
    board = random_opening(rng)
    limit = chess.engine.Limit(nodes=nodes)
    samples = []  # (short_fen, move_uci, cp_for_side_to_move, white_to_move)
    resign_streak = 0
    draw_streak = 0
    white_result = None

    while len(board.move_stack) < MAX_PLIES and not board.is_game_over(claim_draw=True):
        info = engine.analyse(board, limit)
        pv = info.get("pv")
        pov_score = info.get("score")
        if not pv or pov_score is None:
            break

        move = pv[0]
        cp = pov_score.pov(board.turn).score()

        if cp is not None:
            if abs(cp) <= MAX_CP:
                short_fen = " ".join(board.fen().split()[:4])
                samples.append((short_fen, move.uci(), cp, board.turn == chess.WHITE))

            if abs(cp) >= RESIGN_CP:
                resign_streak += 1
            else:
                resign_streak = 0
            if resign_streak >= RESIGN_PLIES:
                side_winning = cp > 0
                white_wins = side_winning if board.turn == chess.WHITE else not side_winning
                white_result = 1.0 if white_wins else 0.0
                break

            if len(board.move_stack) >= DRAW_MIN_PLY and abs(cp) <= DRAW_CP:
                draw_streak += 1
            else:
                draw_streak = 0
            if draw_streak >= DRAW_PLIES:
                white_result = 0.5
                break
        else:
            resign_streak = 0
            draw_streak = 0

        board.push(move)

    if white_result is None:
        white_result = outcome_for_white(board)

    labelled = []
    for short_fen, move_uci, cp, white_to_move in samples:
        result = white_result if white_to_move else 1.0 - white_result
        labelled.append((short_fen, move_uci, cp, result))
    return labelled


def play_policy_chunk(args: tuple[str, int, int, int]) -> list[tuple[str, str, int, float]]:
    """Worker entry point: play a batch of games with one Stockfish process."""
    stockfish_path, games, nodes, seed = args
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    rows = []
    try:
        for _ in range(games):
            rows.extend(play_policy_game(engine, rng, nodes))
    finally:
        engine.quit()
    return rows


def build_lichess(name: str, target_positions: int) -> None:
    """Stream Lichess evaluations and write (fen, move, cp) train/val Parquet files."""
    quotas = {phase: round(target_positions * share) for phase, share in PHASE_SHARES.items()}
    kept = {phase: 0 for phase in PHASE_SHARES}
    seen = set()
    train = {"fen": [], "move": [], "cp": []}
    val = {"fen": [], "move": [], "cp": []}

    print(f"Reading {SOURCE} until {sum(quotas.values()):,} policy+value positions are kept...", flush=True)
    stream = load_dataset(SOURCE, split="train", streaming=True)
    for count, (fen, group) in enumerate(positions(stream), start=1):
        if count % 200_000 == 0:
            print(f"{count:,} positions read, kept {kept}", flush=True)

        digest = hashlib.blake2b(fen.encode(), digest_size=8).digest()
        if digest in seen:
            continue

        line = best_line(fen, group)
        if line is None:
            continue
        cp, move = line
        if abs(cp) > MAX_CP:
            continue

        board = chess.Board(fen + " 0 1")
        if not board.is_valid():
            continue
        if not is_legal_uci(board, move):
            continue

        phase = phase_of(board)
        if kept[phase] >= quotas[phase]:
            continue
        seen.add(digest)
        kept[phase] += 1

        split = val if zlib.crc32(fen.encode()) % VALIDATION_ONE_IN == 0 else train
        split["fen"].append(fen)
        split["move"].append(move)
        split["cp"].append(cp)

        if kept == quotas:
            break

    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(train), out_dir / "train.parquet")
    pq.write_table(pa.table(val), out_dir / "val.parquet")
    print(f"Wrote {len(train['fen']):,} training and {len(val['fen']):,} validation positions to {out_dir}", flush=True)


def build_selfplay(
    name: str,
    target_positions: int,
    stockfish: Path,
    nodes: int,
    workers: int,
) -> None:
    """Generate Stockfish self-play (fen, move, cp, result) train/val Parquet files."""
    if not stockfish.is_file():
        raise FileNotFoundError(f"Stockfish not found at {stockfish}")

    seen = set()
    train = {"fen": [], "move": [], "cp": [], "result": []}
    val = {"fen": [], "move": [], "cp": [], "result": []}

    print(
        f"Generating {target_positions:,} self-play policy+value positions with "
        f"{workers} workers ({nodes} nodes/move)...",
        flush=True,
    )
    chunk_index = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(seen) < target_positions:
            batch_tasks = []
            for _ in range(workers):
                chunk_index += 1
                batch_tasks.append((str(stockfish), GAMES_PER_CHUNK, nodes, SEED + 10_000 + chunk_index))
            for chunk_rows in pool.map(play_policy_chunk, batch_tasks):
                for fen, move, cp, result in chunk_rows:
                    if len(seen) >= target_positions:
                        break
                    digest = hashlib.blake2b(fen.encode(), digest_size=8).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    split = val if zlib.crc32(fen.encode()) % VALIDATION_ONE_IN == 0 else train
                    split["fen"].append(fen)
                    split["move"].append(move)
                    split["cp"].append(cp)
                    split["result"].append(result)
            print(
                f"{len(seen):,}/{target_positions:,} positions kept "
                f"({chunk_index * GAMES_PER_CHUNK:,} games played)",
                flush=True,
            )

    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(train), out_dir / "train.parquet")
    pq.write_table(pa.table(val), out_dir / "val.parquet")
    print(f"Wrote {len(train['fen']):,} training and {len(val['fen']):,} validation positions to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build policy+value datasets for Taboun1_4.")
    parser.add_argument("--source", choices=("lichess", "selfplay"), required=True)
    parser.add_argument("--name", help="Folder name under data/training/datasets/.")
    parser.add_argument("--positions", type=int, help="Number of positions to keep.")
    parser.add_argument("--stockfish", type=Path, help="Path to Stockfish binary (required for selfplay).")
    parser.add_argument("--nodes", type=int, default=NODES, help="Stockfish node budget per move.")
    parser.add_argument("--workers", type=int, default=10, help="Parallel Stockfish processes.")
    args = parser.parse_args()

    if args.source == "lichess":
        name = args.name or "policy_lichess_8m"
        count = args.positions or 8_000_000
        build_lichess(name, count)
        # Leaving the streaming dataset early keeps background reader threads alive.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    else:
        if args.stockfish is None:
            raise ValueError("--stockfish is required when --source selfplay")
        name = args.name or "policy_selfplay_2m"
        count = args.positions or 2_000_000
        build_selfplay(name, count, args.stockfish, args.nodes, args.workers)


if __name__ == "__main__":
    main()
