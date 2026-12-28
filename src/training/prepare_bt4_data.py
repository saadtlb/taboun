"""Build multi-PV, WDL and Moves-Left datasets for Taboun1_5's BT4-lite Transformer.

Improves on 1.4's policy dataset in four ways:

1. Keeps forced mates: the policy learns exact mating nets, WDL receives
   (0, 0, 1) or (1, 0, 0), and moves-left receives the exact plies to mate.
2. Multi-PV soft policy targets: up to 4 candidate moves per position weighted
   by softmax over score differences (from Lichess multi-line entries and from
   Stockfish MultiPV=3 self-play).
3. True 3-class WDL targets plus exact remaining plies and 50-move clock on
   self-play and Taboun 1.4 arena games.
4. Chunked Parquet writing every 500,000 rows so 16M+ positions stay under 1 GB
   of RAM while building.

    python -m src.training.prepare_bt4_data --source lichess --name bt4_lichess_16m --positions 16000000
    python -m src.training.prepare_bt4_data --source selfplay --stockfish ~/.local/bin/stockfish \
        --pgn data/arena/runs/arena-20261226-1901/played.pgn --pgn-bot taboun1_4 \
        --name bt4_selfplay_4m --positions 3700000
"""

import argparse
import hashlib
import math
import os
import random
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from src.training.prepare_data import (
    DATASETS_DIR,
    MIN_DEPTH,
    SOURCE,
    VALIDATION_ONE_IN,
    positions,
)
from src.training.prepare_policy_data import is_legal_uci
from src.training.selfplay import (
    DRAW_CP,
    DRAW_MIN_PLY,
    DRAW_PLIES,
    MAX_PLIES,
    RANDOM_OPENING_PLIES,
    RESIGN_PLIES,
    SEED,
    outcome_for_white,
    random_opening,
)
from src.training.train_1_3 import WDL_WEIGHT

BT4_PHASE_SHARES = {"opening": 0.18, "middlegame": 0.50, "endgame": 0.32}
DRAW_OFFSET = 120.0
WDL_SCALE = 110.0
POLICY_TEMP = 0.08
MAX_POLICY_MOVES = 4
MATE_CP_SENTINEL = 3000
MAX_CP_CLAMP = 2500
MAX_PLIES_LEFT = 150
FLUSH_ROWS = 500_000

SELFPLAY_NODES = 6000
SELFPLAY_MULTIPV = 3
SELFPLAY_RESIGN_CP = 1500
PLAY_TO_MATE_RATE = 0.25  # let 25% of winning games finish by real checkmate
SELFPLAY_GAMES_PER_CHUNK = 50

PARQUET_SCHEMA = pa.schema(
    [
        ("fen", pa.string()),
        ("halfmove", pa.int16()),
        ("moves", pa.string()),
        ("probs", pa.string()),
        ("wdl_l", pa.float32()),
        ("wdl_d", pa.float32()),
        ("wdl_w", pa.float32()),
        ("cp", pa.int16()),
        ("plies_left", pa.int16()),
    ]
)


def wdl_from_cp(cp: float) -> tuple[float, float, float]:
    """Standard logistic (loss, draw, win) probabilities for a side-to-move centipawn score."""
    clamped = max(-MAX_CP_CLAMP, min(MAX_CP_CLAMP, cp))
    win = 1.0 / (1.0 + math.exp(-(clamped - DRAW_OFFSET) / WDL_SCALE))
    loss = 1.0 / (1.0 + math.exp(-(-clamped - DRAW_OFFSET) / WDL_SCALE))
    draw = max(0.0, 1.0 - win - loss)
    return loss, draw, win


def wdl_from_mate(mate: int) -> tuple[float, float, float]:
    """Exact (loss, draw, win) for a forced mate (positive means side to move mates)."""
    if mate > 0:
        return 0.0, 0.0, 1.0
    return 1.0, 0.0, 0.0


def score_value(cp: int | None, mate: int | None) -> float:
    """Scalar strength in [-1, +1] used to weight multi-PV moves against each other."""
    if mate is not None:
        dist = min(abs(mate), 50)
        return (1.0 - 0.001 * dist) if mate > 0 else (-1.0 + 0.001 * dist)
    assert cp is not None
    loss, _, win = wdl_from_cp(cp)
    return win - loss


def mate_plies(mate: int) -> int:
    """Exact remaining plies until checkmate from a side-to-move mate-in-N count."""
    plies = (2 * mate - 1) if mate > 0 else (2 * abs(mate))
    return min(MAX_PLIES_LEFT, max(1, plies))


def blend_wdl(eval_wdl: tuple[float, float, float], result: float) -> tuple[float, float, float]:
    """Blend evaluation WDL with real game outcome (0.0 loss, 0.5 draw, 1.0 win)."""
    if result > 0.75:
        outcome = (0.0, 0.0, 1.0)
    elif result < 0.25:
        outcome = (1.0, 0.0, 0.0)
    else:
        outcome = (0.0, 1.0, 0.0)
    keep = 1.0 - WDL_WEIGHT
    return (
        keep * eval_wdl[0] + WDL_WEIGHT * outcome[0],
        keep * eval_wdl[1] + WDL_WEIGHT * outcome[1],
        keep * eval_wdl[2] + WDL_WEIGHT * outcome[2],
    )


def soft_policy(candidates: list[tuple[str, float]]) -> tuple[str, str]:
    """Turn top candidate (uci, value) pairs into space-separated moves and probabilities."""
    ordered = sorted(candidates, key=lambda item: item[1], reverse=True)[:MAX_POLICY_MOVES]
    top_value = ordered[0][1]
    raw = [math.exp((value - top_value) / POLICY_TEMP) for _, value in ordered]
    total = sum(raw)
    moves = []
    probs = []
    for (uci, _), weight in zip(ordered, raw):
        prob = weight / total
        if prob >= 0.005 or not moves:
            moves.append(uci)
            probs.append(prob)
    norm = sum(probs)
    prob_text = " ".join(f"{prob / norm:.4f}" for prob in probs)
    return " ".join(moves), prob_text


def best_lines_bt4(
    board: chess.Board,
    group: list[dict],
) -> tuple[str, str, tuple[float, float, float], int, int] | None:
    """Extract (moves, probs, wdl, cp, plies_left) from the deepest Lichess lines."""
    white_to_move = board.turn == chess.WHITE
    entries = []
    for row in group:
        if row["depth"] < MIN_DEPTH:
            continue
        cp = row["cp"]
        mate = row.get("mate")
        if cp is None and (mate is None or mate == 0):
            continue
        line_text = row["line"] or ""
        first_move = line_text.split()[0] if line_text else ""
        if not is_legal_uci(board, first_move):
            continue
        side_cp = None if cp is None else (cp if white_to_move else -cp)
        side_mate = None if mate is None else (mate if white_to_move else -mate)
        entries.append((row["depth"], first_move, side_cp, side_mate))

    if not entries:
        return None

    deepest = max(depth for depth, _, _, _ in entries)
    best_per_move = {}
    for depth, move_uci, side_cp, side_mate in entries:
        if depth != deepest:
            continue
        val = score_value(side_cp, side_mate)
        prev = best_per_move.get(move_uci)
        if prev is None or val > prev[0]:
            best_per_move[move_uci] = (val, side_cp, side_mate)

    candidates = [(uci, info[0]) for uci, info in best_per_move.items()]
    moves_text, probs_text = soft_policy(candidates)

    best_uci = moves_text.split()[0]
    _, best_cp, best_mate = best_per_move[best_uci]
    if best_mate is not None:
        wdl = wdl_from_mate(best_mate)
        cp_out = MATE_CP_SENTINEL if best_mate > 0 else -MATE_CP_SENTINEL
        plies_left = mate_plies(best_mate)
    else:
        assert best_cp is not None
        wdl = wdl_from_cp(best_cp)
        cp_out = max(-MAX_CP_CLAMP, min(MAX_CP_CLAMP, best_cp))
        plies_left = -1

    return moves_text, probs_text, wdl, cp_out, plies_left


def analyse_multipv(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
    multipv: int,
) -> tuple[chess.Move, str, str, tuple[float, float, float], int, int | None] | None:
    """Analyse board with MultiPV and return (best_move, moves, probs, wdl, cp, mate)."""
    infos = engine.analyse(board, limit, multipv=multipv)
    if isinstance(infos, dict):
        infos = [infos]

    candidates = {}
    best_move = None
    best_val = -float("inf")
    best_cp = None
    best_mate = None

    for info in infos:
        pv = info.get("pv")
        pov_score = info.get("score")
        if not pv or pov_score is None:
            continue
        move = pv[0]
        if not board.is_legal(move):
            continue
        relative = pov_score.pov(board.turn)
        mate = relative.mate()
        cp = relative.score()
        if mate == 0:
            continue
        if cp is None and mate is None:
            continue
        val = score_value(cp, mate)
        uci = move.uci()
        if uci not in candidates or val > candidates[uci]:
            candidates[uci] = val
        if val > best_val:
            best_val = val
            best_move = move
            best_cp = cp
            best_mate = mate

    if best_move is None:
        return None

    moves_text, probs_text = soft_policy(list(candidates.items()))
    if best_mate is not None:
        wdl = wdl_from_mate(best_mate)
        cp_out = MATE_CP_SENTINEL if best_mate > 0 else -MATE_CP_SENTINEL
    else:
        assert best_cp is not None
        wdl = wdl_from_cp(best_cp)
        cp_out = max(-MAX_CP_CLAMP, min(MAX_CP_CLAMP, best_cp))

    return best_move, moves_text, probs_text, wdl, cp_out, best_mate


def play_bt4_game(
    engine: chess.engine.SimpleEngine,
    rng: random.Random,
    nodes: int,
) -> list[tuple]:
    """Play one Stockfish MultiPV game from a random opening and label every position."""
    board = random_opening(rng)
    limit = chess.engine.Limit(nodes=nodes)
    play_to_mate = rng.random() < PLAY_TO_MATE_RATE
    samples = []
    resign_streak = 0
    draw_streak = 0
    white_result = None

    while len(board.move_stack) < MAX_PLIES and not board.is_game_over(claim_draw=True):
        analysed = analyse_multipv(engine, board, limit, SELFPLAY_MULTIPV)
        if analysed is None:
            break
        move, moves_text, probs_text, eval_wdl, cp_out, mate = analysed

        short_fen = " ".join(board.fen().split()[:4])
        samples.append(
            (
                short_fen,
                min(board.halfmove_clock, 100),
                moves_text,
                probs_text,
                eval_wdl,
                cp_out,
                mate,
                len(board.move_stack),
                board.turn == chess.WHITE,
            )
        )

        if not play_to_mate:
            if mate is not None or abs(cp_out) >= SELFPLAY_RESIGN_CP:
                resign_streak += 1
            else:
                resign_streak = 0
            if resign_streak >= RESIGN_PLIES:
                side_winning = (mate > 0) if mate is not None else (cp_out > 0)
                white_wins = side_winning if board.turn == chess.WHITE else not side_winning
                white_result = 1.0 if white_wins else 0.0
                break

        if mate is None and len(board.move_stack) >= DRAW_MIN_PLY and abs(cp_out) <= DRAW_CP:
            draw_streak += 1
        else:
            draw_streak = 0
        if draw_streak >= DRAW_PLIES:
            white_result = 0.5
            break

        board.push(move)

    if white_result is None:
        white_result = outcome_for_white(board)
    final_ply = len(board.move_stack)

    rows = []
    for short_fen, halfmove, moves_text, probs_text, eval_wdl, cp_out, mate, ply, white_turn in samples:
        side_result = white_result if white_turn else 1.0 - white_result
        if mate is not None:
            wdl = eval_wdl
            plies_left = mate_plies(mate)
        else:
            wdl = blend_wdl(eval_wdl, side_result)
            plies_left = min(MAX_PLIES_LEFT, max(1, final_ply - ply))
        rows.append((short_fen, halfmove, moves_text, probs_text, wdl[0], wdl[1], wdl[2], cp_out, plies_left))
    return rows


def play_bt4_chunk(args: tuple[str, int, int, int]) -> list[tuple]:
    """Worker entry point: play a batch of MultiPV self-play games."""
    stockfish_path, games, nodes, seed = args
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    rows = []
    try:
        for _ in range(games):
            rows.extend(play_bt4_game(engine, rng, nodes))
    finally:
        engine.quit()
    return rows


def extract_arena_positions(pgn_path: Path, bot_name: str | None) -> list[tuple[str, int, float, int]]:
    """Extract (short_fen, halfmove, side_result, plies_left) from all plies of a PGN."""
    result_map = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}
    extracted = []
    with pgn_path.open(encoding="utf-8") as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            if bot_name and bot_name not in (white, black):
                continue
            white_result = result_map.get(game.headers.get("Result", ""))
            if white_result is None:
                continue
            mainline = list(game.mainline_moves())
            total_plies = len(mainline)
            board = game.board()
            for ply, move in enumerate(mainline):
                if ply >= RANDOM_OPENING_PLIES:
                    short_fen = " ".join(board.fen().split()[:4])
                    side_result = white_result if board.turn == chess.WHITE else 1.0 - white_result
                    plies_left = min(MAX_PLIES_LEFT, max(1, total_plies - ply))
                    extracted.append((short_fen, min(board.halfmove_clock, 100), side_result, plies_left))
                board.push(move)
    return extracted


def score_arena_chunk(args: tuple[str, list[tuple], int]) -> list[tuple]:
    """Worker entry point: annotate arena FENs with Stockfish MultiPV=3."""
    stockfish_path, items, nodes = args
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    limit = chess.engine.Limit(nodes=nodes)
    rows = []
    try:
        for short_fen, halfmove, result, game_plies_left in items:
            board = chess.Board(f"{short_fen} {halfmove} 1")
            analysed = analyse_multipv(engine, board, limit, SELFPLAY_MULTIPV)
            if analysed is None:
                continue
            _, moves_text, probs_text, eval_wdl, cp_out, mate = analysed
            if mate is not None:
                wdl = eval_wdl
                plies_left = mate_plies(mate)
            else:
                wdl = blend_wdl(eval_wdl, result)
                plies_left = game_plies_left
            rows.append((short_fen, halfmove, moves_text, probs_text, wdl[0], wdl[1], wdl[2], cp_out, plies_left))
    finally:
        engine.quit()
    return rows


def empty_buffer() -> dict[str, list]:
    return {field.name: [] for field in PARQUET_SCHEMA}


def append_row(buffer: dict[str, list], row: tuple) -> None:
    buffer["fen"].append(row[0])
    buffer["halfmove"].append(row[1])
    buffer["moves"].append(row[2])
    buffer["probs"].append(row[3])
    buffer["wdl_l"].append(row[4])
    buffer["wdl_d"].append(row[5])
    buffer["wdl_w"].append(row[6])
    buffer["cp"].append(row[7])
    buffer["plies_left"].append(row[8])


def flush_buffer(writer: pq.ParquetWriter, buffer: dict[str, list]) -> int:
    count = len(buffer["fen"])
    if count == 0:
        return 0
    writer.write_table(pa.table(buffer, schema=PARQUET_SCHEMA))
    for values in buffer.values():
        values.clear()
    return count


def phase_of_fen(fen: str) -> str:
    """Fast phase classification straight from the piece-placement field of a FEN.

    Measured 100x faster than constructing chess.Board when resuming 7M+ rows.
    """
    placement = fen.split()[0]
    phase = 0
    for char in placement:
        if char in ("Q", "q"):
            phase += 4
        elif char in ("R", "r"):
            phase += 2
        elif char in ("B", "b", "N", "n"):
            phase += 1
    if phase >= 18:
        return "opening"
    if phase >= 7:
        return "middlegame"
    return "endgame"


def copy_existing_split(
    source_path: Path,
    writer: pq.ParquetWriter,
    seen: set,
    kept: dict[str, int],
) -> int:
    """Copy an already-written Parquet split into writer while restoring seen and kept."""
    parquet = pq.ParquetFile(source_path)
    total = 0
    for group_index in range(parquet.num_row_groups):
        table = parquet.read_row_group(group_index)
        writer.write_table(table)
        fens = table.column("fen").to_pylist()
        for fen in fens:
            seen.add(hashlib.blake2b(fen.encode(), digest_size=8).digest())
            kept[phase_of_fen(fen)] += 1
        total += len(fens)
    return total


def build_lichess(name: str, target_positions: int, resume: bool = False) -> None:
    """Stream Lichess evaluations and write chunked train/val Parquet files."""
    quotas = {phase: round(target_positions * share) for phase, share in BT4_PHASE_SHARES.items()}
    kept = {phase: 0 for phase in BT4_PHASE_SHARES}
    seen = set()

    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_final = out_dir / "train.parquet"
    val_final = out_dir / "val.parquet"
    train_part = out_dir / "train.parquet.part"
    val_part = out_dir / "val.parquet.part"

    train_writer = pq.ParquetWriter(train_part, PARQUET_SCHEMA)
    val_writer = pq.ParquetWriter(val_part, PARQUET_SCHEMA)
    train_buf = empty_buffer()
    val_buf = empty_buffer()
    train_total = 0
    val_total = 0
    start_shard = 0
    completed = False

    try:
        if resume and train_final.is_file() and val_final.is_file():
            print(f"Resuming from existing {out_dir}...", flush=True)
            train_total = copy_existing_split(train_final, train_writer, seen, kept)
            val_total = copy_existing_split(val_final, val_writer, seen, kept)
            start_shard = 1  # shard 0 was already read when resuming from a large partial file
            print(f"Loaded {train_total:,} train + {val_total:,} val, kept {kept}", flush=True)

        print(f"Reading {SOURCE} until {sum(quotas.values()):,} BT4 positions are kept...", flush=True)
        count = 0
        for shard in range(start_shard, 20):
            if all(kept[phase] >= quotas[phase] for phase in quotas):
                break
            shard_file = f"data/data_{shard:04d}.parquet"
            print(f"Streaming {shard_file}...", flush=True)
            stream = load_dataset(SOURCE, data_files=shard_file, split="train", streaming=True)
            for fen, group in positions(stream):
                count += 1
                if count % 250_000 == 0:
                    print(f"{count:,} positions read, kept {kept}", flush=True)

                digest = hashlib.blake2b(fen.encode(), digest_size=8).digest()
                if digest in seen:
                    continue
                if not any(row["depth"] >= MIN_DEPTH for row in group):
                    continue

                phase = phase_of_fen(fen)
                if kept[phase] >= quotas[phase]:
                    continue

                board = chess.Board(fen + " 0 1")
                if not board.is_valid():
                    continue

                extracted = best_lines_bt4(board, group)
                if extracted is None:
                    continue
                moves_text, probs_text, wdl, cp_out, plies_left = extracted

                seen.add(digest)
                kept[phase] += 1

                row = (fen, 0, moves_text, probs_text, wdl[0], wdl[1], wdl[2], cp_out, plies_left)
                if zlib.crc32(fen.encode()) % VALIDATION_ONE_IN == 0:
                    append_row(val_buf, row)
                else:
                    append_row(train_buf, row)

                if len(train_buf["fen"]) >= FLUSH_ROWS:
                    train_total += flush_buffer(train_writer, train_buf)
                    val_total += flush_buffer(val_writer, val_buf)

                if all(kept[p] >= quotas[p] for p in quotas):
                    break

        train_total += flush_buffer(train_writer, train_buf)
        val_total += flush_buffer(val_writer, val_buf)
        completed = True
    finally:
        train_writer.close()
        val_writer.close()

    if completed:
        os.replace(train_part, train_final)
        os.replace(val_part, val_final)
        print(f"Wrote {train_total:,} training and {val_total:,} validation positions to {out_dir}", flush=True)


def build_selfplay(
    name: str,
    target_positions: int,
    stockfish: Path,
    nodes: int,
    workers: int,
    pgn: Path | None,
    pgn_bot: str | None,
) -> None:
    """Annotate optional arena PGN + generate Stockfish MultiPV=3 self-play positions."""
    if not stockfish.is_file():
        raise FileNotFoundError(f"Stockfish not found at {stockfish}")

    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_writer = pq.ParquetWriter(out_dir / "train.parquet", PARQUET_SCHEMA)
    val_writer = pq.ParquetWriter(out_dir / "val.parquet", PARQUET_SCHEMA)
    train_buf = empty_buffer()
    val_buf = empty_buffer()
    train_total = 0
    val_total = 0
    seen = set()

    try:
        if pgn is not None:
            print(f"Extracting positions from {pgn}...", flush=True)
            extracted = extract_arena_positions(pgn, pgn_bot)
            unique_items = []
            pre_seen = set()
            for item in extracted:
                digest = hashlib.blake2b(item[0].encode(), digest_size=8).digest()
                if digest in pre_seen:
                    continue
                pre_seen.add(digest)
                unique_items.append(item)
            print(f"Annotating {len(unique_items):,} arena positions with MultiPV={SELFPLAY_MULTIPV}...", flush=True)
            chunk_size = max(1, len(unique_items) // (workers * 6))
            tasks = [
                (str(stockfish), unique_items[start : start + chunk_size], nodes)
                for start in range(0, len(unique_items), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for chunk_rows in pool.map(score_arena_chunk, tasks):
                    for row in chunk_rows:
                        digest = hashlib.blake2b(row[0].encode(), digest_size=8).digest()
                        if digest in seen:
                            continue
                        seen.add(digest)
                        target_buf = val_buf if zlib.crc32(row[0].encode()) % VALIDATION_ONE_IN == 0 else train_buf
                        append_row(target_buf, row)
            train_total += flush_buffer(train_writer, train_buf)
            val_total += flush_buffer(val_writer, val_buf)
            print(f"Kept {len(seen):,} annotated arena positions.", flush=True)

        target_total = len(seen) + target_positions
        if target_positions > 0:
            print(
                f"Generating {target_positions:,} MultiPV={SELFPLAY_MULTIPV} self-play positions with "
                f"{workers} workers ({nodes} nodes/move)...",
                flush=True,
            )
            chunk_index = 0
            with ProcessPoolExecutor(max_workers=workers) as pool:
                while len(seen) < target_total:
                    batch_tasks = []
                    for _ in range(workers):
                        chunk_index += 1
                        batch_tasks.append(
                            (str(stockfish), SELFPLAY_GAMES_PER_CHUNK, nodes, SEED + 20_000 + chunk_index)
                        )
                    for chunk_rows in pool.map(play_bt4_chunk, batch_tasks):
                        for row in chunk_rows:
                            if len(seen) >= target_total:
                                break
                            digest = hashlib.blake2b(row[0].encode(), digest_size=8).digest()
                            if digest in seen:
                                continue
                            seen.add(digest)
                            target_buf = val_buf if zlib.crc32(row[0].encode()) % VALIDATION_ONE_IN == 0 else train_buf
                            append_row(target_buf, row)
                    if len(train_buf["fen"]) >= FLUSH_ROWS:
                        train_total += flush_buffer(train_writer, train_buf)
                        val_total += flush_buffer(val_writer, val_buf)
                    print(
                        f"{len(seen):,}/{target_total:,} positions kept "
                        f"({chunk_index * SELFPLAY_GAMES_PER_CHUNK:,} games played)",
                        flush=True,
                    )

        train_total += flush_buffer(train_writer, train_buf)
        val_total += flush_buffer(val_writer, val_buf)
    finally:
        train_writer.close()
        val_writer.close()

    print(f"Wrote {train_total:,} training and {val_total:,} validation positions to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BT4-lite multi-PV + WDL + MLH datasets for Taboun1_5.")
    parser.add_argument("--source", choices=("lichess", "selfplay"), required=True)
    parser.add_argument("--name", help="Folder name under data/training/datasets/.")
    parser.add_argument("--positions", type=int, help="Number of positions to keep.")
    parser.add_argument("--stockfish", type=Path, help="Path to Stockfish binary (required for selfplay).")
    parser.add_argument("--nodes", type=int, default=SELFPLAY_NODES, help="Stockfish node budget per move.")
    parser.add_argument("--workers", type=int, default=9, help="Parallel Stockfish processes.")
    parser.add_argument("--pgn", type=Path, help="Optional PGN of Taboun1_4 arena games to annotate.")
    parser.add_argument("--pgn-bot", help="Keep only games played by this bot from --pgn.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted Lichess download.")
    args = parser.parse_args()

    if args.source == "lichess":
        name = args.name or "bt4_lichess_16m"
        count = args.positions or 16_000_000
        build_lichess(name, count, resume=args.resume)
        # Leaving the streaming dataset early keeps background reader threads alive.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    else:
        if args.stockfish is None:
            raise ValueError("--stockfish is required when --source selfplay")
        name = args.name or "bt4_selfplay_4m"
        count = args.positions or 3_700_000
        build_selfplay(name, count, args.stockfish, args.nodes, args.workers, args.pgn, args.pgn_bot)


if __name__ == "__main__":
    main()
