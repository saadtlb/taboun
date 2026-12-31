"""Build deep Lichess, tactical puzzle, and Stockfish DAgger datasets for Taboun1_6.

Improves on 1.5's dataset pipeline in four ways:

1. Higher depth Lichess evaluations (depth >= 25, knodes >= 500) with
   Stockfish 17's material-calibrated WDL model instead of a fixed logistic
   curve across all game phases.
2. Dedicated tactical puzzles from Lichess/chess-puzzles (Rating >= 1500),
   annotating every forcing move of each puzzle solution with Stockfish
   MultiPV=3 and native UCI_ShowWDL.
3. Deep DAgger self-play (20,000 nodes, MultiPV=3, native UCI_ShowWDL) built
   from Taboun1_5's real arena/Lichess games plus endgame-heavy self-play
   (50% played all the way to checkmate), recording exact repetition history.
4. Unified 10-column Parquet schema adding is_repeated (0/1) while staying
   compact (~1.5 GB for 40M positions).

    python -m src.training.prepare_v6_data --source lichess --name v6_lichess_24m --positions 24000000
    python -m src.training.prepare_v6_data --source puzzles --stockfish ~/.local/bin/stockfish \
        --name v6_puzzles_2m --positions 2000000
    python -m src.training.prepare_v6_data --source dagger --stockfish ~/.local/bin/stockfish \
        --pgn data/arena/runs/arena-20261227-2133/played.pgn --pgn-bot taboun1_5 \
        --name v6_dagger_2m --positions 2000000
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import random
import sys
import zlib

import chess
import chess.engine
import chess.pgn
from datasets import load_dataset
import pyarrow as pa
import pyarrow.parquet as pq

from src.training.prepare_bt4_data import (
    FLUSH_ROWS,
    MATE_CP_SENTINEL,
    MAX_CP_CLAMP,
    MAX_PLIES_LEFT,
    SELFPLAY_GAMES_PER_CHUNK,
    SELFPLAY_MULTIPV,
    SELFPLAY_RESIGN_CP,
    blend_wdl,
    mate_plies,
    score_value,
    soft_policy,
    wdl_from_mate,
)
from src.training.prepare_data import DATASETS_DIR, SOURCE, VALIDATION_ONE_IN, phase_of, positions
from src.training.prepare_policy_data import is_legal_uci
from src.training.selfplay import (
    DRAW_CP,
    DRAW_MIN_PLY,
    DRAW_PLIES,
    MAX_PLIES,
    RESIGN_PLIES,
    SEED,
    outcome_for_white,
    random_opening,
)

PUZZLES_SOURCE = "Lichess/chess-puzzles"
# Matches prepare_data.phase_of (phase>=18 includes early middlegames) so streaming stays balanced.
V6_PHASE_SHARES = {"opening": 0.36, "middlegame": 0.30, "endgame": 0.34}
MIN_DEPTH_V6 = 25
MIN_KNODES_V6 = 500
MIN_PUZZLE_RATING = 1500
PUZZLE_NODES = 8_000
PUZZLE_BATCH_SIZE = 2500
DAGGER_NODES = 20_000
DAGGER_PLAY_TO_MATE_RATE = 0.50

# Stockfish 16/17 cubic win-rate model coefficients (material normalized by 58).
SF_AS = (-13.50030198, 40.92780883, -36.82753545, 386.83004070)
SF_BS = (96.53354896, -165.79058388, 90.89679019, 49.29561889)

PIECE_MATERIAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

PARQUET_SCHEMA_V6 = pa.schema(
    [
        ("fen", pa.string()),
        ("halfmove", pa.int16()),
        ("is_repeated", pa.int8()),
        ("moves", pa.string()),
        ("probs", pa.string()),
        ("wdl_l", pa.float32()),
        ("wdl_d", pa.float32()),
        ("wdl_w", pa.float32()),
        ("cp", pa.int16()),
        ("plies_left", pa.int16()),
    ]
)


def board_material(board: chess.Board) -> int:
    """Total Stockfish-style piece material on the board (clamped to [17, 78])."""
    total = 0
    for piece in board.piece_map().values():
        total += PIECE_MATERIAL.get(piece.piece_type, 0)
    return max(17, min(78, total))


def material_wdl_from_cp(cp: float, board: chess.Board) -> tuple[float, float, float]:
    """Stockfish 17 material-calibrated (loss, draw, win) probabilities for centipawn score."""
    clamped = max(-MAX_CP_CLAMP, min(MAX_CP_CLAMP, float(cp)))
    m = board_material(board) / 58.0
    a = ((SF_AS[0] * m + SF_AS[1]) * m + SF_AS[2]) * m + SF_AS[3]
    b = ((SF_BS[0] * m + SF_BS[1]) * m + SF_BS[2]) * m + SF_BS[3]
    # Stockfish normalizes 100 cp to 50% win probability; floor scale_cp at 35 for older Lichess evals.
    scale_cp = max(35.0, 100.0 * b / max(1.0, a))
    win = 1.0 / (1.0 + math.exp((100.0 - clamped) / scale_cp))
    loss = 1.0 / (1.0 + math.exp((100.0 + clamped) / scale_cp))
    draw = max(0.0, 1.0 - win - loss)
    total = loss + draw + win
    return loss / total, draw / total, win / total


def empty_buffer_v6() -> dict[str, list]:
    return {name: [] for name in PARQUET_SCHEMA_V6.names}


def append_row_v6(buf: dict[str, list], row: tuple) -> None:
    for name, value in zip(PARQUET_SCHEMA_V6.names, row):
        buf[name].append(value)


def flush_buffer_v6(writer: pq.ParquetWriter, buf: dict[str, list]) -> int:
    count = len(buf["fen"])
    if count == 0:
        return 0
    writer.write_table(pa.table(buf, schema=PARQUET_SCHEMA_V6))
    for col in buf.values():
        col.clear()
    return count


def best_lines_v6(
    board: chess.Board,
    group: list[dict],
    min_depth: int = MIN_DEPTH_V6,
    min_knodes: int = MIN_KNODES_V6,
) -> tuple[str, str, tuple[float, float, float], int, int] | None:
    """Extract (moves, probs, wdl, cp, plies_left) from deep Lichess lines with calibrated WDL."""
    white_to_move = board.turn == chess.WHITE
    entries = []
    for row in group:
        depth = row["depth"]
        knodes = row.get("knodes") or 0
        mate = row.get("mate")
        if depth < min_depth and mate is None:
            continue
        if knodes < min_knodes and mate is None and depth < min_depth + 5:
            continue
        cp = row["cp"]
        if cp is None and (mate is None or mate == 0):
            continue
        line_text = row["line"] or ""
        first_move = line_text.split()[0] if line_text else ""
        if not is_legal_uci(board, first_move):
            continue
        side_cp = None if cp is None else (cp if white_to_move else -cp)
        side_mate = None if mate is None else (mate if white_to_move else -mate)
        entries.append((depth, first_move, side_cp, side_mate))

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
        wdl = material_wdl_from_cp(best_cp, board)
        cp_out = max(-MAX_CP_CLAMP, min(MAX_CP_CLAMP, best_cp))
        plies_left = -1

    return moves_text, probs_text, wdl, cp_out, plies_left


def load_existing_v6(
    part_path: Path,
    writer: pq.ParquetWriter,
    seen: set[bytes],
    kept: dict[str, int] | None = None,
) -> int:
    """Copy rows from an interrupted .part Parquet file into a fresh writer."""
    if not part_path.is_file() or part_path.stat().st_size == 0:
        return 0
    try:
        parquet = pq.ParquetFile(part_path)
    except Exception:
        return 0
    copied = 0
    for batch in parquet.iter_batches(batch_size=100_000):
        writer.write_table(pa.Table.from_batches([batch], schema=PARQUET_SCHEMA_V6))
        for fen in batch.column("fen").to_pylist():
            seen.add(hashlib.blake2b(fen.encode(), digest_size=8).digest())
            if kept is not None:
                kept[phase_of(chess.Board(f"{fen} 0 1"))] += 1
            copied += 1
    return copied


def build_lichess_v6(
    name: str,
    target: int,
    min_depth: int = MIN_DEPTH_V6,
    min_knodes: int = MIN_KNODES_V6,
    resume: bool = False,
) -> None:
    """Stream deep Lichess/chess-position-evaluations into balanced V6 Parquet splits."""
    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_final = out_dir / "train.parquet"
    val_final = out_dir / "val.parquet"
    train_part = out_dir / "train.parquet.part"
    val_part = out_dir / "val.parquet.part"

    quotas = {phase: round(target * share) for phase, share in V6_PHASE_SHARES.items()}
    kept = {phase: 0 for phase in quotas}
    seen: set[bytes] = set()
    train_total = 0
    val_total = 0

    train_prev = out_dir / "train.parquet.prev"
    val_prev = out_dir / "val.parquet.prev"
    if resume and train_part.is_file():
        os.replace(train_part, train_prev)
        if val_part.is_file():
            os.replace(val_part, val_prev)

    train_writer = pq.ParquetWriter(train_part, PARQUET_SCHEMA_V6)
    val_writer = pq.ParquetWriter(val_part, PARQUET_SCHEMA_V6)
    train_buf = empty_buffer_v6()
    val_buf = empty_buffer_v6()
    completed = False

    try:
        if resume and train_prev.is_file():
            print(f"Resuming {out_dir} from previous partial files...", flush=True)
            train_total = load_existing_v6(train_prev, train_writer, seen, kept)
            val_total = load_existing_v6(val_prev, val_writer, seen, kept)
            train_prev.unlink(missing_ok=True)
            val_prev.unlink(missing_ok=True)
            print(f"Recovered {len(seen):,} positions {kept}", flush=True)

        print(
            f"Streaming {SOURCE} for {target:,} V6 positions "
            f"(depth>={min_depth}, knodes>={min_knodes}, quotas={quotas})...",
            flush=True,
        )
        stream = load_dataset(SOURCE, split="train", streaming=True)
        scanned = 0
        for fen, group in positions(stream):
            scanned += 1
            if scanned % 1_000_000 == 0:
                print(
                    f"scanned {scanned:,}, kept {sum(kept.values()):,}/{target:,} {kept}",
                    flush=True,
                )

            digest = hashlib.blake2b(fen.encode(), digest_size=8).digest()
            if digest in seen:
                continue

            board = chess.Board(f"{fen} 0 1")
            phase = phase_of(board)
            if kept[phase] >= quotas[phase]:
                if all(kept[p] >= quotas[p] for p in quotas):
                    break
                continue

            extracted = best_lines_v6(board, group, min_depth=min_depth, min_knodes=min_knodes)
            if extracted is None:
                continue

            moves_text, probs_text, wdl, cp_out, plies_left = extracted
            seen.add(digest)
            kept[phase] += 1

            row = (fen, 0, 0, moves_text, probs_text, wdl[0], wdl[1], wdl[2], cp_out, plies_left)
            if zlib.crc32(fen.encode()) % VALIDATION_ONE_IN == 0:
                append_row_v6(val_buf, row)
            else:
                append_row_v6(train_buf, row)

            if len(train_buf["fen"]) >= FLUSH_ROWS:
                train_total += flush_buffer_v6(train_writer, train_buf)
                val_total += flush_buffer_v6(val_writer, val_buf)

            if all(kept[p] >= quotas[p] for p in quotas):
                break

        train_total += flush_buffer_v6(train_writer, train_buf)
        val_total += flush_buffer_v6(val_writer, val_buf)
        completed = True
    finally:
        train_writer.close()
        val_writer.close()

    if completed:
        os.replace(train_part, train_final)
        os.replace(val_part, val_final)
        print(f"Wrote {train_total:,} training and {val_total:,} validation positions to {out_dir}", flush=True)


def analyse_multipv_wdl(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
    multipv: int,
    forced_move_uci: str | None = None,
) -> tuple[chess.Move, str, str, tuple[float, float, float], int, int | None] | None:
    """Analyse board with Stockfish MultiPV and native UCI_ShowWDL."""
    infos = engine.analyse(board, limit, multipv=multipv)
    if isinstance(infos, dict):
        infos = [infos]

    candidates = {}
    best_move = None
    best_val = -float("inf")
    best_cp = None
    best_mate = None
    best_wdl = None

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
        if mate == 0 or (cp is None and mate is None):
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
            wdl_info = info.get("wdl")
            if wdl_info is not None:
                pov_wdl = wdl_info.pov(board.turn)
                total = max(1, pov_wdl.losses + pov_wdl.draws + pov_wdl.wins)
                best_wdl = (pov_wdl.losses / total, pov_wdl.draws / total, pov_wdl.wins / total)

    if best_move is None:
        return None

    # For verified tactical puzzles, ensure the known winning move stays top-ranked.
    if forced_move_uci is not None and is_legal_uci(board, forced_move_uci):
        forced_val = max(best_val + 0.02, candidates.get(forced_move_uci, best_val))
        candidates[forced_move_uci] = forced_val

    moves_text, probs_text = soft_policy(list(candidates.items()))
    if best_mate is not None:
        wdl = wdl_from_mate(best_mate)
        cp_out = MATE_CP_SENTINEL if best_mate > 0 else -MATE_CP_SENTINEL
    else:
        assert best_cp is not None
        wdl = best_wdl if best_wdl is not None else material_wdl_from_cp(best_cp, board)
        cp_out = max(-MAX_CP_CLAMP, min(MAX_CP_CLAMP, best_cp))

    return best_move, moves_text, probs_text, wdl, cp_out, best_mate


def score_puzzle_chunk(args: tuple[str, list[tuple[str, int, str, int]], int]) -> list[tuple]:
    """Worker: label tactical puzzle positions with Stockfish MultiPV + native WDL."""
    stockfish_path, items, nodes = args
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16, "UCI_ShowWDL": True})
    limit = chess.engine.Limit(nodes=nodes)
    rows = []
    try:
        for short_fen, halfmove, solution_uci, remaining_plies in items:
            board = chess.Board(f"{short_fen} {halfmove} 1")
            if board.is_game_over():
                continue
            analysed = analyse_multipv_wdl(engine, board, limit, SELFPLAY_MULTIPV, forced_move_uci=solution_uci)
            if analysed is None:
                continue
            _, moves_text, probs_text, wdl, cp_out, mate = analysed
            plies_left = mate_plies(mate) if mate is not None else min(MAX_PLIES_LEFT, remaining_plies)
            rows.append((short_fen, halfmove, 0, moves_text, probs_text, wdl[0], wdl[1], wdl[2], cp_out, plies_left))
    finally:
        engine.quit()
    return rows


def build_puzzles_v6(
    name: str,
    target: int,
    stockfish: Path,
    nodes: int,
    workers: int,
    min_rating: int = MIN_PUZZLE_RATING,
) -> None:
    """Stream Lichess/chess-puzzles and annotate winning tactical moves with Stockfish."""
    if not stockfish.is_file():
        raise FileNotFoundError(f"Stockfish not found at {stockfish}")

    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_part = out_dir / "train.parquet.part"
    val_part = out_dir / "val.parquet.part"
    train_writer = pq.ParquetWriter(train_part, PARQUET_SCHEMA_V6)
    val_writer = pq.ParquetWriter(val_part, PARQUET_SCHEMA_V6)
    train_buf = empty_buffer_v6()
    val_buf = empty_buffer_v6()
    seen: set[bytes] = set()
    train_total = 0
    val_total = 0
    completed = False

    print(
        f"Streaming {PUZZLES_SOURCE} (Rating>={min_rating}) for {target:,} tactical positions "
        f"with {workers} workers ({nodes} nodes/pos)...",
        flush=True,
    )

    try:
        stream = load_dataset(PUZZLES_SOURCE, split="train", streaming=True)
        pending: list[tuple[str, int, str, int]] = []
        puzzles_used = 0

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in stream:
                if (item.get("Rating") or 0) < min_rating:
                    continue
                fen = item.get("FEN") or ""
                moves_raw = (item.get("Moves") or "").split()
                if not fen or len(moves_raw) < 2:
                    continue

                board = chess.Board(fen)
                setup_move = chess.Move.from_uci(moves_raw[0])
                if not board.is_legal(setup_move):
                    continue
                board.push(setup_move)
                puzzles_used += 1

                # Extract every solver turn (indices 1, 3, 5, ...) along the tactical sequence.
                for idx in range(1, len(moves_raw)):
                    uci = moves_raw[idx]
                    move = chess.Move.from_uci(uci)
                    if not board.is_legal(move):
                        break
                    if idx % 2 == 1:
                        short_fen = " ".join(board.fen().split()[:4])
                        digest = hashlib.blake2b(short_fen.encode(), digest_size=8).digest()
                        if digest not in seen:
                            seen.add(digest)
                            remaining = len(moves_raw) - idx
                            pending.append((short_fen, min(board.halfmove_clock, 100), uci, remaining))
                    board.push(move)

                if len(pending) >= PUZZLE_BATCH_SIZE * workers:
                    chunk_sz = max(1, len(pending) // workers)
                    tasks = [
                        (str(stockfish), pending[s : s + chunk_sz], nodes)
                        for s in range(0, len(pending), chunk_sz)
                    ]
                    pending.clear()
                    for chunk_rows in pool.map(score_puzzle_chunk, tasks):
                        for row in chunk_rows:
                            buf = val_buf if zlib.crc32(row[0].encode()) % VALIDATION_ONE_IN == 0 else train_buf
                            append_row_v6(buf, row)
                    if len(train_buf["fen"]) >= FLUSH_ROWS:
                        train_total += flush_buffer_v6(train_writer, train_buf)
                        val_total += flush_buffer_v6(val_writer, val_buf)
                    done = train_total + val_total + len(train_buf["fen"]) + len(val_buf["fen"])
                    print(f"puzzles={puzzles_used:,}  labeled={done:,}/{target:,}", flush=True)
                    if done >= target:
                        break

            if pending and (train_total + val_total + len(train_buf["fen"]) + len(val_buf["fen"])) < target:
                chunk_sz = max(1, len(pending) // workers)
                tasks = [
                    (str(stockfish), pending[s : s + chunk_sz], nodes)
                    for s in range(0, len(pending), chunk_sz)
                ]
                for chunk_rows in pool.map(score_puzzle_chunk, tasks):
                    for row in chunk_rows:
                        buf = val_buf if zlib.crc32(row[0].encode()) % VALIDATION_ONE_IN == 0 else train_buf
                        append_row_v6(buf, row)

        train_total += flush_buffer_v6(train_writer, train_buf)
        val_total += flush_buffer_v6(val_writer, val_buf)
        completed = True
    finally:
        train_writer.close()
        val_writer.close()

    if completed:
        os.replace(train_part, out_dir / "train.parquet")
        os.replace(val_part, out_dir / "val.parquet")
        print(f"Wrote {train_total:,} training and {val_total:,} validation puzzle positions to {out_dir}", flush=True)


def extract_pgn_positions_v6(pgn_path: Path, bot_name: str | None) -> list[tuple[str, int, int, float, int]]:
    """Extract (short_fen, halfmove, is_repeated, side_result, plies_left) from a PGN file."""
    result_map = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}
    extracted = []
    with pgn_path.open(encoding="utf-8") as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            white_result = result_map.get(game.headers.get("Result", ""))
            if white_result is None:
                continue
            if bot_name is not None:
                if bot_name not in (game.headers.get("White", ""), game.headers.get("Black", "")):
                    continue
            moves = list(game.mainline_moves())
            total_plies = len(moves)
            board = game.board()
            for ply, move in enumerate(moves):
                if ply >= 6 and not board.is_game_over():
                    short_fen = " ".join(board.fen().split()[:4])
                    side_res = white_result if board.turn == chess.WHITE else 1.0 - white_result
                    repeated = 1 if board.is_repetition(2) else 0
                    plies_left = min(MAX_PLIES_LEFT, max(1, total_plies - ply))
                    extracted.append((short_fen, min(board.halfmove_clock, 100), repeated, side_res, plies_left))
                board.push(move)
    return extracted


def score_pgn_chunk_v6(args: tuple[str, list[tuple[str, int, int, float, int]], int]) -> list[tuple]:
    """Worker: annotate extracted game positions with deep Stockfish MultiPV + native WDL."""
    stockfish_path, items, nodes = args
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16, "UCI_ShowWDL": True})
    limit = chess.engine.Limit(nodes=nodes)
    rows = []
    try:
        for short_fen, halfmove, repeated, side_result, game_plies_left in items:
            board = chess.Board(f"{short_fen} {halfmove} 1")
            if board.is_game_over():
                continue
            analysed = analyse_multipv_wdl(engine, board, limit, SELFPLAY_MULTIPV)
            if analysed is None:
                continue
            _, moves_text, probs_text, eval_wdl, cp_out, mate = analysed
            if mate is not None:
                wdl = eval_wdl
                plies_left = mate_plies(mate)
            else:
                wdl = blend_wdl(eval_wdl, side_result)
                plies_left = game_plies_left
            rows.append(
                (short_fen, halfmove, repeated, moves_text, probs_text, wdl[0], wdl[1], wdl[2], cp_out, plies_left)
            )
    finally:
        engine.quit()
    return rows


def play_dagger_game(
    engine: chess.engine.SimpleEngine,
    rng: random.Random,
    nodes: int,
) -> list[tuple]:
    """Play one deep Stockfish MultiPV game with native WDL and repetition tracking."""
    board = random_opening(rng)
    limit = chess.engine.Limit(nodes=nodes)
    play_to_mate = rng.random() < DAGGER_PLAY_TO_MATE_RATE
    samples = []
    resign_streak = 0
    draw_streak = 0
    white_result = None

    while len(board.move_stack) < MAX_PLIES and not board.is_game_over(claim_draw=True):
        analysed = analyse_multipv_wdl(engine, board, limit, SELFPLAY_MULTIPV)
        if analysed is None:
            break
        move, moves_text, probs_text, eval_wdl, cp_out, mate = analysed
        short_fen = " ".join(board.fen().split()[:4])
        repeated = 1 if board.is_repetition(2) else 0
        samples.append(
            (
                short_fen,
                min(board.halfmove_clock, 100),
                repeated,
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
    for short_fen, halfmove, repeated, moves_text, probs_text, eval_wdl, cp_out, mate, ply, white_turn in samples:
        side_result = white_result if white_turn else 1.0 - white_result
        if mate is not None:
            wdl = eval_wdl
            plies_left = mate_plies(mate)
        else:
            wdl = blend_wdl(eval_wdl, side_result)
            plies_left = min(MAX_PLIES_LEFT, max(1, final_ply - ply))
        rows.append(
            (short_fen, halfmove, repeated, moves_text, probs_text, wdl[0], wdl[1], wdl[2], cp_out, plies_left)
        )
    return rows


def play_dagger_chunk(args: tuple[str, int, int, int]) -> list[tuple]:
    """Worker: generate a chunk of deep Stockfish MultiPV self-play games."""
    stockfish_path, games, nodes, seed = args
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16, "UCI_ShowWDL": True})
    rows = []
    try:
        for _ in range(games):
            rows.extend(play_dagger_game(engine, rng, nodes))
    finally:
        engine.quit()
    return rows


def build_dagger_v6(
    name: str,
    target_positions: int,
    stockfish: Path,
    nodes: int,
    workers: int,
    pgns: list[Path],
    pgn_bot: str | None,
) -> None:
    """Annotate Taboun1_5 arena/Lichess PGNs + generate deep Stockfish self-play positions."""
    if not stockfish.is_file():
        raise FileNotFoundError(f"Stockfish not found at {stockfish}")

    out_dir = DATASETS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_part = out_dir / "train.parquet.part"
    val_part = out_dir / "val.parquet.part"
    train_writer = pq.ParquetWriter(train_part, PARQUET_SCHEMA_V6)
    val_writer = pq.ParquetWriter(val_part, PARQUET_SCHEMA_V6)
    train_buf = empty_buffer_v6()
    val_buf = empty_buffer_v6()
    seen: set[bytes] = set()
    train_total = 0
    val_total = 0
    completed = False

    try:
        unique_items = []
        pre_seen: set[bytes] = set()
        for pgn_path in pgns:
            print(f"Extracting positions from {pgn_path}...", flush=True)
            for item in extract_pgn_positions_v6(pgn_path, pgn_bot):
                digest = hashlib.blake2b(f"{item[0]}:{item[2]}".encode(), digest_size=8).digest()
                if digest in pre_seen:
                    continue
                pre_seen.add(digest)
                unique_items.append(item)

        if unique_items:
            print(
                f"Annotating {len(unique_items):,} real game positions with Stockfish "
                f"({nodes} nodes, MultiPV={SELFPLAY_MULTIPV}, UCI_ShowWDL)...",
                flush=True,
            )
            chunk_size = max(1, len(unique_items) // (workers * 6))
            tasks = [
                (str(stockfish), unique_items[s : s + chunk_size], nodes)
                for s in range(0, len(unique_items), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for chunk_rows in pool.map(score_pgn_chunk_v6, tasks):
                    for row in chunk_rows:
                        digest = hashlib.blake2b(f"{row[0]}:{row[2]}".encode(), digest_size=8).digest()
                        if digest in seen:
                            continue
                        seen.add(digest)
                        buf = val_buf if zlib.crc32(row[0].encode()) % VALIDATION_ONE_IN == 0 else train_buf
                        append_row_v6(buf, row)
            train_total += flush_buffer_v6(train_writer, train_buf)
            val_total += flush_buffer_v6(val_writer, val_buf)
            print(f"Kept {len(seen):,} annotated real game positions.", flush=True)

        if len(seen) < target_positions:
            remaining_target = target_positions - len(seen)
            print(
                f"Generating {remaining_target:,} deep self-play positions with {workers} workers "
                f"({nodes} nodes/move, play_to_mate={DAGGER_PLAY_TO_MATE_RATE:.0%})...",
                flush=True,
            )
            chunk_index = 0
            with ProcessPoolExecutor(max_workers=workers) as pool:
                while len(seen) < target_positions:
                    batch_tasks = []
                    for _ in range(workers):
                        chunk_index += 1
                        batch_tasks.append(
                            (str(stockfish), SELFPLAY_GAMES_PER_CHUNK, nodes, SEED + 60_000 + chunk_index)
                        )
                    for chunk_rows in pool.map(play_dagger_chunk, batch_tasks):
                        for row in chunk_rows:
                            if len(seen) >= target_positions:
                                break
                            digest = hashlib.blake2b(f"{row[0]}:{row[2]}".encode(), digest_size=8).digest()
                            if digest in seen:
                                continue
                            seen.add(digest)
                            buf = val_buf if zlib.crc32(row[0].encode()) % VALIDATION_ONE_IN == 0 else train_buf
                            append_row_v6(buf, row)
                    if len(train_buf["fen"]) >= FLUSH_ROWS:
                        train_total += flush_buffer_v6(train_writer, train_buf)
                        val_total += flush_buffer_v6(val_writer, val_buf)
                    print(
                        f"{len(seen):,}/{target_positions:,} positions kept "
                        f"({chunk_index * SELFPLAY_GAMES_PER_CHUNK:,} games played)",
                        flush=True,
                    )

        train_total += flush_buffer_v6(train_writer, train_buf)
        val_total += flush_buffer_v6(val_writer, val_buf)
        completed = True
    finally:
        train_writer.close()
        val_writer.close()

    if completed:
        os.replace(train_part, out_dir / "train.parquet")
        os.replace(val_part, out_dir / "val.parquet")
        print(f"Wrote {train_total:,} training and {val_total:,} validation DAgger positions to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V6 deep Lichess, tactical puzzle and DAgger datasets.")
    parser.add_argument("--source", choices=("lichess", "puzzles", "dagger"), required=True)
    parser.add_argument("--name", help="Folder name under data/training/datasets/.")
    parser.add_argument("--positions", type=int, help="Target number of positions to keep.")
    parser.add_argument("--stockfish", type=Path, help="Path to Stockfish binary (required for puzzles/dagger).")
    parser.add_argument("--nodes", type=int, help="Stockfish node budget per position.")
    parser.add_argument("--workers", type=int, default=9, help="Parallel Stockfish workers.")
    parser.add_argument("--min-depth", type=int, default=MIN_DEPTH_V6, help="Minimum depth for Lichess evals.")
    parser.add_argument("--min-knodes", type=int, default=MIN_KNODES_V6, help="Minimum knodes for Lichess evals.")
    parser.add_argument("--min-rating", type=int, default=MIN_PUZZLE_RATING, help="Minimum rating for Lichess puzzles.")
    parser.add_argument("--pgn", type=Path, nargs="*", default=[], help="Optional PGN files to annotate in dagger mode.")
    parser.add_argument("--pgn-bot", help="Keep only games played by this bot from --pgn.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted Lichess download.")
    args = parser.parse_args()

    if args.source == "lichess":
        name = args.name or "v6_lichess_24m"
        count = args.positions or 24_000_000
        build_lichess_v6(name, count, min_depth=args.min_depth, min_knodes=args.min_knodes, resume=args.resume)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    elif args.source == "puzzles":
        if args.stockfish is None:
            raise ValueError("--stockfish is required when --source puzzles")
        name = args.name or "v6_puzzles_2m"
        count = args.positions or 2_000_000
        nodes = args.nodes or PUZZLE_NODES
        build_puzzles_v6(name, count, args.stockfish, nodes, args.workers, min_rating=args.min_rating)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    else:
        if args.stockfish is None:
            raise ValueError("--stockfish is required when --source dagger")
        name = args.name or "v6_dagger_2m"
        count = args.positions or 2_000_000
        nodes = args.nodes or DAGGER_NODES
        build_dagger_v6(name, count, args.stockfish, nodes, args.workers, args.pgn, args.pgn_bot)


if __name__ == "__main__":
    main()
