"""Build the training positions of the neural evaluation from Lichess.

Reads the public dataset Lichess/chess-position-evaluations, positions scored
by Stockfish, as a stream: its 44 GB are never downloaded. It keeps positions
until it has enough:

1. one score per position: Lichess stores several lines per position, we keep
   the best line of the deepest analysis, scored from the side to move,
2. a Stockfish depth of at least MIN_DEPTH, no mate, a score within MAX_CP,
3. quiet positions only: not in check, and the best move is neither a capture
   nor a promotion, because the search resolves captures before it evaluates,
4. each position once,
5. a fixed share of openings, middlegames and endgames, because the stream
   starts with many openings.

One position in 40 goes to validation, chosen from a checksum of its FEN so the
split never changes. The result is two Parquet files, train.parquet and
val.parquet, with two columns: fen, and cp, the score in centipawns for the
side to move.

    python -m src.training.prepare_data --name evals_quiet --positions 2000000
"""

import argparse
import hashlib
import os
import sys
import zlib
from pathlib import Path

import chess
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from src.evaluation.pesto_evaluation_function import game_phase

DATASETS_DIR = Path(__file__).resolve().parents[2] / "data" / "training" / "datasets"
SOURCE = "Lichess/chess-position-evaluations"

MIN_DEPTH = 20
MAX_CP = 1500
PHASE_SHARES = {"opening": 0.20, "middlegame": 0.50, "endgame": 0.30}
VALIDATION_ONE_IN = 40


def positions(rows):
    """Group the rows by position: the rows of one position follow each other."""
    current_fen = None
    group = []
    for row in rows:
        fen = " ".join(row["fen"].split()[:4])  # board, side to move, castling, en passant
        if fen != current_fen:
            if group:
                yield current_fen, group
            current_fen = fen
            group = []
        group.append(row)
    if group:
        yield current_fen, group


def best_line(fen: str, group: list[dict]) -> tuple[int, str] | None:
    """Score and first move of the best line of the deepest analysis.

    The score is in centipawns for the side to move. None when no line is deep
    enough, or when every line is a mate.
    """
    white_to_move = fen.split()[1] == "w"
    lines = []
    for row in group:
        if row["depth"] < MIN_DEPTH or row["cp"] is None:  # too shallow, or a mate
            continue
        cp = row["cp"] if white_to_move else -row["cp"]  # Lichess scores are from White's side
        first_move = row["line"].split()[0] if row["line"] else ""
        lines.append((row["depth"], cp, first_move))
    if not lines:
        return None

    deepest = max(depth for depth, cp, move in lines)
    best_cp = None
    best_move = ""
    for depth, cp, move in lines:
        if depth == deepest and (best_cp is None or cp > best_cp):
            best_cp = cp
            best_move = move
    return best_cp, best_move


def is_quiet(board: chess.Board, move_text: str) -> bool:
    """Not in check, and the best move is neither a capture nor a promotion."""
    if board.is_check():
        return False
    try:
        move = chess.Move.from_uci(move_text)
    except ValueError:  # an empty or unreadable line
        return False
    if not board.is_legal(move):
        return False
    return not board.is_capture(move) and move.promotion is None


def phase_of(board: chess.Board) -> str:
    phase = game_phase(board)  # 24 with every piece on the board, 0 with kings and pawns only
    if phase >= 18:
        return "opening"
    if phase >= 7:
        return "middlegame"
    return "endgame"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build training positions from Lichess evaluations.")
    parser.add_argument("--name", default="evals_quiet", help="Folder name under data/training/datasets/.")
    parser.add_argument("--positions", type=int, default=2_000_000, help="How many positions to keep.")
    args = parser.parse_args()

    quotas = {phase: round(args.positions * share) for phase, share in PHASE_SHARES.items()}
    kept = {phase: 0 for phase in PHASE_SHARES}
    seen = set()
    train = {"fen": [], "cp": []}
    val = {"fen": [], "cp": []}

    print(f"Reading {SOURCE} until {sum(quotas.values()):,} positions are kept...", flush=True)
    stream = load_dataset(SOURCE, split="train", streaming=True)
    for count, (fen, group) in enumerate(positions(stream), start=1):
        if count % 100_000 == 0:
            print(f"{count:,} positions read, kept {kept}", flush=True)

        # Keep an 8-byte digest of kept positions only so 10M positions fit in RAM.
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
        if not board.is_valid():  # an impossible position, for example with too many pawns
            continue
        if not is_quiet(board, move):
            continue

        phase = phase_of(board)
        if kept[phase] >= quotas[phase]:
            continue
        seen.add(digest)
        kept[phase] += 1

        split = val if zlib.crc32(fen.encode()) % VALIDATION_ONE_IN == 0 else train
        split["fen"].append(fen)
        split["cp"].append(cp)

        if kept == quotas:  # every phase is full
            break

    out_dir = DATASETS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(train), out_dir / "train.parquet")
    pq.write_table(pa.table(val), out_dir / "val.parquet")
    print(f"Wrote {len(train['fen']):,} training and {len(val['fen']):,} validation positions to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
    # Leaving the stream before its end leaves the reader threads of `datasets`
    # alive, and they abort Python at shutdown (exit code 134) after the files
    # are written. Quitting at once keeps the exit code at 0.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
