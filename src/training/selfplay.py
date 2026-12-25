"""Build self-play training positions with Stockfish scores and game outcomes.

Plays fast Stockfish games from short random openings so the network sees
positions that rarely appear in human games, including early material
imbalances and failed sacrifices. Optionally scores positions from an existing
PGN (such as Taboun's own arena games) with the same Stockfish settings so the
network learns directly from the bot's own mistakes.

Only quiet positions are kept: not in check, best move is neither a capture nor
a promotion, no forced mate, and score within MAX_CP. Each kept position stores
three columns in train.parquet and val.parquet:

- fen: board, side to move, castling rights and en passant square,
- cp: Stockfish score in centipawns for the side to move,
- result: real game outcome for the side to move (1.0 win, 0.5 draw, 0.0 loss).

    python -m src.training.selfplay --stockfish ~/.local/bin/stockfish --positions 2500000
"""

import argparse
import hashlib
import random
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import pyarrow as pa
import pyarrow.parquet as pq

from src.training.prepare_data import DATASETS_DIR, MAX_CP, VALIDATION_ONE_IN

NODES = 5000
RANDOM_OPENING_PLIES = 8
MAX_PLIES = 240
RESIGN_CP = 1200
RESIGN_PLIES = 4
DRAW_CP = 15
DRAW_PLIES = 10
DRAW_MIN_PLY = 60
GAMES_PER_CHUNK = 100
SEED = 42


def is_quiet_move(board: chess.Board, move: chess.Move) -> bool:
    """Not in check, and the move is neither a capture nor a promotion."""
    if board.is_check():
        return False
    return not board.is_capture(move) and move.promotion is None


def random_opening(rng: random.Random, plies: int = RANDOM_OPENING_PLIES) -> chess.Board:
    """Play a few random legal moves so each self-play game starts somewhere new."""
    while True:
        board = chess.Board()
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if not board.is_game_over(claim_draw=True):
            return board


def outcome_for_white(board: chess.Board) -> float:
    """Game result from White's point of view (1.0 win, 0.5 draw, 0.0 loss)."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == chess.WHITE else 0.0


def play_one_game(
    engine: chess.engine.SimpleEngine,
    rng: random.Random,
    nodes: int,
) -> list[tuple[str, int, float]]:
    """Play one Stockfish game from a random opening and return quiet (fen, cp, result)."""
    board = random_opening(rng)
    limit = chess.engine.Limit(nodes=nodes)
    samples = []  # (short_fen, cp_for_side_to_move, white_to_move)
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
        score = pov_score.pov(board.turn)
        cp = score.score()

        if cp is not None:
            if abs(cp) <= MAX_CP and is_quiet_move(board, move):
                short_fen = " ".join(board.fen().split()[:4])
                samples.append((short_fen, cp, board.turn == chess.WHITE))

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
    for short_fen, cp, white_to_move in samples:
        result = white_result if white_to_move else 1.0 - white_result
        labelled.append((short_fen, cp, result))
    return labelled


def play_chunk(args: tuple[str, int, int, int]) -> list[tuple[str, int, float]]:
    """Worker entry point: play a batch of games with one Stockfish process."""
    stockfish_path, games, nodes, seed = args
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    rows = []
    try:
        for _ in range(games):
            rows.extend(play_one_game(engine, rng, nodes))
    finally:
        engine.quit()
    return rows


def extract_pgn_positions(pgn_path: Path, bot_name: str | None) -> list[tuple[str, float]]:
    """Read non-check positions and their game outcome (for side to move) from a PGN."""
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
            board = game.board()
            for ply, move in enumerate(game.mainline_moves()):
                if ply >= RANDOM_OPENING_PLIES and not board.is_check():
                    short_fen = " ".join(board.fen().split()[:4])
                    side_result = white_result if board.turn == chess.WHITE else 1.0 - white_result
                    extracted.append((short_fen, side_result))
                board.push(move)
    return extracted


def score_fen_chunk(args: tuple[str, list[tuple[str, float]], int]) -> list[tuple[str, int, float]]:
    """Worker entry point: score extracted FENs with Stockfish and keep quiet ones."""
    stockfish_path, items, nodes = args
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    limit = chess.engine.Limit(nodes=nodes)
    rows = []
    try:
        for short_fen, result in items:
            board = chess.Board(short_fen + " 0 1")
            info = engine.analyse(board, limit)
            pv = info.get("pv")
            pov_score = info.get("score")
            if not pv or pov_score is None:
                continue
            cp = pov_score.pov(board.turn).score()
            if cp is None or abs(cp) > MAX_CP:
                continue
            if not is_quiet_move(board, pv[0]):
                continue
            rows.append((short_fen, cp, result))
    finally:
        engine.quit()
    return rows


def append_unique(
    rows: list[tuple[str, int, float]],
    seen: set,
    train: dict,
    val: dict,
    limit: int | None = None,
) -> int:
    """Add unseen positions into the deterministic train and validation splits."""
    added = 0
    for fen, cp, result in rows:
        if limit is not None and len(seen) >= limit:
            break
        digest = hashlib.blake2b(fen.encode(), digest_size=8).digest()
        if digest in seen:
            continue
        seen.add(digest)
        split = val if zlib.crc32(fen.encode()) % VALIDATION_ONE_IN == 0 else train
        split["fen"].append(fen)
        split["cp"].append(cp)
        split["result"].append(result)
        added += 1
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate self-play training positions with Stockfish.")
    parser.add_argument("--stockfish", type=Path, required=True, help="Path to the Stockfish binary.")
    parser.add_argument("--name", default="selfplay", help="Folder name under data/training/datasets/.")
    parser.add_argument("--positions", type=int, default=2_500_000, help="Number of self-play positions to generate.")
    parser.add_argument("--nodes", type=int, default=NODES, help="Stockfish node budget per move.")
    parser.add_argument("--workers", type=int, default=10, help="Parallel Stockfish processes.")
    parser.add_argument("--pgn", type=Path, help="Optional PGN of Taboun games to annotate and include.")
    parser.add_argument("--pgn-bot", help="Keep only games played by this bot from --pgn.")
    args = parser.parse_args()

    if not args.stockfish.is_file():
        raise FileNotFoundError(f"Stockfish not found at {args.stockfish}")

    seen = set()
    train = {"fen": [], "cp": [], "result": []}
    val = {"fen": [], "cp": [], "result": []}

    if args.pgn is not None:
        print(f"Extracting positions from {args.pgn}...", flush=True)
        extracted = extract_pgn_positions(args.pgn, args.pgn_bot)
        # Deduplicate before sending to Stockfish so we never score the same FEN twice.
        unique_items = []
        pre_seen = set()
        for short_fen, result in extracted:
            digest = hashlib.blake2b(short_fen.encode(), digest_size=8).digest()
            if digest in pre_seen:
                continue
            pre_seen.add(digest)
            unique_items.append((short_fen, result))
        print(f"Scoring {len(unique_items):,} unique PGN positions with {args.workers} workers...", flush=True)
        chunk_size = max(1, len(unique_items) // (args.workers * 4))
        tasks = [
            (str(args.stockfish), unique_items[start : start + chunk_size], args.nodes)
            for start in range(0, len(unique_items), chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for chunk_rows in pool.map(score_fen_chunk, tasks):
                append_unique(chunk_rows, seen, train, val)
        print(f"Kept {len(seen):,} quiet PGN positions.", flush=True)

    target_total = len(seen) + args.positions
    if args.positions > 0:
        print(
            f"Generating {args.positions:,} self-play positions with {args.workers} workers "
            f"({args.nodes} nodes/move)...",
            flush=True,
        )
        chunk_index = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            while len(seen) < target_total:
                batch_tasks = []
                for _ in range(args.workers):
                    chunk_index += 1
                    batch_tasks.append((str(args.stockfish), GAMES_PER_CHUNK, args.nodes, SEED + chunk_index))
                for chunk_rows in pool.map(play_chunk, batch_tasks):
                    append_unique(chunk_rows, seen, train, val, limit=target_total)
                print(
                    f"{len(seen):,}/{target_total:,} positions kept "
                    f"({chunk_index * GAMES_PER_CHUNK:,} games played)",
                    flush=True,
                )

    out_dir = DATASETS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(train), out_dir / "train.parquet")
    pq.write_table(pa.table(val), out_dir / "val.parquet")
    print(f"Wrote {len(train['fen']):,} training and {len(val['fen']):,} validation positions to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
