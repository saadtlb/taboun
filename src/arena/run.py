"""Play, rank and publish one arena run with a single command.

    python -m src.arena.run --official                 # every bot, round robin
    python -m src.arena.run --official --new taboun0_14  # the new bot against the
                                                        # published pool, games inherited

The command runs in the foreground. It writes ``data/arena/runner-state.json``
for the website and the monitor, with the same keys the old daemon used, and
keeps fastchess's console output in ``data/arena/runner-logs/<run-id>.log``.
A failed step leaves the run folder in place for inspection and records the
error in the state file.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.arena.publish import DEFAULT_BOTS_PATH, publish_run
from src.arena.ranking import DEFAULT_ANCHOR, DEFAULT_RATING, build_ranking, find_ordo
from src.arena.run_tournament import (
    DATA_ROOT,
    DEFAULT_OPENINGS,
    DEFAULT_SEED,
    PILOT_ROUNDS,
    RUNS_DIR,
    BaseRun,
    TournamentConfig,
    build_fastchess_command,
    check_run_id,
    current_commit,
    dirty_paths,
    find_fastchess,
    planned_games,
    play,
    prepare,
)

STATE_PATH = DATA_ROOT / "runner-state.json"
LOGS_DIR = DATA_ROOT / "runner-logs"
PROGRESS_SECONDS = 30.0
LOG_TAIL_LINES = 20


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def default_run_id() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("arena-%Y%m%d-%H%M")


def count_games(pgn_path: Path) -> int:
    try:
        with pgn_path.open("rb") as source:
            return sum(1 for line in source if line.startswith(b"[Event "))
    except OSError:
        return 0


def log_tail(log_path: Path, lines: int = LOG_TAIL_LINES) -> str | None:
    try:
        return "".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-lines:])
    except OSError:
        return None


class State:
    """The state file the website and the monitor read. Written atomically."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict = {}

    def set(self, **changes) -> None:
        self.data.update(changes)
        self.data["checked_at"] = now_iso()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)


@dataclass(frozen=True)
class Plan:
    run_id: str
    config: TournamentConfig
    base: BaseRun | None
    fastchess: Path
    ordo: Path
    anchor: str
    anchor_rating: float
    commit: str

    @property
    def games(self) -> int:
        return planned_games(self.config)


def build_plan(args: argparse.Namespace) -> Plan:
    config, base = prepare(args)
    fastchess = find_fastchess(args.fastchess)
    ordo = find_ordo(args.ordo)
    dirty = dirty_paths()
    if dirty and not args.allow_dirty:
        raise RuntimeError("refusing tournament from dirty worktree:\n" + "\n".join(dirty))
    run_id = check_run_id(args.run_id or default_run_id())
    if (RUNS_DIR / run_id).exists():
        raise FileExistsError(f"run already exists: {RUNS_DIR / run_id}")
    return Plan(
        run_id=run_id,
        config=config,
        base=base,
        fastchess=fastchess,
        ordo=ordo,
        anchor=args.anchor,
        anchor_rating=args.anchor_rating,
        commit=current_commit(),
    )


def describe(plan: Plan) -> str:
    shape = f"gauntlet of {plan.config.seeds} new bot(s)" if plan.base else "round robin"
    lines = [
        f"run {plan.run_id} at {plan.commit[:8]}",
        f"{shape}, {len(plan.config.bot_names)} bots, {plan.config.rounds} openings both colours, {plan.games} games",
        f"time control {plan.config.time_control}, concurrency {plan.config.concurrency}",
    ]
    if plan.base:
        inherited = plan.base.manifest.get("publication", {}).get("total_games")
        lines.append(f"inherits {inherited} games from {plan.base.run_id}")
    return "\n".join(lines)


def execute(
    plan: Plan,
    *,
    state_path: Path = STATE_PATH,
    logs_dir: Path = LOGS_DIR,
    runs_dir: Path = RUNS_DIR,
    data_root: Path = DATA_ROOT,
    bots_path: Path = DEFAULT_BOTS_PATH,
    play_step=play,
    rank_step=build_ranking,
    publish_step=publish_run,
    progress_seconds: float = PROGRESS_SECONDS,
    echo=print,
) -> dict:
    """Run the three steps and keep the state file honest at every moment."""
    state = State(state_path)
    run_dir = runs_dir / plan.run_id
    log_path = logs_dir / f"{plan.run_id}.log"
    logs_dir.mkdir(parents=True, exist_ok=True)

    state.set(
        state="running",
        runner="manual",
        idle_reason=None,
        run_id=plan.run_id,
        head=plan.commit,
        phase="tournament",
        started_at=now_iso(),
        finished_at=None,
        error=None,
        log_tail=None,
        games_total=plan.games,
        games_done=0,
    )
    echo(describe(plan))

    stop = threading.Event()

    def report_progress() -> None:
        while not stop.wait(progress_seconds):
            done = count_games(run_dir / "games.pgn")
            state.set(games_done=done)
            echo(f"{plan.run_id}: {done}/{plan.games} games")

    try:
        with log_path.open("ab") as log:
            reporter = threading.Thread(target=report_progress, daemon=True)
            reporter.start()
            try:
                manifest = play_step(
                    plan.config, plan.fastchess, plan.run_id, base=plan.base, runs_dir=runs_dir, output=log
                )
            finally:
                stop.set()
                reporter.join()
        if manifest.get("status") != "complete":
            raise RuntimeError(f"fastchess exited with code {manifest.get('return_code')}")
        played = count_games(run_dir / "played.pgn") if plan.base else count_games(run_dir / "games.pgn")
        state.set(phase="ranking", games_done=played)
        echo(f"{plan.run_id}: {played} games played, ranking")
        rank_step(run_dir, plan.ordo, anchor=plan.anchor, anchor_rating=plan.anchor_rating)
        state.set(phase="publish")
        echo(f"{plan.run_id}: publishing")
        latest = publish_step(plan.run_id, data_root, bots_path)
        state.set(state="published", phase=None, finished_at=now_iso(), idle_reason="up to date")
        echo(f"published {latest['run_id']}")
        return latest
    except Exception as error:
        state.set(
            state="failed",
            phase=None,
            finished_at=now_iso(),
            error=str(error),
            log_tail=log_tail(log_path),
        )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fastchess", type=Path, help="Path to the fastchess binary.")
    parser.add_argument("--ordo", type=Path, help="Path to the Ordo executable.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--bots", help="Comma-separated bot names for a round robin; defaults to all bots.")
    parser.add_argument("--new", help="Comma-separated new bots for a gauntlet against the published pool.")
    parser.add_argument("--base", help="Published run the gauntlet builds on; the latest by default.")
    parser.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS)
    parser.add_argument("--rounds", type=int, default=PILOT_ROUNDS)
    parser.add_argument("--official", action="store_true", help="Use the official number of openings.")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--tc", default="60+0.6")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-moves", type=int, default=200)
    parser.add_argument("--time-margin-ms", type=int, default=100)
    parser.add_argument("--anchor", default=DEFAULT_ANCHOR)
    parser.add_argument("--anchor-rating", type=float, default=DEFAULT_RATING)
    parser.add_argument("--run-id", help="Run directory name; arena-YYYYMMDD-HHMM by default.")
    parser.add_argument("--no-affinity", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and the fastchess command.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        plan = build_plan(args)
        if args.dry_run:
            print(describe(plan))
            print(shlex.join(build_fastchess_command(plan.fastchess, plan.config, RUNS_DIR / plan.run_id)))
            return
        execute(plan)
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
