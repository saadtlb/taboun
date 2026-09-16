"""Launch a reproducible Taboun tournament with fastchess.

Two shapes of tournament exist. A round robin plays every bot against every
other one. A gauntlet plays a few new bots against the participants of a
published run and against each other, then inherits the games of that run so
that the new run stays a complete, self-contained folder. The rating of the
whole pool is then computed on the inherited games plus the new ones.

A tournament never resumes. fastchess drops its saved state beyond two engines
and would replay the whole schedule while appending to the same PGN, so an
interrupted tournament is simply played again under a new run id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import chess.pgn

REPO_ROOT = Path(__file__).resolve().parents[2]
from src.bot import BOT_REGISTRY


DEFAULT_OPENINGS = REPO_ROOT / "data" / "openings" / "arena_openings.pgn"
DATA_ROOT = REPO_ROOT / "data" / "arena"
RUNS_DIR = DATA_ROOT / "runs"
PILOT_ROUNDS = 10
OFFICIAL_ROUNDS = 100
DEFAULT_SEED = 20260814

ROUND_ROBIN = "roundrobin"
GAUNTLET = "gauntlet"


@dataclass(frozen=True)
class TournamentConfig:
    bot_names: tuple[str, ...]
    openings_path: Path
    rounds: int
    concurrency: int
    time_control: str
    seed: int
    max_moves: int
    time_margin_ms: int
    python_executable: Path
    use_affinity: bool
    # A gauntlet lists the new bots first; ``seeds`` says how many there are.
    tournament: str = ROUND_ROBIN
    seeds: int = 0


@dataclass(frozen=True)
class BaseRun:
    """A published run whose games a gauntlet inherits."""

    run_id: str
    run_dir: Path
    manifest: dict
    participants: tuple[str, ...]


def planned_games(config: TournamentConfig) -> int:
    """Games fastchess will play: rounds, both colours, every pairing."""
    total = len(config.bot_names)
    if config.tournament == GAUNTLET:
        seeds = config.seeds
        pairings = seeds * (total - seeds) + seeds * (seeds - 1) // 2
    else:
        pairings = total * (total - 1) // 2
    return config.rounds * 2 * pairings


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def current_commit() -> str:
    return git_output("rev-parse", "HEAD")


def dirty_paths() -> list[str]:
    lines = git_output("status", "--porcelain").splitlines()
    return [line for line in lines if line]


def fastchess_version(executable: Path) -> str:
    result = subprocess.run(
        [str(executable), "-version"],
        check=False,
        capture_output=True,
        text=True,
    )
    output = (result.stdout or result.stderr).strip()
    return output.splitlines()[0] if output else "unknown"


def opening_count(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as source:
        while chess.pgn.read_game(source) is not None:
            count += 1
    return count


def parse_bot_names(raw_names: str) -> tuple[str, ...]:
    names = tuple(name.strip().lower() for name in raw_names.split(",") if name.strip())
    unknown = [name for name in names if name not in BOT_REGISTRY]
    if unknown:
        raise ValueError(f"unknown bots: {', '.join(unknown)}")
    if len(set(names)) != len(names):
        raise ValueError("bot names must be unique")
    return names


def select_bots(raw_names: str | None) -> tuple[str, ...]:
    if raw_names is None:
        return tuple(BOT_REGISTRY)
    names = parse_bot_names(raw_names)
    if len(names) < 2:
        raise ValueError("a tournament needs at least two bots")
    return names


def load_base_run(run_id: str | None, data_root: Path = DATA_ROOT) -> BaseRun:
    """Read a published run, the latest one by default, and check its integrity."""
    if run_id is None:
        latest_path = data_root / "latest.json"
        if not latest_path.is_file():
            raise FileNotFoundError("no published run to build on; pass --base")
        run_id = json.loads(latest_path.read_text(encoding="utf-8")).get("run_id")
    if not run_id or "/" in run_id or run_id in {".", ".."}:
        raise ValueError("base run id must be one directory name")
    run_dir = data_root / "runs" / run_id
    manifest_path = run_dir / "manifest.json"
    bots_path = run_dir / "bots.json"
    games_path = run_dir / "games.pgn"
    for required in (manifest_path, bots_path, games_path):
        if not required.is_file():
            raise FileNotFoundError(f"base run is incomplete: {required}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "publication" not in manifest:
        raise ValueError(f"base run {run_id} is not published")
    if manifest.get("games_sha256") != sha256_file(games_path):
        raise ValueError(f"base run {run_id} has a games.pgn that does not match its manifest")
    bots = json.loads(bots_path.read_text(encoding="utf-8")).get("bots") or []
    participants = tuple(bot["id"] for bot in bots if bot.get("id"))
    if len(participants) < 2:
        raise ValueError(f"base run {run_id} lists fewer than two bots")
    return BaseRun(run_id, run_dir, manifest, participants)


def gauntlet_bots(raw_new_names: str, base: BaseRun) -> tuple[tuple[str, ...], int]:
    """New bots first, then the participants of the base run, in its order."""
    new_names = parse_bot_names(raw_new_names)
    if not new_names:
        raise ValueError("a gauntlet needs at least one new bot")
    already = [name for name in new_names if name in base.participants]
    if already:
        raise ValueError(f"already in base run {base.run_id}: {', '.join(already)}")
    unknown = [name for name in base.participants if name not in BOT_REGISTRY]
    if unknown:
        raise ValueError(f"base run bots missing from the registry: {', '.join(unknown)}")
    return new_names + base.participants, len(new_names)


def check_base_compatibility(base: BaseRun, config: TournamentConfig) -> None:
    """Inherited games only make sense under the same conditions."""
    settings = base.manifest.get("settings", {})
    checks = {
        "time control": (settings.get("time_control"), config.time_control),
        "rounds": (settings.get("rounds"), config.rounds),
        "max moves": (settings.get("max_moves"), config.max_moves),
        "openings": (base.manifest.get("openings_sha256"), sha256_file(config.openings_path)),
    }
    for label, (theirs, ours) in checks.items():
        if theirs != ours:
            raise ValueError(f"base run {base.run_id} differs in {label}: {theirs} versus {ours}")


def merge_inherited_games(inherited: Path, played: Path, target: Path) -> None:
    """Write the inherited games followed by the played ones."""
    with target.open("wb") as output:
        with inherited.open("rb") as source:
            shutil.copyfileobj(source, output)
        output.write(b"\n\n")
        with played.open("rb") as source:
            shutil.copyfileobj(source, output)


def build_fastchess_command(
    executable: Path,
    config: TournamentConfig,
    run_dir: Path,
) -> list[str]:
    command = [str(executable)]
    for bot_name in config.bot_names:
        command.extend(
            [
                "-engine",
                f"cmd={config.python_executable}",
                f"name={bot_name}",
                f"args=-m src.uci {bot_name} --no-book",
                f"dir={REPO_ROOT}",
                "proto=uci",
                "restart=off",
            ]
        )

    command.extend(
        [
            "-each",
            f"tc={config.time_control}",
            f"timemargin={config.time_margin_ms}",
            "-tournament",
            config.tournament,
            *(["-seeds", str(config.seeds)] if config.tournament == GAUNTLET else []),
            "-openings",
            f"file={config.openings_path}",
            "format=pgn",
            "order=sequential",
            "-srand",
            str(config.seed),
            "-rounds",
            str(config.rounds),
            "-repeat",
            "-concurrency",
            str(config.concurrency),
            "-maxmoves",
            str(config.max_moves),
            "-recover",
            "-autosaveinterval",
            "10",
            "-pgnout",
            f"file={run_dir / 'games.pgn'}",
            "notation=san",
            "append=true",
            "timeleft=true",
            "-log",
            f"file={run_dir / 'fastchess.log'}",
            "level=info",
            "append=true",
            "engine=false",
            "-output",
            "format=fastchess",
            "-config",
            f"outname={run_dir / 'fastchess.json'}",
            "stats=true",
        ]
    )
    if config.use_affinity:
        command.append("-use-affinity")
    return command


def write_json_atomic(path: Path, value: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def create_manifest(
    config: TournamentConfig,
    command: list[str],
    executable: Path,
    run_id: str,
) -> dict:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": current_commit(),
        "fastchess_version": fastchess_version(executable),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "openings_sha256": sha256_file(config.openings_path),
        "command": command,
        "settings": {
            **asdict(config),
            "bot_names": list(config.bot_names),
            "openings_path": str(config.openings_path),
            "python_executable": str(config.python_executable),
        },
    }


def default_run_id(commit: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{commit[:8]}"


def find_fastchess(path: Path | None) -> Path:
    executable = path or (Path(found) if (found := shutil.which("fastchess")) else None)
    if executable is None or not executable.is_file():
        raise FileNotFoundError("fastchess not found; pass --fastchess /path/to/fastchess")
    return executable.resolve()


def check_run_id(run_id: str) -> str:
    if "/" in run_id or run_id in {"", ".", ".."}:
        raise ValueError("run-id must be one directory name")
    return run_id


def play(
    config: TournamentConfig,
    executable: Path,
    run_id: str,
    *,
    base: BaseRun | None = None,
    runs_dir: Path = RUNS_DIR,
    output=None,
) -> dict:
    """Create the run folder, play the tournament and complete its manifest.

    The manifest says ``complete`` or ``failed``; the caller decides what to
    do with a failure. ``output`` receives fastchess's console output.
    """
    run_dir = runs_dir / run_id
    if run_dir.exists():
        raise FileExistsError(f"run already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    run_openings = run_dir / "openings.pgn"
    shutil.copy2(config.openings_path, run_openings)
    config = replace(config, openings_path=run_openings.resolve())
    command = build_fastchess_command(executable, config, run_dir)

    manifest = create_manifest(config, command, executable, run_id)
    if base is not None:
        manifest["inherits"] = {
            "run_id": base.run_id,
            "games_sha256": base.manifest.get("games_sha256"),
            "total_games": base.manifest.get("publication", {}).get("total_games"),
        }
    manifest_path = run_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest)

    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=False,
        stdout=output,
        stderr=subprocess.STDOUT if output is not None else None,
    )
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest["return_code"] = completed.returncode
    manifest["status"] = "complete" if completed.returncode == 0 else "failed"
    games_path = run_dir / "games.pgn"
    if games_path.is_file():
        if base is not None and completed.returncode == 0:
            played_path = run_dir / "played.pgn"
            games_path.rename(played_path)
            manifest["played_sha256"] = sha256_file(played_path)
            merge_inherited_games(base.run_dir / "games.pgn", played_path, games_path)
        manifest["games_sha256"] = sha256_file(games_path)
    write_json_atomic(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastchess", type=Path, help="Path to the fastchess binary.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--bots", help="Comma-separated bot names; defaults to all bots.")
    parser.add_argument(
        "--new",
        help="Comma-separated new bots that play the participants of a published run and each other.",
    )
    parser.add_argument("--base", help="Published run whose games a gauntlet inherits; the latest by default.")
    parser.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS)
    parser.add_argument("--rounds", type=int, default=PILOT_ROUNDS)
    parser.add_argument("--official", action="store_true", help=f"Use {OFFICIAL_ROUNDS} rounds.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--tc", default="60+0.6")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-moves", type=int, default=200)
    parser.add_argument("--time-margin-ms", type=int, default=100)
    parser.add_argument("--run-id", help="Stable run directory name; generated by default.")
    parser.add_argument("--no-affinity", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def prepare(args: argparse.Namespace) -> tuple[TournamentConfig, BaseRun | None]:
    """Turn command line arguments into a checked configuration."""
    rounds = OFFICIAL_ROUNDS if args.official else args.rounds
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    if args.concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if not args.python.is_file():
        raise FileNotFoundError(f"Python executable not found: {args.python}")
    if not args.openings.is_file():
        raise FileNotFoundError(f"openings not found: {args.openings}")
    available_openings = opening_count(args.openings)
    if available_openings < rounds:
        raise ValueError(
            f"opening suite has {available_openings} games but tournament needs {rounds}"
        )

    base = None
    if args.new:
        if args.bots:
            raise ValueError("--new and --bots exclude each other")
        base = load_base_run(args.base)
        bot_names, seeds = gauntlet_bots(args.new, base)
        tournament = GAUNTLET
    else:
        bot_names, seeds = select_bots(args.bots), 0
        tournament = ROUND_ROBIN

    config = TournamentConfig(
        bot_names=bot_names,
        openings_path=args.openings.resolve(),
        rounds=rounds,
        concurrency=args.concurrency,
        time_control=args.tc,
        seed=args.seed,
        max_moves=args.max_moves,
        time_margin_ms=args.time_margin_ms,
        # Keep a virtualenv launcher path intact; resolve() would follow
        # its symlink to the system Python and lose the environment.
        python_executable=args.python.absolute(),
        use_affinity=not args.no_affinity,
        tournament=tournament,
        seeds=seeds,
    )
    if base is not None:
        check_base_compatibility(base, config)
    return config, base


def main() -> None:
    args = parse_args()
    try:
        config, base = prepare(args)
        executable = find_fastchess(args.fastchess)
        dirty = dirty_paths()
        if dirty and not args.allow_dirty:
            raise RuntimeError("refusing tournament from dirty worktree:\n" + "\n".join(dirty))
        run_id = check_run_id(args.run_id or default_run_id(current_commit()))

        if args.dry_run:
            print(shlex.join(build_fastchess_command(executable, config, RUNS_DIR / run_id)))
            print(f"{planned_games(config)} games planned")
            return

        manifest = play(config, executable, run_id, base=base)
        if manifest["status"] != "complete":
            raise SystemExit(manifest["return_code"])
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
