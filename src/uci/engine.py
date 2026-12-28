"""UCI engine for every bot in :mod:`src.bot`.

The adapter owns protocol parsing and clock allocation. Bots keep their simple
``choose_move(board)`` API and only receive a per-move budget. The command
line entry point lives in ``src/uci/__main__.py`` and the static ``info score``
telemetry in ``src/uci/score.py``.

A bot may declare UCI options with a class attribute ``uci_options`` that maps
each option name to a constructor keyword. The type and the default come from
the constructor signature, a bool becomes a ``check`` option and a str a
``string`` option. The engine announces them on ``uci``, applies ``setoption``
to the live bot and passes the values to every bot it creates afterwards.
"""

from __future__ import annotations

import inspect
import sys
import threading
import time
from dataclasses import dataclass
from typing import TextIO

import chess

from src.bot import BOT_REGISTRY, display_name
from src.uci.score import score_after_move


MOVE_OVERHEAD_MS = 25
MAX_MOVE_OVERHEAD_MS = 5000
MAX_SPIN_VALUE = 64
DEFAULT_MOVES_TO_GO = 30
MAX_SHARE_OF_CLOCK = 0.25
HARD_TIME_MULTIPLIER = 2.2
HARD_SHARE_OF_CLOCK = 0.20
ANALYSIS_LIMIT_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class GoCommand:
    movetime_ms: int | None = None
    white_time_ms: int | None = None
    black_time_ms: int | None = None
    white_increment_ms: int = 0
    black_increment_ms: int = 0
    moves_to_go: int | None = None
    depth: int | None = None
    infinite: bool = False


def parse_go(tokens: list[str]) -> GoCommand:
    values: dict[str, int | bool | None] = {
        "movetime_ms": None,
        "white_time_ms": None,
        "black_time_ms": None,
        "white_increment_ms": 0,
        "black_increment_ms": 0,
        "moves_to_go": None,
        "depth": None,
        "infinite": False,
    }
    names = {
        "movetime": "movetime_ms",
        "wtime": "white_time_ms",
        "btime": "black_time_ms",
        "winc": "white_increment_ms",
        "binc": "black_increment_ms",
        "movestogo": "moves_to_go",
        "depth": "depth",
    }

    index = 0
    while index < len(tokens):
        token = tokens[index].lower()
        if token == "infinite":
            values["infinite"] = True
            index += 1
            continue
        key = names.get(token)
        if key is None or index + 1 >= len(tokens):
            index += 1
            continue
        try:
            values[key] = max(0, int(tokens[index + 1]))
        except ValueError:
            pass
        index += 2

    return GoCommand(**values)


def allocate_time(
    command: GoCommand,
    white_to_move: bool,
    overhead_ms: int = MOVE_OVERHEAD_MS,
) -> float:
    """Return a safe per-move budget in seconds."""
    if command.movetime_ms is not None:
        return max(0.001, (command.movetime_ms - overhead_ms) / 1000)

    remaining_ms = command.white_time_ms if white_to_move else command.black_time_ms
    increment_ms = command.white_increment_ms if white_to_move else command.black_increment_ms
    if remaining_ms is None:
        return float(ANALYSIS_LIMIT_SECONDS)

    usable_ms = max(1, remaining_ms - overhead_ms)
    moves_to_go = max(1, command.moves_to_go or DEFAULT_MOVES_TO_GO)
    target_ms = usable_ms / moves_to_go + increment_ms * 0.8
    maximum_ms = min(usable_ms, max(1, usable_ms * MAX_SHARE_OF_CLOCK))
    return max(0.001, min(target_ms, maximum_ms) / 1000)


def allocate_clock(
    command: GoCommand,
    white_to_move: bool,
    overhead_ms: int = MOVE_OVERHEAD_MS,
) -> tuple[float, float, float, float] | None:
    """Return (soft_s, hard_s, usable_s, increment_s) for game-clock searches, else None."""
    if command.movetime_ms is not None:
        return None
    remaining_ms = command.white_time_ms if white_to_move else command.black_time_ms
    increment_ms = command.white_increment_ms if white_to_move else command.black_increment_ms
    if remaining_ms is None:
        return None

    usable_ms = max(1, remaining_ms - overhead_ms)
    soft_s = allocate_time(command, white_to_move, overhead_ms)
    hard_cap_s = min(usable_ms / 1000, max(soft_s, usable_ms * HARD_SHARE_OF_CLOCK / 1000))
    hard_s = min(hard_cap_s, soft_s * HARD_TIME_MULTIPLIER)
    return soft_s, max(soft_s, hard_s), usable_ms / 1000, increment_ms / 1000


def declared_options(bot_class) -> dict[str, tuple[str, object]]:
    """Return {option name: (constructor keyword, default)} for a bot class."""
    mapping = getattr(bot_class, "uci_options", None) or {}
    parameters = inspect.signature(bot_class).parameters
    options = {}
    for name, keyword in mapping.items():
        parameter = parameters.get(keyword)
        default = None if parameter is None else parameter.default
        if isinstance(default, (bool, int, str)):
            options[name] = (keyword, default)
    return options


def option_line(name: str, default: object) -> str:
    if isinstance(default, bool):
        return f"option name {name} type check default {'true' if default else 'false'}"
    if isinstance(default, int):
        return f"option name {name} type spin default {default} min 1 max {MAX_SPIN_VALUE}"
    return f"option name {name} type string default {default or '<empty>'}"


def parse_option_value(default: object, raw: str):
    if isinstance(default, bool):
        return raw.strip().lower() not in {"false", "0", "off", "no"}
    if isinstance(default, int):
        try:
            parsed = int(raw.strip())
        except ValueError:
            return default
        return max(1, min(MAX_SPIN_VALUE, parsed))
    value = raw.strip()
    return "" if value == "<empty>" else value


def parse_position(tokens: list[str]) -> chess.Board:
    if not tokens:
        raise ValueError("position requires startpos or fen")

    if tokens[0] == "startpos":
        board = chess.Board()
        index = 1
    elif tokens[0] == "fen":
        try:
            moves_index = tokens.index("moves", 1)
        except ValueError:
            moves_index = len(tokens)
        fen = " ".join(tokens[1:moves_index])
        board = chess.Board(fen)
        index = moves_index
    else:
        raise ValueError("position requires startpos or fen")

    if index < len(tokens) and tokens[index] == "moves":
        index += 1
    for raw_move in tokens[index:]:
        move = chess.Move.from_uci(raw_move)
        if move not in board.legal_moves:
            raise ValueError(f"illegal move in position: {raw_move}")
        board.push(move)
    return board


class UciEngine:
    def __init__(
        self,
        bot_name: str,
        *,
        own_book: bool = True,
        output: TextIO = sys.stdout,
    ) -> None:
        if bot_name not in BOT_REGISTRY:
            available = ", ".join(BOT_REGISTRY)
            raise ValueError(f"unknown bot {bot_name!r}; available: {available}")

        self.bot_name = bot_name
        self.bot_class = BOT_REGISTRY[bot_name]
        self.own_book = own_book
        self.move_overhead_ms = MOVE_OVERHEAD_MS
        self.output = output
        self.board = chess.Board()
        self.stop_event = threading.Event()
        self.output_lock = threading.Lock()
        self.search_thread: threading.Thread | None = None
        self.search_number = 0
        self.options = declared_options(self.bot_class)
        self.option_values: dict[str, object] = {}
        self.bot = self.new_bot()
        self.original_depth = getattr(self.bot, "depth", None)

    def new_bot(self):
        parameters = inspect.signature(self.bot_class).parameters
        kwargs = {}
        if "stop_event" in parameters:
            kwargs["stop_event"] = self.stop_event
        if "use_book" in parameters:
            kwargs["use_book"] = self.own_book
        kwargs.update(self.option_values)
        return self.bot_class(**kwargs)

    def set_option(self, name: str, raw_value: str) -> bool:
        """Apply a declared option to the live bot and remember it. False if unknown."""
        lowered = name.strip().lower()
        for option_name, (keyword, default) in self.options.items():
            if option_name.lower() == lowered:
                value = parse_option_value(default, raw_value)
                self.option_values[keyword] = value
                setattr(self.bot, keyword, value)
                return True
        return False

    def send(self, line: str) -> None:
        with self.output_lock:
            print(line, file=self.output, flush=True)

    def reset(self) -> None:
        self.stop()
        self.join_search()
        self.board = chess.Board()
        self.stop_event.clear()
        self.bot = self.new_bot()
        self.original_depth = getattr(self.bot, "depth", None)

    def set_own_book(self, enabled: bool) -> None:
        self.own_book = enabled
        if hasattr(self.bot, "use_book"):
            self.bot.use_book = enabled

    def set_position(self, tokens: list[str]) -> None:
        self.board = parse_position(tokens)

    def start_search(self, command: GoCommand) -> None:
        self.stop()
        self.join_search()
        self.stop_event.clear()
        self.search_number += 1
        search_number = self.search_number
        board = self.board.copy(stack=True)
        budget = allocate_time(command, board.turn == chess.WHITE, self.move_overhead_ms)
        clock_budget = allocate_clock(command, board.turn == chess.WHITE, self.move_overhead_ms)

        if hasattr(self.bot, "time_limit"):
            self.bot.time_limit = budget
        if hasattr(self.bot, "set_clock_budget"):
            self.bot.set_clock_budget(clock_budget)
        if self.original_depth is not None:
            requested = command.depth or self.original_depth
            self.bot.depth = min(self.original_depth, max(1, requested))

        thread = threading.Thread(
            target=self.run_search,
            args=(search_number, board),
            name=f"uci-{self.bot_name}-search",
            daemon=True,
        )
        self.search_thread = thread
        thread.start()

    def run_search(self, search_number: int, board: chess.Board) -> None:
        started = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            self.send("bestmove 0000")
            return

        best_move = legal_moves[0]
        try:
            best_move = self.bot.choose_move(board)
        except Exception as error:  # UCI must still answer every go.
            self.send(f"info string search error: {type(error).__name__}: {error}")

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if search_number != self.search_number:
            return
        score_kind, score_value = score_after_move(self.bot_name, board, best_move)
        self.send(f"info score {score_kind} {score_value} time {elapsed_ms}")
        self.send(f"bestmove {best_move.uci()}")

    def stop(self) -> None:
        if self.search_thread is not None and self.search_thread.is_alive():
            self.stop_event.set()

    def join_search(self) -> None:
        if self.search_thread is None:
            return
        self.search_thread.join(timeout=2.0)
        if self.search_thread.is_alive():
            self.search_number += 1
        self.search_thread = None

    def handle(self, line: str) -> bool:
        tokens = line.strip().split()
        if not tokens:
            return True

        command = tokens[0].lower()
        args = tokens[1:]

        if command == "uci":
            self.send(f"id name {display_name(self.bot_name)}")
            self.send("id author saadtlb")
            self.send(f"option name OwnBook type check default {'true' if self.own_book else 'false'}")
            self.send(
                f"option name Move Overhead type spin default {self.move_overhead_ms} "
                f"min 0 max {MAX_MOVE_OVERHEAD_MS}"
            )
            for option_name, (_, default) in self.options.items():
                self.send(option_line(option_name, default))
            self.send("uciok")
        elif command == "isready":
            self.send("readyok")
        elif command == "setoption":
            self.handle_setoption(args)
        elif command == "ucinewgame":
            self.reset()
        elif command == "position":
            try:
                self.set_position(args)
            except (ValueError, chess.InvalidMoveError) as error:
                self.send(f"info string position error: {error}")
        elif command == "go":
            self.start_search(parse_go(args))
        elif command == "stop":
            self.stop()
        elif command == "quit":
            self.stop()
            self.join_search()
            return False
        return True

    def handle_setoption(self, tokens: list[str]) -> None:
        lowered = [token.lower() for token in tokens]
        if "name" not in lowered:
            return
        name_index = lowered.index("name") + 1
        try:
            value_index = lowered.index("value", name_index)
        except ValueError:
            value_index = len(tokens)
        name = " ".join(tokens[name_index:value_index]).strip().lower()
        value = " ".join(tokens[value_index + 1 :]).strip()
        if name == "ownbook":
            self.set_own_book(value.lower() not in {"false", "0", "off", "no"})
        elif name == "move overhead":
            try:
                parsed = int(value)
            except ValueError:
                return
            self.move_overhead_ms = max(0, min(MAX_MOVE_OVERHEAD_MS, parsed))
        else:
            self.set_option(name, value)


def run_loop(engine: UciEngine, input_stream: TextIO = sys.stdin) -> None:
    for line in input_stream:
        if not engine.handle(line):
            break
