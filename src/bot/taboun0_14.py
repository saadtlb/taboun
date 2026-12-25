"""Taboun0_14: the PeSTO evaluation of 0.13 under a new search with the classic
pruning and ordering techniques of modern engines.

The search is written as a negamax, one branch for the side to move, which is
the form in which every technique below is described in the literature:

- killer moves, two quiet moves per ply that caused a cutoff in a sibling,
- history heuristic, a score per quiet move that grows with its cutoffs,
- null move pruning, give the opponent a free move and prune if we still
  stand too well,
- principal variation search, full window on the first move and a null window
  on the others, with a re-search when one of them surprises,
- aspiration windows, the root searches around the previous score first,
- late move reductions, quiet moves far down the ordered list are searched
  one ply shallower unless they turn out to be good,
- futility pruning, quiet moves near the leaves that cannot raise alpha are
  skipped,
- Syzygy tablebases, endgames with few pieces are read instead of searched.

Every technique has a switch, in the constructor and as a UCI option, so that
each one can be measured on its own. With every switch off the search plays
exactly like 0.13, which the tests check. Principal variation search is off by
default: measured at 10+0.1 it cost about 30 Elo, the null windows fail too
often with this move ordering and every re-search is expensive in Python.
The transposition table, the quiescence search, the time management and the
opening book are 0.12's.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event

import chess
import chess.syzygy

from src.bot.taboun0_12 import (
    CAPTURE_BASE,
    EXACT,
    LOWER_BOUND,
    MATE_THRESHOLD,
    MATE_VALUE,
    NODES_PER_TIME_CHECK,
    PIECE_VALUES,
    PROMOTION_BASE,
    PROMOTION_ORDER,
    TT_MOVE_SCORE,
    UPPER_BOUND,
    is_draw,
    score_from_table,
    score_to_table,
)
from src.bot.taboun0_13 import Taboun0_13
from src.bot.time_control import SearchDeadline, SearchTimeout, check_time, make_deadline
from src.opening.book import choose_book_move

INFINITY = 2 * MATE_VALUE
MAX_PLY = 128

# Ordering scores of quiet moves sit below every capture and above plain
# history, which is kept under HISTORY_LIMIT by halving.
KILLER_SCORES = (700_000, 699_999)
HISTORY_LIMIT = 500_000

# A tablebase win is decisive but never confused with a mate score, so the
# table adjustments by ply leave it alone. Nearer wins still score higher.
TABLEBASE_WIN = 900_000
TABLEBASE_DEPTH = 64

# Aspiration windows, in PeSTO centipawns. The window doubles on each failure
# and opens completely after ASPIRATION_RETRIES.
ASPIRATION_MIN_DEPTH = 4
ASPIRATION_WINDOW = 40
ASPIRATION_RETRIES = 3

NULL_MOVE_MIN_DEPTH = 2

# Late move reductions apply from the fourth ordered move at depth three and
# above, one ply, two plies from the ninth move.
LMR_MIN_DEPTH = 3
LMR_FIRST_MOVE = 3
LMR_SECOND_STEP = 8

FUTILITY_MARGINS = {1: 150, 2: 350}


class Search:
    """One search, from the root to the leaves, with its tables and switches."""

    def __init__(
        self,
        deadline: SearchDeadline,
        table: dict,
        max_table_entries: int,
        evaluate,
        history: list[list[int]],
        *,
        killer_moves: bool,
        history_heuristic: bool,
        null_move: bool,
        pvs: bool,
        late_move_reductions: bool,
        futility_pruning: bool,
        tablebase: chess.syzygy.Tablebase | None,
        tablebase_pieces: int,
        quiescence_depth: int,
        accumulator=None,
    ) -> None:
        self.deadline = deadline
        self.table = table
        self.max_table_entries = max_table_entries
        self.evaluate = evaluate
        self.accumulator = accumulator
        self.history = history
        self.killer_moves = killer_moves
        self.history_heuristic = history_heuristic
        self.null_move = null_move
        self.pvs = pvs
        self.late_move_reductions = late_move_reductions
        self.futility_pruning = futility_pruning
        self.tablebase = tablebase
        self.tablebase_pieces = tablebase_pieces
        self.quiescence_depth = quiescence_depth
        self.killers: list[list[chess.Move | None]] = [[None, None] for _ in range(MAX_PLY)]
        self.nodes = 0

    # ----------------------------------------------------------------- helpers

    def count_node(self) -> None:
        self.nodes += 1
        if self.nodes % NODES_PER_TIME_CHECK == 0:
            check_time(self.deadline)

    def store(self, key, depth: int, score: int, flag: int, move: chess.Move | None, ply: int) -> None:
        if len(self.table) >= self.max_table_entries:
            self.table.clear()
        self.table[key] = (depth, score_to_table(score, ply), flag, move)

    def static_eval(self, board: chess.Board) -> int:
        """Evaluations score from White's side. The search wants the side to move."""
        if self.accumulator is not None:
            score = self.accumulator.evaluate(board)
        else:
            score = self.evaluate(board)
        return score if board.turn == chess.WHITE else -score

    def probe_tablebase(self, board: chess.Board) -> int | None:
        """Return a win, draw or loss score for the side to move, or None."""
        if self.tablebase is None or board.castling_rights:
            return None
        if chess.popcount(board.occupied) > self.tablebase_pieces:
            return None
        try:
            wdl = self.tablebase.probe_wdl(board)
        except (KeyError, IndexError):
            return None
        if wdl == 2:
            return TABLEBASE_WIN
        if wdl == -2:
            return -TABLEBASE_WIN
        return 0

    def record_cutoff(self, board: chess.Board, move: chess.Move, depth: int, ply: int) -> None:
        if self.killer_moves and ply < MAX_PLY:
            killers = self.killers[ply]
            if killers[0] != move:
                killers[1] = killers[0]
                killers[0] = move
        if self.history_heuristic:
            table = self.history[board.turn]
            index = move.from_square * 64 + move.to_square
            table[index] += depth * depth
            if table[index] > HISTORY_LIMIT:
                for square in range(len(table)):
                    table[square] //= 2

    # ---------------------------------------------------------------- ordering

    def order_moves(
        self, board: chess.Board, ply: int, table_move: chess.Move | None
    ) -> list[tuple[chess.Move, int]]:
        killers = self.killers[ply] if self.killer_moves and ply < MAX_PLY else (None, None)
        history = self.history[board.turn] if self.history_heuristic else None
        scored = []
        for move in board.legal_moves:
            if table_move is not None and move == table_move:
                score = TT_MOVE_SCORE
            else:
                score = 0
                if move.promotion:
                    score += PROMOTION_BASE + PROMOTION_ORDER.get(move.promotion, 0)
                if board.is_capture(move):
                    if board.is_en_passant(move):
                        victim_value = PIECE_VALUES[chess.PAWN]
                    else:
                        victim_value = PIECE_VALUES.get(board.piece_type_at(move.to_square), 0)
                    attacker_value = PIECE_VALUES.get(board.piece_type_at(move.from_square), 0)
                    score += CAPTURE_BASE + victim_value * 10 - attacker_value
                elif not move.promotion:
                    if move == killers[0]:
                        score = KILLER_SCORES[0]
                    elif move == killers[1]:
                        score = KILLER_SCORES[1]
                    elif history is not None:
                        score = history[move.from_square * 64 + move.to_square]
            scored.append((move, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    @staticmethod
    def order_captures(board: chess.Board) -> list[chess.Move]:
        captures = list(board.generate_legal_captures())

        def capture_score(move: chess.Move) -> int:
            score = 0
            if move.promotion:
                score += PROMOTION_BASE + PROMOTION_ORDER.get(move.promotion, 0)
            if board.is_en_passant(move):
                victim_value = PIECE_VALUES[chess.PAWN]
            else:
                victim_value = PIECE_VALUES.get(board.piece_type_at(move.to_square), 0)
            attacker_value = PIECE_VALUES.get(board.piece_type_at(move.from_square), 0)
            return score + CAPTURE_BASE + victim_value * 10 - attacker_value

        captures.sort(key=capture_score, reverse=True)
        return captures

    # ------------------------------------------------------------------ search

    def root(
        self,
        board: chess.Board,
        depth: int,
        previous_best: chess.Move,
        alpha: int,
        beta: int,
    ) -> tuple[int, chess.Move]:
        """Search the root at a given depth inside a window. Never stored."""
        best_score = -INFINITY
        best_move = previous_best

        for index, (move, _) in enumerate(self.order_moves(board, 0, previous_best)):
            if self.accumulator is not None:
                self.accumulator.push(board, move)
            board.push(move)
            try:
                if index == 0 or not self.pvs:
                    score = -self.negamax(board, depth - 1, -beta, -alpha, 1, True)
                else:
                    score = -self.negamax(board, depth - 1, -alpha - 1, -alpha, 1, True)
                    if alpha < score < beta:
                        score = -self.negamax(board, depth - 1, -beta, -alpha, 1, True)
            finally:
                board.pop()
                if self.accumulator is not None:
                    self.accumulator.pop()

            if score > best_score:
                best_score, best_move = score, move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best_score, best_move

    def negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool,
    ) -> int:
        self.count_node()

        if is_draw(board):
            return 0

        # python-chess's internal position key, measured 6 times faster than chess.polyglot.zobrist_hash.
        key = board._transposition_key()
        table_move = None
        entry = self.table.get(key)
        if entry is not None:
            stored_depth, stored_score, stored_flag, table_move = entry
            if stored_depth >= depth:
                score = score_from_table(stored_score, ply)
                if stored_flag == EXACT:
                    return score
                if stored_flag == UPPER_BOUND and score <= alpha:
                    return score
                if stored_flag == LOWER_BOUND and score >= beta:
                    return score

        tablebase_score = self.probe_tablebase(board)
        if tablebase_score is not None:
            score = tablebase_score - ply if tablebase_score > 0 else tablebase_score + ply
            self.store(key, TABLEBASE_DEPTH, score, EXACT, None, ply)
            return score

        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply, self.quiescence_depth)

        in_check = board.is_check()
        static = None

        if (
            self.null_move
            and allow_null
            and not in_check
            and depth >= NULL_MOVE_MIN_DEPTH
            and has_non_pawn_material(board)
        ):
            static = self.static_eval(board)
            if static >= beta:
                reduction = 2 + depth // 4
                board.push(chess.Move.null())
                try:
                    score = -self.negamax(board, depth - 1 - reduction, -beta, -beta + 1, ply + 1, False)
                finally:
                    board.pop()
                if score >= beta:
                    return beta

        moves = self.order_moves(board, ply, table_move)
        if not moves:
            return -(MATE_VALUE - ply) if in_check else 0

        futile = False
        if self.futility_pruning and not in_check and depth in FUTILITY_MARGINS:
            if static is None:
                static = self.static_eval(board)
            futile = static + FUTILITY_MARGINS[depth] <= alpha

        alpha_original = alpha
        best_score = -INFINITY
        best_move = moves[0][0]
        killers = self.killers[ply] if ply < MAX_PLY else (None, None)

        for index, (move, order_score) in enumerate(moves):
            quiet = order_score < CAPTURE_BASE

            if self.accumulator is not None:
                self.accumulator.push(board, move)
            board.push(move)
            try:
                gives_check = board.is_check()

                # A quiet move that gives check is never futile, mates hide there.
                if futile and quiet and index > 0 and not gives_check:
                    continue

                reduction = 0
                if (
                    self.late_move_reductions
                    and quiet
                    and index >= LMR_FIRST_MOVE
                    and depth >= LMR_MIN_DEPTH
                    and not in_check
                    and not gives_check
                    and move not in killers
                ):
                    reduction = 1 + (index >= LMR_SECOND_STEP)

                new_depth = depth - 1
                if index == 0:
                    score = -self.negamax(board, new_depth, -beta, -alpha, ply + 1, True)
                elif self.pvs:
                    score = -self.negamax(board, new_depth - reduction, -alpha - 1, -alpha, ply + 1, True)
                    if reduction and score > alpha:
                        score = -self.negamax(board, new_depth, -alpha - 1, -alpha, ply + 1, True)
                    if alpha < score < beta:
                        score = -self.negamax(board, new_depth, -beta, -alpha, ply + 1, True)
                else:
                    score = -self.negamax(board, new_depth - reduction, -beta, -alpha, ply + 1, True)
                    if reduction and score > alpha:
                        score = -self.negamax(board, new_depth, -beta, -alpha, ply + 1, True)
            finally:
                board.pop()
                if self.accumulator is not None:
                    self.accumulator.pop()

            if score > best_score:
                best_score, best_move = score, move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if quiet:
                    self.record_cutoff(board, move, depth, ply)
                break

        if best_score <= alpha_original:
            flag = UPPER_BOUND
        elif best_score >= beta:
            flag = LOWER_BOUND
        else:
            flag = EXACT

        self.store(key, depth, best_score, flag, best_move, ply)
        return best_score

    def quiescence(self, board: chess.Board, alpha: int, beta: int, ply: int, remaining_depth: int) -> int:
        self.count_node()

        if board.is_check() and not any(board.generate_legal_moves()):
            return -(MATE_VALUE - ply)

        stand_pat = self.static_eval(board)
        if remaining_depth <= 0:
            return stand_pat
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        best_score = stand_pat

        for move in self.order_captures(board):
            if self.accumulator is not None:
                self.accumulator.push(board, move)
            board.push(move)
            try:
                score = -self.quiescence(board, -beta, -alpha, ply + 1, remaining_depth - 1)
            finally:
                board.pop()
                if self.accumulator is not None:
                    self.accumulator.pop()

            if score > best_score:
                best_score = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best_score


def has_non_pawn_material(board: chess.Board) -> bool:
    """False when the side to move has at most one minor piece.

    A null move assumes that passing is never the best option. That fails in
    zugzwang, which lives in pawn endings and in endings with a lone minor
    piece, so the null move stays off there.
    """
    ours = board.occupied_co[board.turn]
    if ours & (board.rooks | board.queens):
        return True
    return chess.popcount(ours & (board.knights | board.bishops)) >= 2


def tablebase_root_move(
    tablebase: chess.syzygy.Tablebase, board: chess.Board
) -> chess.Move | None:
    """Pick the move the tablebases prefer, or None when they cannot tell.

    Wins are converted along the shortest distance to zeroing, losses along
    the longest, and any drawing move keeps a draw.
    """
    ranked = []
    for move in board.legal_moves:
        board.push(move)
        try:
            wdl = -tablebase.probe_wdl(board)
            dtz = tablebase.probe_dtz(board)
        except (KeyError, IndexError):
            return None
        finally:
            board.pop()
        if wdl > 0:
            rank = (wdl, -abs(dtz))
        elif wdl < 0:
            rank = (wdl, abs(dtz))
        else:
            rank = (wdl, 0)
        ranked.append((rank, move))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1]


class Taboun0_14(Taboun0_13):
    """0.13's evaluation under a negamax with every classic technique switchable."""

    lineage = "classical"

    uci_options = {
        "KillerMoves": "killer_moves",
        "HistoryHeuristic": "history_heuristic",
        "NullMove": "null_move",
        "PVS": "pvs",
        "AspirationWindows": "aspiration_windows",
        "LMR": "late_move_reductions",
        "Futility": "futility_pruning",
        "SyzygyPath": "syzygy_path",
    }

    def __init__(
        self,
        depth: int = 64,
        time_limit: float = 1.0,
        quiescence_depth: int = 6,
        max_table_entries: int = 1 << 20,
        use_book: bool = True,
        stop_event: Event | None = None,
        killer_moves: bool = True,
        history_heuristic: bool = True,
        null_move: bool = True,
        pvs: bool = False,
        aspiration_windows: bool = True,
        late_move_reductions: bool = True,
        futility_pruning: bool = True,
        syzygy_path: str = "",
        syzygy_pieces: int = 5,
    ) -> None:
        super().__init__(
            depth=depth,
            time_limit=time_limit,
            quiescence_depth=quiescence_depth,
            max_table_entries=max_table_entries,
            use_book=use_book,
            stop_event=stop_event,
        )
        self.killer_moves = killer_moves
        self.history_heuristic = history_heuristic
        self.null_move = null_move
        self.pvs = pvs
        self.aspiration_windows = aspiration_windows
        self.late_move_reductions = late_move_reductions
        self.futility_pruning = futility_pruning
        self.syzygy_path = syzygy_path
        self.syzygy_pieces = syzygy_pieces
        self.history: list[list[int]] = [[0] * 4096, [0] * 4096]
        self.opened_tablebase: chess.syzygy.Tablebase | None = None
        self.opened_tablebase_path = ""
        # Telemetry of the last search, for measurements at fixed depth.
        self.nodes = 0
        self.depth_reached = 0
        self.score = 0

    def tablebase(self) -> chess.syzygy.Tablebase | None:
        """Open the tables lazily, and again whenever the path changes."""
        path = self.syzygy_path or ""
        if path != self.opened_tablebase_path:
            if self.opened_tablebase is not None:
                self.opened_tablebase.close()
            self.opened_tablebase = None
            self.opened_tablebase_path = path
            if path and Path(path).is_dir():
                self.opened_tablebase = chess.syzygy.open_tablebase(path)
        return self.opened_tablebase

    def make_accumulator(self, board: chess.Board):
        """Return an incremental evaluator for this search, or None."""
        return None

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self.use_book:
            book_move = choose_book_move(board)
            if book_move is not None:
                return book_move

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available.")

        tablebase = self.tablebase()
        if (
            tablebase is not None
            and not board.castling_rights
            and chess.popcount(board.occupied) <= self.syzygy_pieces
        ):
            move = tablebase_root_move(tablebase, board)
            if move is not None:
                return move

        deadline = make_deadline(self.time_limit, self.stop_event)
        assert deadline is not None
        search = Search(
            deadline,
            self.transposition_table,
            self.max_table_entries,
            self.evaluate,
            self.history,
            killer_moves=self.killer_moves,
            history_heuristic=self.history_heuristic,
            null_move=self.null_move,
            pvs=self.pvs,
            late_move_reductions=self.late_move_reductions,
            futility_pruning=self.futility_pruning,
            tablebase=tablebase,
            tablebase_pieces=self.syzygy_pieces,
            quiescence_depth=self.quiescence_depth,
            accumulator=self.make_accumulator(board),
        )
        best_move = legal_moves[0]
        best_score = 0
        self.depth_reached = 0

        try:
            for current_depth in range(1, self.depth + 1):
                best_score, best_move = self.search_depth(search, board, current_depth, best_move, best_score)
                self.depth_reached = current_depth
                self.score = best_score
        except SearchTimeout:
            pass
        finally:
            self.nodes = search.nodes

        return best_move

    def search_depth(
        self,
        search: Search,
        board: chess.Board,
        depth: int,
        previous_best: chess.Move,
        previous_score: int,
    ) -> tuple[int, chess.Move]:
        if not self.aspiration_windows or depth < ASPIRATION_MIN_DEPTH or abs(previous_score) > MATE_THRESHOLD:
            return search.root(board, depth, previous_best, -INFINITY, INFINITY)

        window = ASPIRATION_WINDOW
        alpha = previous_score - window
        beta = previous_score + window
        for _ in range(ASPIRATION_RETRIES):
            score, move = search.root(board, depth, previous_best, alpha, beta)
            if score <= alpha:
                alpha = score - window
            elif score >= beta:
                beta = score + window
            else:
                return score, move
            window *= 2
            previous_best = move
        return search.root(board, depth, previous_best, -INFINITY, INFINITY)
