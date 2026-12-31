"""Taboun1_6: Distilled BT4 v2 Chess Transformer with Leela-grade MCTS.

Upgrades 1.5's pure neural MCTS with five search improvements, measured at
+107.5 Elo (LOS 99.99% over 80 fastchess games) on frozen 1.5 weights alone:

1. Two-fold repetition detection inside search: eliminates throwing away winning
   positions by accidental repetition and uncovers saving perpetual checks.
2. MCTS Solver: propagates exact PROVEN_WIN / PROVEN_LOSS checkmate bounds and
   mate distances upward, pruning proven-losing moves and playing shortest mates.
3. Dominance-safe Lower Confidence Bound (LCB) root selection: avoids playing a
   high-prior move whose Q collapsed after a late tactical refutation without
   ever letting a shallow, worse-Q move override the most-visited move, and
   extends adaptive time whenever the highest-Q move disagrees with visits.
4. Uncertainty-aware time control and LRU evaluation cache: uses the
   Transformer's predicted value uncertainty to extend search time on volatile
   tactical positions, while keeping full WDL in a 65k LRU cache.
5. Batched MCTS with virtual loss: evaluates up to BatchSize leaves per ONNX
   call for multi-thread CPU speedups (+33% measured at batch=8 on 2 threads).

The ONNX weights are loaded from data/weights/taboun1_6/taboun1_6.onnx on the
first evaluation.
"""

from collections import OrderedDict
import math
import time
from threading import Event

import chess
import chess.polyglot

from src.bot.taboun1_5 import position_key
from src.bot.time_control import SearchTimeout, check_time, make_deadline
from src.evaluation.bt4_v2_evaluation_function import evaluate_bt4_v2, evaluate_bt4_v2_batch
from src.opening.book import choose_book_move

C_PUCT_INIT = 1.5
C_PUCT_FACTOR = 1.0
C_PUCT_BASE = 19652.0
UNCERTAINTY_PUCT_SCALE = 0.0
FPU_REDUCTION = 0.30
MLH_WEIGHT = 0.05
MLH_SCALE = 20.0
MIN_EARLY_STOP_SIMS = 64
EARLY_STOP_CHECK_EVERY = 16
MAX_CACHE_ENTRIES = 65_536
LCB_Z = 1.5
LCB_MIN_VISIT_FRAC = 0.35
LCB_MIN_VARIANCE = 0.16
LCB_PRIOR_VARIANCE = 0.04
UNCERTAIN_VISIT_RATIO = 1.5
UNCERTAIN_VALUE_ERR = 0.22
VIRTUAL_LOSS = 1.0

UNKNOWN = 0
PROVEN_WIN = 1   # from parent's perspective (moving into this node wins for parent)
PROVEN_LOSS = -1  # from parent's perspective (moving into this node loses for parent)


class Bt4V2MctsNode:
    """One MCTS node storing value mean, variance sum, MLH, uncertainty and mate proof."""

    __slots__ = (
        "prior",
        "visits",
        "value_sum",
        "value_sq_sum",
        "moves_left_sum",
        "uncertainty",
        "children",
        "expanded",
        "proven",
        "mate_plies",
        "terminal_draw",
        "in_flight",
    )

    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.value_sq_sum = 0.0
        self.moves_left_sum = 0.0
        self.uncertainty = 0.0
        self.children: dict[chess.Move, Bt4V2MctsNode] = {}
        self.expanded = False
        self.proven = UNKNOWN
        self.mate_plies = 0
        self.terminal_draw = False
        self.in_flight = 0

    def q_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def effective_q(self) -> float:
        """Q value penalized by in-flight virtual loss during batched leaf selection."""
        total = self.visits + self.in_flight
        if total == 0:
            return 0.0
        return (self.value_sum - self.in_flight * VIRTUAL_LOSS) / total

    def q_variance(self) -> float:
        if self.visits < 2:
            return 0.25
        mean = self.value_sum / self.visits
        empirical = max(0.0, self.value_sq_sum / self.visits - mean * mean)
        return max(LCB_MIN_VARIANCE, empirical + LCB_PRIOR_VARIANCE / self.visits)

    def lcb(self) -> float:
        if self.visits == 0:
            return -2.0
        return self.q_value() - LCB_Z * math.sqrt(self.q_variance() / self.visits)

    def moves_left(self) -> float:
        if self.visits == 0:
            return 40.0
        return self.moves_left_sum / self.visits


def cache_key_v2(board: chess.Board) -> tuple[int, int, int]:
    """Transposition cache key combining Zobrist hash, 50-move bucket and repetition state."""
    return (
        chess.polyglot.zobrist_hash(board),
        min(board.halfmove_clock, 100) // 10,
        1 if board.is_repetition(2) else 0,
    )


def search_terminal_value(board: chess.Board, pushed: int) -> tuple[float, int] | None:
    """Return (value for side to move, proof from parent's view) if terminal, else None."""
    if not any(board.legal_moves):
        if board.is_check():
            return -1.0, PROVEN_WIN
        return 0.0, UNKNOWN
    if board.is_insufficient_material() or board.is_fifty_moves():
        return 0.0, UNKNOWN
    # Detecting 2-fold repetition inside search eliminated 11/26 thrown winning draws in 1.5.
    if pushed >= 1 and board.is_repetition(2):
        return 0.0, UNKNOWN
    if board.is_repetition(3):
        return 0.0, UNKNOWN
    return None


def select_child(node: Bt4V2MctsNode) -> tuple[chess.Move, Bt4V2MctsNode]:
    """Choose the child maximizing uncertainty-scaled PUCT with solver pruning."""
    total_visits = node.visits + node.in_flight
    base_cpuct = C_PUCT_INIT + C_PUCT_FACTOR * math.log((total_visits + C_PUCT_BASE + 1.0) / C_PUCT_BASE)
    c_puct = base_cpuct * (1.0 + UNCERTAINTY_PUCT_SCALE * min(0.5, node.uncertainty))
    sqrt_visits = math.sqrt(max(1, total_visits))

    visited_policy = 0.0
    has_non_losing = False
    for child in node.children.values():
        if child.visits + child.in_flight > 0:
            visited_policy += child.prior
        if child.proven != PROVEN_LOSS:
            has_non_losing = True

    parent_own_q = -node.q_value() if node.visits > 0 else 0.0
    fpu = max(-1.0, parent_own_q - FPU_REDUCTION * math.sqrt(visited_policy))
    parent_m = node.moves_left()

    best_score = -float("inf")
    best_move = None
    best_child = None
    for move, child in node.children.items():
        if child.proven == PROVEN_WIN:
            return move, child
        if has_non_losing and child.proven == PROVEN_LOSS:
            continue
        effective_visits = child.visits + child.in_flight
        if effective_visits > 0:
            q = child.effective_q()
            delta_m = max(-1.0, min(1.0, (parent_m - (child.moves_left() + 1.0)) / MLH_SCALE))
            utility = q + MLH_WEIGHT * q * delta_m
        else:
            utility = fpu
        # Exact terminal draws have zero remaining uncertainty to explore once evaluated.
        if child.terminal_draw and effective_visits > 0:
            u = 0.0
        else:
            u = c_puct * child.prior * sqrt_visits / (1 + effective_visits)
        score = utility + u
        if score > best_score:
            best_score = score
            best_move = move
            best_child = child
    assert best_move is not None and best_child is not None
    return best_move, best_child


def update_proven(node: Bt4V2MctsNode) -> None:
    """Propagate exact checkmate proofs upward using minimax over children."""
    if not node.expanded or not node.children:
        return
    min_win_plies = None
    all_loss = True
    max_loss_plies = 0
    for child in node.children.values():
        if child.proven == PROVEN_WIN:
            if min_win_plies is None or child.mate_plies < min_win_plies:
                min_win_plies = child.mate_plies
        if child.proven != PROVEN_LOSS:
            all_loss = False
        elif child.mate_plies > max_loss_plies:
            max_loss_plies = child.mate_plies

    if min_win_plies is not None:
        node.proven = PROVEN_LOSS
        node.mate_plies = min_win_plies + 1
    elif all_loss:
        node.proven = PROVEN_WIN
        node.mate_plies = max_loss_plies + 1


def backpropagate(path: list[Bt4V2MctsNode], leaf_value: float, leaf_moves_left: float) -> None:
    """Propagate leaf value, variance, moves left and checkmate proofs back to the root."""
    score = -leaf_value
    plies = leaf_moves_left
    last_index = len(path) - 1
    for index in range(last_index, -1, -1):
        node = path[index]
        node.visits += 1
        node.value_sum += score
        node.value_sq_sum += score * score
        node.moves_left_sum += plies
        if index < last_index and node.proven == UNKNOWN:
            update_proven(node)
        score = -score
        plies += 1.0


def expand_node(node: Bt4V2MctsNode, priors: dict[chess.Move, float], uncertainty: float) -> None:
    """Populate child nodes from legal policy priors and store position uncertainty."""
    if not node.expanded:
        for move, prior in priors.items():
            node.children[move] = Bt4V2MctsNode(prior)
        node.expanded = True
    node.uncertainty = uncertainty


def store_cache(eval_cache: OrderedDict, key: tuple[int, int, int], entry: tuple) -> None:
    """Insert an entry into the bounded LRU evaluation cache."""
    eval_cache[key] = entry
    eval_cache.move_to_end(key)
    if len(eval_cache) > MAX_CACHE_ENTRIES:
        eval_cache.popitem(last=False)


def evaluate_cached(board: chess.Board, evaluate, eval_cache: OrderedDict) -> tuple:
    """Return (priors, value, wdl, moves_left, uncertainty) using the LRU cache when hit."""
    key = cache_key_v2(board)
    cached = eval_cache.get(key)
    if cached is not None:
        eval_cache.move_to_end(key)
        return cached
    entry = evaluate(board)
    store_cache(eval_cache, key, entry)
    return entry


def run_simulation(
    root: Bt4V2MctsNode,
    board: chess.Board,
    evaluate,
    eval_cache: OrderedDict,
) -> None:
    """Run one single-leaf MCTS simulation."""
    node = root
    path = [root]
    pushed = 0

    try:
        while node.expanded and node.children and node.proven == UNKNOWN:
            move, node = select_child(node)
            board.push(move)
            pushed += 1
            path.append(node)

        if node.proven == PROVEN_WIN:
            leaf_value = -1.0
            leaf_moves_left = float(node.mate_plies)
        elif node.proven == PROVEN_LOSS:
            leaf_value = 1.0
            leaf_moves_left = float(node.mate_plies)
        else:
            terminal = search_terminal_value(board, pushed)
            if terminal is not None:
                leaf_value, proof = terminal
                leaf_moves_left = 0.0
                if proof == PROVEN_WIN:
                    node.proven = PROVEN_WIN
                    node.mate_plies = 0
                else:
                    node.terminal_draw = True
            else:
                priors, leaf_value, _, leaf_moves_left, uncertainty = evaluate_cached(board, evaluate, eval_cache)
                expand_node(node, priors, uncertainty)
    finally:
        for _ in range(pushed):
            board.pop()

    backpropagate(path, leaf_value, leaf_moves_left)


def apply_virtual_loss(path: list[Bt4V2MctsNode], delta: int) -> None:
    """Increment or decrement in-flight virtual loss counters along a search path."""
    for node in path:
        node.in_flight += delta


def run_batch_simulations(
    root: Bt4V2MctsNode,
    board: chess.Board,
    evaluate_batch,
    eval_cache: OrderedDict,
    batch_size: int,
) -> int:
    """Select up to batch_size leaves with virtual loss and evaluate them in one ONNX batch."""
    pending_paths = []
    pending_boards = []
    pending_keys = []
    seen_leaves = set()
    completed = 0

    for _ in range(batch_size):
        node = root
        path = [root]
        pushed = 0
        leaf_board = None
        immediate = None

        try:
            while node.expanded and node.children and node.proven == UNKNOWN:
                move, node = select_child(node)
                board.push(move)
                pushed += 1
                path.append(node)

            if node.proven == PROVEN_WIN:
                immediate = (-1.0, float(node.mate_plies))
            elif node.proven == PROVEN_LOSS:
                immediate = (1.0, float(node.mate_plies))
            else:
                terminal = search_terminal_value(board, pushed)
                if terminal is not None:
                    leaf_value, proof = terminal
                    if proof == PROVEN_WIN:
                        node.proven = PROVEN_WIN
                        node.mate_plies = 0
                    else:
                        node.terminal_draw = True
                    immediate = (leaf_value, 0.0)
                else:
                    key = cache_key_v2(board)
                    cached = eval_cache.get(key)
                    if cached is not None:
                        eval_cache.move_to_end(key)
                        priors, leaf_value, _, leaf_moves_left, uncertainty = cached
                        expand_node(node, priors, uncertainty)
                        immediate = (leaf_value, leaf_moves_left)
                    elif id(node) in seen_leaves:
                        break
                    else:
                        seen_leaves.add(id(node))
                        leaf_board = board.copy(stack=False)
                        pending_keys.append(key)
        finally:
            for _ in range(pushed):
                board.pop()

        if immediate is not None:
            backpropagate(path, immediate[0], immediate[1])
            completed += 1
            if root.proven != UNKNOWN:
                break
        elif leaf_board is not None:
            apply_virtual_loss(path, 1)
            pending_paths.append(path)
            pending_boards.append(leaf_board)

    if pending_boards:
        try:
            results = evaluate_batch(pending_boards)
        finally:
            for path in pending_paths:
                apply_virtual_loss(path, -1)

        for path, key, entry in zip(pending_paths, pending_keys, results):
            priors, leaf_value, _, leaf_moves_left, uncertainty = entry
            store_cache(eval_cache, key, entry)
            expand_node(path[-1], priors, uncertainty)
            backpropagate(path, leaf_value, leaf_moves_left)
            completed += 1

    return completed


def top_two_non_losing(root: Bt4V2MctsNode) -> tuple[Bt4V2MctsNode, Bt4V2MctsNode | None]:
    """Return the two most-visited non-losing root children."""
    best = None
    second = None
    for child in root.children.values():
        if child.proven == PROVEN_LOSS:
            continue
        if best is None or child.visits > best.visits:
            second = best
            best = child
        elif second is None or child.visits > second.visits:
            second = child
    if best is None:
        for child in root.children.values():
            if best is None or child.visits > best.visits:
                second = best
                best = child
            elif second is None or child.visits > second.visits:
                second = child
    assert best is not None
    return best, second


def has_q_disagreement(root: Bt4V2MctsNode, most_visited: Bt4V2MctsNode) -> bool:
    """True when another well-visited non-losing child has higher Q than the most-visited child."""
    min_visits = max(4, most_visited.visits // 4)
    best_q = most_visited.q_value()
    for child in root.children.values():
        if child is most_visited or child.proven == PROVEN_LOSS:
            continue
        if child.visits >= min_visits and child.q_value() > best_q + 0.01:
            return True
    return False


def is_uncertain_v2(root: Bt4V2MctsNode) -> bool:
    """True when the root choice is contested or the Transformer flags high position uncertainty."""
    if any(child.proven == PROVEN_WIN for child in root.children.values()):
        return False
    best, second = top_two_non_losing(root)
    if second is None:
        return False
    if has_q_disagreement(root, best):
        return True
    if best.visits < second.visits * UNCERTAIN_VISIT_RATIO:
        return True
    if best.q_value() < second.q_value() - 0.02:
        return True
    return root.uncertainty >= UNCERTAIN_VALUE_ERR and best.visits < second.visits * 2.5


def can_stop_early_v2(
    root: Bt4V2MctsNode,
    new_simulations: int,
    started: float,
    expires_at: float,
) -> bool:
    """True when a proven mate is found or the leading move cannot be overtaken."""
    if any(child.proven == PROVEN_WIN for child in root.children.values()):
        return True
    best, second = top_two_non_losing(root)
    if second is None:
        return True
    if new_simulations < MIN_EARLY_STOP_SIMS:
        return False
    if has_q_disagreement(root, best):
        return False

    now = time.perf_counter()
    elapsed = max(1e-6, now - started)
    remaining_time = max(0.0, expires_at - now)
    remaining_sims = remaining_time * (new_simulations / elapsed)
    return best.visits > second.visits + remaining_sims * 0.9 and best.q_value() >= second.q_value() - 0.02


def best_root_move(root: Bt4V2MctsNode) -> chess.Move:
    """Pick shortest proven mate, else highest LCB among well-visited non-losing moves."""
    best_mate_move = None
    best_mate_plies = None
    for move, child in root.children.items():
        if child.proven == PROVEN_WIN:
            if best_mate_plies is None or child.mate_plies < best_mate_plies:
                best_mate_plies = child.mate_plies
                best_mate_move = move
    if best_mate_move is not None:
        return best_mate_move

    candidates = []
    for move, child in root.children.items():
        if child.proven != PROVEN_LOSS:
            candidates.append((move, child))

    if not candidates:
        # All legal moves lose by force: resist as long as possible.
        best_move = None
        best_key = (-1, -1)
        for move, child in root.children.items():
            key = (child.mate_plies, child.visits)
            if key > best_key:
                best_key = key
                best_move = move
        assert best_move is not None
        return best_move

    top_move = None
    top_child = None
    top_key = (-1, -float("inf"), -float("inf"), -float("inf"))
    for move, child in candidates:
        q = child.q_value()
        speed_tiebreak = -child.moves_left() if q > 0.0 else child.moves_left()
        key = (child.visits, q, speed_tiebreak, child.prior)
        if key > top_key:
            top_key = key
            top_move = move
            top_child = child
    assert top_move is not None and top_child is not None

    min_lcb_visits = max(4, int(top_child.visits * LCB_MIN_VISIT_FRAC))
    top_q = top_child.q_value()
    top_speed = -top_child.moves_left() if top_q > 0.0 else top_child.moves_left()
    best_move = top_move
    best_key = (top_child.lcb(), top_child.visits, top_speed, top_child.prior)

    for move, child in candidates:
        if move == top_move or child.visits < min_lcb_visits:
            continue
        q = child.q_value()
        # A move with fewer visits and worse or equal Q can never override the most-visited move.
        if q <= top_q:
            continue
        speed_tiebreak = -child.moves_left() if q > 0.0 else child.moves_left()
        key = (child.lcb(), child.visits, speed_tiebreak, child.prior)
        if key > best_key:
            best_key = key
            best_move = move
    return best_move


class Taboun1_6:
    """Distilled BT4 v2 Chess Transformer (HL-Gauss + Uncertainty) with Leela-grade MCTS."""

    lineage = "neural"

    uci_options = {
        "Threads": "threads",
        "AdaptiveTime": "adaptive_time",
        "BatchSize": "batch_size",
    }

    evaluate = staticmethod(evaluate_bt4_v2)
    evaluate_batch = staticmethod(evaluate_bt4_v2_batch)

    def __init__(
        self,
        time_limit: float = 1.0,
        use_book: bool = True,
        stop_event: Event | None = None,
        max_simulations: int | None = None,
        threads: int = 1,
        adaptive_time: bool = False,
        batch_size: int = 1,
    ) -> None:
        self.time_limit = time_limit
        self.use_book = use_book
        self.stop_event = stop_event
        self.max_simulations = max_simulations
        self.threads = threads
        self.adaptive_time = adaptive_time
        self.batch_size = max(1, batch_size)
        self.clock_budget: tuple[float, float, float, float] | None = None
        self.eval_cache: OrderedDict = OrderedDict()
        self.saved_board: chess.Board | None = None
        self.saved_root: Bt4V2MctsNode | None = None

    def set_clock_budget(self, clock_budget: tuple[float, float, float, float] | None) -> None:
        """Receive (soft_s, hard_s, usable_s, inc_s) from UCI for game-clock searches."""
        self.clock_budget = clock_budget

    def evaluate_board(self, board: chess.Board):
        if self.evaluate is evaluate_bt4_v2 and self.threads != 1:
            return evaluate_bt4_v2(board, threads=self.threads)
        return self.evaluate(board)

    def evaluate_boards(self, boards: list[chess.Board]):
        if self.evaluate_batch is evaluate_bt4_v2_batch and self.evaluate is evaluate_bt4_v2:
            return evaluate_bt4_v2_batch(boards, threads=self.threads)
        return [self.evaluate_board(board) for board in boards]

    def reuse_root(self, board: chess.Board) -> Bt4V2MctsNode | None:
        """Reuse the existing subtree if the opponent played a move we already explored."""
        if self.saved_board is None or self.saved_root is None:
            return None
        if board.halfmove_clock >= 80 or board.is_repetition(2):
            return None
        if not board.move_stack:
            return None

        reply = board.peek()
        if reply not in self.saved_root.children or not self.saved_board.is_legal(reply):
            return None

        self.saved_board.push(reply)
        matches = position_key(self.saved_board) == position_key(board)
        self.saved_board.pop()
        if not matches:
            return None

        reused = self.saved_root.children[reply]
        return reused if reused.expanded else None

    def remember_subtree(self, board: chess.Board, root: Bt4V2MctsNode, chosen_move: chess.Move) -> None:
        """Keep the child subtree under chosen_move for the next turn."""
        child = root.children.get(chosen_move)
        if child is None or not child.expanded:
            self.saved_board = None
            self.saved_root = None
            return
        after = board.copy(stack=False)
        after.push(chosen_move)
        self.saved_board = after
        self.saved_root = child

    def choose_move(self, board: chess.Board) -> chess.Move:
        clock_budget = self.clock_budget
        self.clock_budget = None

        if self.use_book:
            book_move = choose_book_move(board)
            if book_move is not None:
                self.saved_board = None
                self.saved_root = None
                return book_move

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available.")
        if len(legal_moves) == 1:
            self.saved_board = None
            self.saved_root = None
            return legal_moves[0]

        started = time.perf_counter()

        root = self.reuse_root(board)
        if root is None:
            root = Bt4V2MctsNode(prior=1.0)
            run_simulation(root, board, self.evaluate_board, self.eval_cache)
            new_simulations = 1
        else:
            new_simulations = 0

        if self.adaptive_time and clock_budget is not None and self.max_simulations is None:
            # Keep UCI's standard soft budget so middlegames are never starved,
            # extending up to hard_budget only when is_uncertain_v2() triggers.
            soft_budget, hard_budget = clock_budget[0], clock_budget[1]
            soft_expires_at = started + soft_budget
            deadline = make_deadline(hard_budget, self.stop_event)
        else:
            deadline = make_deadline(self.time_limit, self.stop_event)
            soft_expires_at = deadline.expires_at if deadline is not None else None

        next_check = EARLY_STOP_CHECK_EVERY
        while self.max_simulations is None or new_simulations < self.max_simulations:
            try:
                check_time(deadline)
            except SearchTimeout:
                break
            if self.max_simulations is None and soft_expires_at is not None and new_simulations >= next_check:
                next_check = new_simulations + EARLY_STOP_CHECK_EVERY
                if time.perf_counter() >= soft_expires_at:
                    if not is_uncertain_v2(root):
                        break
                elif can_stop_early_v2(root, new_simulations, started, soft_expires_at):
                    break

            if self.batch_size > 1:
                remaining = self.batch_size
                if self.max_simulations is not None:
                    remaining = min(remaining, self.max_simulations - new_simulations)
                added = run_batch_simulations(root, board, self.evaluate_boards, self.eval_cache, remaining)
                if added == 0:
                    run_simulation(root, board, self.evaluate_board, self.eval_cache)
                    added = 1
                new_simulations += added
            else:
                run_simulation(root, board, self.evaluate_board, self.eval_cache)
                new_simulations += 1

            if root.proven != UNKNOWN:
                break

        chosen = best_root_move(root)
        self.remember_subtree(board, root, chosen)
        return chosen
