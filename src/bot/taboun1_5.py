"""Taboun1_5: BT4-lite Chess Transformer with Leela-style MCTS.

Upgrades 1.4's pure neural MCTS with four search improvements from Leela Chess
Zero, keeping the search 100% neural (no alpha-beta or hand-written heuristics):

1. Tree reuse: keeps the subtree beneath the played move and the opponent's
   reply instead of discarding the search tree on every move.
2. Transposition evaluation cache: caches network outputs by Zobrist hash and
   50-move bucket so transpositions within a search skip redundant ONNX calls.
3. WDL + Moves-Left utility and policy-weighted FPU: converts winning positions
   via the shortest mating line and resists as long as possible when losing,
   while scaling exploration dynamically with node visits.
4. Smart early stop: returns immediately when the most-visited move can no
   longer be overtaken before the move deadline, banking time for harder moves.

The ONNX weights are loaded from data/weights/taboun1_5/taboun1_5.onnx on the
first evaluation.
"""

import math
import time
from threading import Event

import chess
import chess.polyglot

from src.bot.taboun1_4 import terminal_value
from src.bot.time_control import SearchTimeout, check_time, make_deadline
from src.evaluation.bt4_evaluation_function import evaluate_bt4
from src.opening.book import choose_book_move

C_PUCT_INIT = 1.5
C_PUCT_FACTOR = 1.0
C_PUCT_BASE = 19652.0
FPU_REDUCTION = 0.30
MLH_WEIGHT = 0.05
MLH_SCALE = 20.0
MIN_EARLY_STOP_SIMS = 64
EARLY_STOP_CHECK_EVERY = 16
MAX_CACHE_ENTRIES = 32_768
UNCERTAIN_VISIT_RATIO = 1.5
MIN_MOVES_LEFT = 12.0
MAX_MOVES_LEFT = 50.0


class Bt4MctsNode:
    """One position in the MCTS tree storing value and remaining-plies averages.

    value_sum is stored from the perspective of the player who moved into this
    node (its parent), so higher q_value() always means a better move to pick.
    moves_left_sum stores the total backed-up remaining plies from this node.
    """

    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.moves_left_sum = 0.0
        self.children: dict[chess.Move, Bt4MctsNode] = {}
        self.expanded = False

    def q_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def moves_left(self) -> float:
        if self.visits == 0:
            return 40.0
        return self.moves_left_sum / self.visits


def position_key(board: chess.Board) -> str:
    """Board, side to move, castling rights and en passant square."""
    return " ".join(board.fen().split()[:4])


def cache_key(board: chess.Board) -> tuple[int, int]:
    """Transposition cache key combining Zobrist hash with a 10-ply 50-move bucket."""
    return chess.polyglot.zobrist_hash(board), min(board.halfmove_clock, 100) // 10


def select_child(node: Bt4MctsNode) -> tuple[chess.Move, Bt4MctsNode]:
    """Choose the child maximizing Leela-style PUCT with Moves-Left utility."""
    c_puct = C_PUCT_INIT + C_PUCT_FACTOR * math.log((node.visits + C_PUCT_BASE + 1.0) / C_PUCT_BASE)
    sqrt_visits = math.sqrt(max(1, node.visits))

    visited_policy = 0.0
    for child in node.children.values():
        if child.visits > 0:
            visited_policy += child.prior

    # node.value_sum is from node's parent's view, so -node.q_value() is node's own view.
    parent_own_q = -node.q_value() if node.visits > 0 else 0.0
    fpu = max(-1.0, parent_own_q - FPU_REDUCTION * math.sqrt(visited_policy))
    parent_m = node.moves_left()

    best_score = -float("inf")
    best_move = None
    best_child = None
    for move, child in node.children.items():
        if child.visits > 0:
            q = child.q_value()
            # Prefer shorter games when winning (q > 0) and longer resistance when losing (q < 0).
            delta_m = max(-1.0, min(1.0, (parent_m - (child.moves_left() + 1.0)) / MLH_SCALE))
            utility = q + MLH_WEIGHT * q * delta_m
        else:
            utility = fpu
        u = c_puct * child.prior * sqrt_visits / (1 + child.visits)
        score = utility + u
        if score > best_score:
            best_score = score
            best_move = move
            best_child = child
    assert best_move is not None and best_child is not None
    return best_move, best_child


def expand_node(node: Bt4MctsNode, priors: dict[chess.Move, float]) -> None:
    """Create one child node per legal move using the policy priors."""
    for move, prior in priors.items():
        node.children[move] = Bt4MctsNode(prior)
    node.expanded = True


def backpropagate(path: list[Bt4MctsNode], leaf_value: float, leaf_moves_left: float) -> None:
    """Propagate leaf value and remaining plies back to the root."""
    score = -leaf_value
    plies = leaf_moves_left
    for node in reversed(path):
        node.visits += 1
        node.value_sum += score
        node.moves_left_sum += plies
        score = -score
        plies += 1.0


def evaluate_cached(
    board: chess.Board,
    evaluate,
    eval_cache: dict,
) -> tuple[dict[chess.Move, float], float, float]:
    """Run the network or reuse a cached evaluation for the same Zobrist position."""
    key = cache_key(board)
    cached = eval_cache.get(key)
    if cached is not None:
        return cached
    priors, wdl, moves_left = evaluate(board)
    value = wdl[2] - wdl[0]  # P(win) - P(loss) in [-1, +1]
    result = (priors, value, moves_left)
    if len(eval_cache) >= MAX_CACHE_ENTRIES:
        eval_cache.clear()
    eval_cache[key] = result
    return result


def run_simulation(
    root: Bt4MctsNode,
    board: chess.Board,
    evaluate,
    eval_cache: dict,
) -> None:
    """Run one MCTS simulation: select, expand/evaluate, and backpropagate."""
    node = root
    path = [root]
    pushed = 0

    try:
        while node.expanded and node.children:
            move, node = select_child(node)
            board.push(move)
            pushed += 1
            path.append(node)

        outcome = terminal_value(board)
        if outcome is not None:
            leaf_value = outcome
            leaf_moves_left = 0.0
        else:
            priors, leaf_value, leaf_moves_left = evaluate_cached(board, evaluate, eval_cache)
            expand_node(node, priors)
    finally:
        for _ in range(pushed):
            board.pop()

    backpropagate(path, leaf_value, leaf_moves_left)


def top_two_children(root: Bt4MctsNode) -> tuple[Bt4MctsNode, Bt4MctsNode | None]:
    """Return the two most-visited root children."""
    best = None
    second = None
    for child in root.children.values():
        if best is None or child.visits > best.visits:
            second = best
            best = child
        elif second is None or child.visits > second.visits:
            second = child
    assert best is not None
    return best, second


def can_stop_early(
    root: Bt4MctsNode,
    new_simulations: int,
    started: float,
    expires_at: float,
) -> bool:
    """True when the leading move cannot realistically be overtaken before the deadline."""
    best, second = top_two_children(root)
    if best.visits >= 4 and best.q_value() >= 0.999 and best.moves_left() <= 0.1:
        return True  # proven immediate checkmate
    if second is None:
        return True
    if new_simulations < MIN_EARLY_STOP_SIMS:
        return False

    now = time.perf_counter()
    elapsed = max(1e-6, now - started)
    remaining_time = max(0.0, expires_at - now)
    remaining_sims = remaining_time * (new_simulations / elapsed)
    return best.visits > second.visits + remaining_sims * 0.9 and best.q_value() >= second.q_value() - 0.02


def is_uncertain(root: Bt4MctsNode) -> bool:
    """True when the top two root moves are still close enough to justify extra time."""
    best, second = top_two_children(root)
    if second is None:
        return False
    if best.visits < second.visits * UNCERTAIN_VISIT_RATIO:
        return True
    return best.q_value() < second.q_value() - 0.02


def adaptive_soft_budget(
    root: Bt4MctsNode,
    clock_budget: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Adjust soft budget using the Transformer's predicted remaining plies."""
    _, hard_budget, usable_clock, increment = clock_budget
    expected_moves = max(MIN_MOVES_LEFT, min(MAX_MOVES_LEFT, root.moves_left() * 0.5))
    target = usable_clock / expected_moves + increment * 0.8
    soft_budget = min(hard_budget, max(0.001, target))
    return soft_budget, hard_budget


def best_root_move(root: Bt4MctsNode) -> chess.Move:
    """Pick the most-visited move at the root, breaking ties by value, speed and prior."""
    best_move = None
    best_key = (-1, -float("inf"), -float("inf"), -float("inf"))
    for move, child in root.children.items():
        q = child.q_value()
        speed_tiebreak = -child.moves_left() if q > 0.0 else child.moves_left()
        key = (child.visits, q, speed_tiebreak, child.prior)
        if key > best_key:
            best_key = key
            best_move = move
    assert best_move is not None
    return best_move


class Taboun1_5:
    """BT4-lite Chess Transformer (Smolgen + WDL + MLH) with Leela-style MCTS."""

    lineage = "neural"

    uci_options = {"Threads": "threads", "AdaptiveTime": "adaptive_time"}

    evaluate = staticmethod(evaluate_bt4)

    def __init__(
        self,
        time_limit: float = 1.0,
        use_book: bool = True,
        stop_event: Event | None = None,
        max_simulations: int | None = None,
        threads: int = 1,
        adaptive_time: bool = False,
    ) -> None:
        self.time_limit = time_limit
        self.use_book = use_book
        self.stop_event = stop_event
        self.max_simulations = max_simulations
        self.threads = threads
        self.adaptive_time = adaptive_time
        self.clock_budget: tuple[float, float, float, float] | None = None
        self.eval_cache: dict[tuple[int, int], tuple] = {}
        self.saved_board: chess.Board | None = None
        self.saved_root: Bt4MctsNode | None = None

    def set_clock_budget(self, clock_budget: tuple[float, float, float, float] | None) -> None:
        """Receive (soft_s, hard_s, usable_s, inc_s) from UCI for game-clock searches."""
        self.clock_budget = clock_budget

    def evaluate_board(self, board: chess.Board):
        if self.evaluate is evaluate_bt4 and self.threads != 1:
            return evaluate_bt4(board, threads=self.threads)
        return self.evaluate(board)

    def reuse_root(self, board: chess.Board) -> Bt4MctsNode | None:
        """Reuse the existing subtree if the opponent played a move we already explored."""
        if self.saved_board is None or self.saved_root is None:
            return None
        if board.halfmove_clock >= 80 or board.is_repetition(2):
            return None
        if not board.move_stack:
            return None

        reply = board.peek()
        if reply not in self.saved_root.children:
            return None
        if not self.saved_board.is_legal(reply):
            return None

        self.saved_board.push(reply)
        matches = position_key(self.saved_board) == position_key(board)
        self.saved_board.pop()
        if not matches:
            return None

        reused = self.saved_root.children[reply]
        return reused if reused.expanded else None

    def remember_subtree(self, board: chess.Board, root: Bt4MctsNode, chosen_move: chess.Move) -> None:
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
            root = Bt4MctsNode(prior=1.0)
            run_simulation(root, board, self.evaluate_board, self.eval_cache)
            new_simulations = 1
        else:
            new_simulations = 0

        if self.adaptive_time and clock_budget is not None and self.max_simulations is None:
            soft_budget, hard_budget = adaptive_soft_budget(root, clock_budget)
            soft_expires_at = started + soft_budget
            deadline = make_deadline(hard_budget, self.stop_event)
        else:
            deadline = make_deadline(self.time_limit, self.stop_event)
            soft_expires_at = deadline.expires_at if deadline is not None else None

        while self.max_simulations is None or new_simulations < self.max_simulations:
            try:
                check_time(deadline)
            except SearchTimeout:
                break
            if (
                self.max_simulations is None
                and soft_expires_at is not None
                and new_simulations > 0
                and new_simulations % EARLY_STOP_CHECK_EVERY == 0
            ):
                if time.perf_counter() >= soft_expires_at:
                    if not is_uncertain(root):
                        break
                elif can_stop_early(root, new_simulations, started, soft_expires_at):
                    break
            run_simulation(root, board, self.evaluate_board, self.eval_cache)
            new_simulations += 1

        chosen = best_root_move(root)
        self.remember_subtree(board, root, chosen)
        return chosen
