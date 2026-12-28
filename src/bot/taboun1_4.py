"""Taboun1_4: Chess Transformer (policy + value) guided Monte Carlo Tree Search.

Replaces classical alpha-beta search with pure neural-guided MCTS (PUCT), in
the style of AlphaZero and Leela Chess Zero:

- Each leaf evaluation calls the Chess Transformer once to obtain both a prior
  probability for every legal move and a position value in [-1, +1].
- Selection walks the tree picking the move that maximizes Q + U (PUCT), using
  a First Play Urgency penalty for unvisited moves so the search focuses its
  budget on moves the policy rates highly.
- Terminal positions (checkmate, stalemate, insufficient material, 50-move rule
  and threefold repetition) return exact outcomes without calling the network.
- At the end of the move budget, the most-visited root move is played.

The ONNX weights are loaded from data/weights/taboun1_4/taboun1_4.onnx on the
first evaluation.
"""

import math
from threading import Event

import chess

from src.bot.time_control import SearchTimeout, check_time, make_deadline
from src.evaluation.transformer_evaluation_function import evaluate_transformer
from src.opening.book import choose_book_move

C_PUCT = 1.5
FPU_REDUCTION = 0.25


class MctsNode:
    """One position in the search tree.

    value_sum stores the total backed-up value from the perspective of the
    player who moved into this node (its parent), so higher q_value() always
    means a better move for the parent to pick.
    """

    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: dict[chess.Move, MctsNode] = {}
        self.expanded = False

    def q_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits


def terminal_value(board: chess.Board) -> float | None:
    """Exact outcome in [-1, +1] for the side to move if the game is over, else None."""
    if not any(board.legal_moves):
        return -1.0 if board.is_check() else 0.0
    if board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3):
        return 0.0
    return None


def select_child(node: MctsNode, c_puct: float) -> tuple[chess.Move, MctsNode]:
    """Choose the child maximizing PUCT score Q + c_puct * P * sqrt(N) / (1 + n)."""
    sqrt_visits = math.sqrt(max(1, node.visits))
    # node.value_sum is from node's parent's view, so -node.q_value() is node's own view.
    parent_own_q = -node.q_value() if node.visits > 0 else 0.0
    fpu = max(-1.0, parent_own_q - FPU_REDUCTION)

    best_score = -float("inf")
    best_move = None
    best_child = None
    for move, child in node.children.items():
        q = child.q_value() if child.visits > 0 else fpu
        u = c_puct * child.prior * sqrt_visits / (1 + child.visits)
        score = q + u
        if score > best_score:
            best_score = score
            best_move = move
            best_child = child
    assert best_move is not None and best_child is not None
    return best_move, best_child


def expand_node(node: MctsNode, priors: dict[chess.Move, float]) -> None:
    """Create one child node per legal move using the policy priors."""
    for move, prior in priors.items():
        node.children[move] = MctsNode(prior)
    node.expanded = True


def backpropagate(path: list[MctsNode], leaf_value: float) -> None:
    """Propagate a leaf evaluation (for leaf's side to move) back to the root."""
    # Each node stores value from its parent's perspective, opposite to the leaf's turn.
    score = -leaf_value
    for node in reversed(path):
        node.visits += 1
        node.value_sum += score
        score = -score


def run_simulation(
    root: MctsNode,
    board: chess.Board,
    evaluate,
    c_puct: float,
) -> None:
    """Run one MCTS simulation: select, expand/evaluate, and backpropagate."""
    node = root
    path = [root]
    pushed = 0

    try:
        while node.expanded and node.children:
            move, node = select_child(node, c_puct)
            board.push(move)
            pushed += 1
            path.append(node)

        outcome = terminal_value(board)
        if outcome is not None:
            leaf_value = outcome
        else:
            priors, leaf_value = evaluate(board)
            expand_node(node, priors)
    finally:
        for _ in range(pushed):
            board.pop()

    backpropagate(path, leaf_value)


def best_root_move(root: MctsNode) -> chess.Move:
    """Pick the most-visited move at the root, breaking ties by value then prior."""
    best_move = None
    best_key = (-1, -float("inf"), -float("inf"))
    for move, child in root.children.items():
        key = (child.visits, child.q_value(), child.prior)
        if key > best_key:
            best_key = key
            best_move = move
    assert best_move is not None
    return best_move


class Taboun1_4:
    """Chess Transformer policy + value network searched with MCTS (PUCT)."""

    lineage = "neural"

    evaluate = staticmethod(evaluate_transformer)

    def __init__(
        self,
        time_limit: float = 1.0,
        use_book: bool = True,
        stop_event: Event | None = None,
        max_simulations: int | None = None,
    ) -> None:
        self.time_limit = time_limit
        self.use_book = use_book
        self.stop_event = stop_event
        self.max_simulations = max_simulations

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self.use_book:
            book_move = choose_book_move(board)
            if book_move is not None:
                return book_move

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available.")
        if len(legal_moves) == 1:
            return legal_moves[0]

        deadline = make_deadline(self.time_limit, self.stop_event)
        root = MctsNode(prior=1.0)
        # Always expand the root at least once so a policy move is available even on tiny budgets.
        run_simulation(root, board, self.evaluate, C_PUCT)

        simulations = 1
        while self.max_simulations is None or simulations < self.max_simulations:
            try:
                check_time(deadline)
            except SearchTimeout:
                break
            run_simulation(root, board, self.evaluate, C_PUCT)
            simulations += 1

        return best_root_move(root)
