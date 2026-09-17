"""Static UCI score telemetry for bots that only return a move.

This is deliberately not a search score. It evaluates the position after the
chosen move with the evaluation family used by that bot generation. Tournament
adjudication must not use it.
"""

from __future__ import annotations

import chess

from src.evaluation.fast_evaluation_function import evaluate_fast
from src.evaluation.improved_evaluation_function import evaluate_improved
from src.evaluation.material import evaluate_material
from src.evaluation.pesto_evaluation_function import evaluate_pesto
from src.evaluation.simplified_evaluation_function import evaluate_simplified


# The evaluation family of each bot generation, by bot id. A bot that is not
# listed, for example a neural one, is scored with the latest classical family.
EVALUATION_BY_BOT = {
    "taboun0_1": evaluate_material,
    "taboun0_2": evaluate_material,
    "taboun0_3": evaluate_simplified,
    "taboun0_4": evaluate_simplified,
    "taboun0_5": evaluate_simplified,
    "taboun0_6": evaluate_simplified,
    "taboun0_7": evaluate_simplified,
    "taboun0_8": evaluate_simplified,
    "taboun0_9": evaluate_improved,
    "taboun0_10": evaluate_improved,
    "taboun0_11": evaluate_improved,
    "taboun0_12": evaluate_fast,
    "taboun0_13": evaluate_pesto,
    "taboun0_14": evaluate_pesto,
}


def evaluation_for_bot(bot_name: str):
    return EVALUATION_BY_BOT.get(bot_name, evaluate_pesto)


def score_after_move(
    bot_name: str,
    board: chess.Board,
    move: chess.Move,
) -> tuple[str, int]:
    """Return a UCI ``(kind, value)`` score from the moving side's view."""
    moving_side = board.turn
    position = board.copy(stack=False)
    position.push(move)

    if position.is_checkmate():
        return "mate", 1
    if position.is_game_over(claim_draw=True):
        return "cp", 0

    white_score = evaluation_for_bot(bot_name)(position)
    score = white_score if moving_side == chess.WHITE else -white_score
    return "cp", int(score)
