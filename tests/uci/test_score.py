from __future__ import annotations

import unittest

import chess

from src.bot import BOT_REGISTRY
from src.evaluation.pesto_evaluation_function import evaluate_pesto
from src.uci.score import EVALUATION_BY_BOT, evaluation_for_bot, score_after_move


class StaticScoreTests(unittest.TestCase):
    def test_score_uses_the_moving_side_point_of_view(self) -> None:
        white = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
        black = chess.Board("4k3/4q3/8/8/8/8/8/4K3 b - - 0 1")
        self.assertGreater(score_after_move("taboun0_2", white, chess.Move.from_uci("e1d1"))[1], 0)
        self.assertGreater(score_after_move("taboun0_2", black, chess.Move.from_uci("e8d8"))[1], 0)

    def test_checkmate_is_reported_as_mate(self) -> None:
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        self.assertEqual(score_after_move("taboun0_12", board, chess.Move.from_uci("f7f8")), ("mate", 1))

    def test_every_bot_has_an_evaluation_family_and_unknown_bots_get_pesto(self) -> None:
        classical = {bot_id for bot_id, cls in BOT_REGISTRY.items() if cls.lineage == "classical"}
        self.assertEqual(set(EVALUATION_BY_BOT), classical)
        self.assertIs(evaluation_for_bot("taboun1_0"), evaluate_pesto)
        self.assertIs(evaluation_for_bot("taboun1_1"), evaluate_pesto)


if __name__ == "__main__":
    unittest.main()
