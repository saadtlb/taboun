from __future__ import annotations

import unittest

import chess

from src.bot import BOT_ID, BOT_REGISTRY, display_name, lineage_of


class RegistryTests(unittest.TestCase):
    def test_every_id_follows_the_lineage_and_number_shape(self) -> None:
        for bot_id in BOT_REGISTRY:
            with self.subTest(bot=bot_id):
                self.assertRegex(bot_id, BOT_ID)

    def test_every_bot_declares_its_lineage(self) -> None:
        expected_by_prefix = {"0": "classical", "1": "neural"}
        for bot_id, bot_class in BOT_REGISTRY.items():
            with self.subTest(bot=bot_id):
                match = BOT_ID.match(bot_id)
                assert match is not None
                expected = expected_by_prefix[match.group(1)]
                self.assertEqual(bot_class.lineage, expected)
                self.assertEqual(lineage_of(bot_id), expected)

    def test_display_name_reads_the_lineage_and_the_number(self) -> None:
        self.assertEqual(display_name("taboun0_1"), "Taboun 0.1")
        self.assertEqual(display_name("taboun0_14"), "Taboun 0.14")
        self.assertEqual(display_name("taboun1_0"), "Taboun 1.0")
        self.assertEqual(display_name("stockfish"), "stockfish")

    def test_every_bot_accepts_a_time_limit(self) -> None:
        for bot_id, bot_class in BOT_REGISTRY.items():
            with self.subTest(bot=bot_id):
                bot = bot_class(time_limit=0.01)
                self.assertIn(bot.choose_move(chess.Board()), chess.Board().legal_moves)


if __name__ == "__main__":
    unittest.main()
