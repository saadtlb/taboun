from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.arena.publish import sha256_file
from src.arena.run_tournament import (
    DEFAULT_OPENINGS,
    GAUNTLET,
    OFFICIAL_ROUNDS,
    REPO_ROOT,
    BaseRun,
    TournamentConfig,
    build_fastchess_command,
    check_base_compatibility,
    gauntlet_bots,
    load_base_run,
    merge_inherited_games,
    opening_count,
    planned_games,
    select_bots,
)


def config(**changes) -> TournamentConfig:
    base = TournamentConfig(
        bot_names=("taboun0_11", "taboun0_12"),
        openings_path=DEFAULT_OPENINGS,
        rounds=10,
        concurrency=4,
        time_control="60+0.6",
        seed=20260814,
        max_moves=200,
        time_margin_ms=100,
        python_executable=Path(sys.executable),
        use_affinity=True,
    )
    return replace(base, **changes)


def base_run(participants=("taboun0_1", "taboun0_2", "taboun0_3"), **manifest_changes) -> BaseRun:
    manifest = {
        "run_id": "base",
        "openings_sha256": sha256_file(DEFAULT_OPENINGS),
        "games_sha256": "abc",
        "settings": {"time_control": "60+0.6", "rounds": 10, "max_moves": 200},
        "publication": {"total_games": 300},
    }
    manifest.update(manifest_changes)
    return BaseRun("base", Path("/nowhere"), manifest, tuple(participants))


class TournamentCommandTests(unittest.TestCase):
    def test_command_uses_mirrored_openings_and_disables_books(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            command = build_fastchess_command(Path("/usr/local/bin/fastchess"), config(), Path(directory))

        self.assertIn("-repeat", command)
        self.assertIn("-use-affinity", command)
        self.assertIn("tc=60+0.6", command)
        self.assertIn("args=-m src.uci taboun0_11 --no-book", command)
        self.assertIn("args=-m src.uci taboun0_12 --no-book", command)
        self.assertIn(f"dir={REPO_ROOT}", command)
        self.assertIn("roundrobin", command)
        self.assertNotIn("-seeds", command)
        # No resume: fastchess never reads a saved state file.
        self.assertFalse(any(token.startswith("file=") and token.endswith("fastchess.json") for token in command))
        self.assertNotIn("-draw", command)
        self.assertNotIn("-resign", command)

    def test_gauntlet_lists_the_new_bots_first_as_seeds(self) -> None:
        gauntlet = config(bot_names=("taboun0_14", "taboun0_1", "taboun0_2"), tournament=GAUNTLET, seeds=1)
        with tempfile.TemporaryDirectory() as directory:
            command = build_fastchess_command(Path("/usr/local/bin/fastchess"), gauntlet, Path(directory))
        self.assertIn("gauntlet", command)
        self.assertEqual(command[command.index("-seeds") + 1], "1")
        names = [token for token in command if token.startswith("name=")]
        self.assertEqual(names[0], "name=taboun0_14")

    def test_planned_games_count_every_pairing_twice_per_round(self) -> None:
        self.assertEqual(planned_games(config(bot_names=tuple(f"b{i}" for i in range(13)), rounds=100)), 15600)
        one_new = config(bot_names=tuple(f"b{i}" for i in range(14)), rounds=100, tournament=GAUNTLET, seeds=1)
        self.assertEqual(planned_games(one_new), 2600)
        two_new = config(bot_names=tuple(f"b{i}" for i in range(15)), rounds=100, tournament=GAUNTLET, seeds=2)
        self.assertEqual(planned_games(two_new), 100 * 2 * (2 * 13 + 1))

    def test_bot_selection_is_validated(self) -> None:
        self.assertEqual(select_bots("taboun0_12, taboun0_11"), ("taboun0_12", "taboun0_11"))
        with self.assertRaises(ValueError):
            select_bots("taboun0_12")
        with self.assertRaises(ValueError):
            select_bots("taboun0_12,unknown")

    def test_gauntlet_bots_follow_the_base_run(self) -> None:
        names, seeds = gauntlet_bots("taboun0_14", base_run())
        self.assertEqual(names, ("taboun0_14", "taboun0_1", "taboun0_2", "taboun0_3"))
        self.assertEqual(seeds, 1)
        names, seeds = gauntlet_bots("taboun0_14,taboun0_13", base_run())
        self.assertEqual(names[:2], ("taboun0_14", "taboun0_13"))
        self.assertEqual(seeds, 2)
        with self.assertRaises(ValueError):
            gauntlet_bots("taboun0_2", base_run())
        with self.assertRaises(ValueError):
            gauntlet_bots("taboun0_14", base_run(participants=("taboun0_1", "ghost")))

    def test_base_run_must_share_the_conditions(self) -> None:
        check_base_compatibility(base_run(), config())
        with self.assertRaises(ValueError):
            check_base_compatibility(base_run(), config(time_control="10+0.1"))
        with self.assertRaises(ValueError):
            check_base_compatibility(base_run(), config(rounds=100))
        with self.assertRaises(ValueError):
            check_base_compatibility(base_run(openings_sha256="other"), config())

    def test_load_base_run_reads_latest_and_checks_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "runs" / "arena-1"
            run_dir.mkdir(parents=True)
            games = run_dir / "games.pgn"
            games.write_text('[Event "x"]\n[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n1-0\n', encoding="utf-8")
            manifest = {"run_id": "arena-1", "games_sha256": sha256_file(games), "publication": {"total_games": 1}}
            (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (run_dir / "bots.json").write_text(json.dumps({"bots": [{"id": "a"}, {"id": "b"}]}), encoding="utf-8")
            (root / "latest.json").write_text(json.dumps({"run_id": "arena-1"}), encoding="utf-8")

            base = load_base_run(None, root)
            self.assertEqual(base.run_id, "arena-1")
            self.assertEqual(base.participants, ("a", "b"))

            games.write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_base_run("arena-1", root)

            manifest.pop("publication")
            (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_base_run("arena-1", root)

    def test_inherited_games_come_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inherited = root / "inherited.pgn"
            played = root / "played.pgn"
            target = root / "games.pgn"
            inherited.write_text('[Event "old"]\n[Result "1-0"]\n\n1-0', encoding="utf-8")
            played.write_text('[Event "new"]\n[Result "0-1"]\n\n0-1\n', encoding="utf-8")
            merge_inherited_games(inherited, played, target)
            text = target.read_text(encoding="utf-8")
        self.assertLess(text.index('[Event "old"]'), text.index('[Event "new"]'))
        self.assertIn("1-0\n\n[Event", text)

    def test_official_opening_file_matches_the_official_size(self) -> None:
        # One opening per official round: the suite and the constant move together.
        self.assertEqual(opening_count(DEFAULT_OPENINGS), OFFICIAL_ROUNDS)


if __name__ == "__main__":
    unittest.main()
