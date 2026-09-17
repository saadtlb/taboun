from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from src.arena.run_sprt import build_sprt_command, engine_names, parse_options, read_decision


class SprtCommandTests(unittest.TestCase):
    def test_command_is_paired_bounded_and_uses_equal_resources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = build_sprt_command(
                Path("/usr/local/bin/fastchess"),
                candidate="taboun0_12",
                baseline="taboun0_11",
                python=Path(sys.executable),
                openings=root / "openings.pgn",
                run_dir=root,
                time_control="60+0.6",
                concurrency=4,
                max_pairs=500,
                seed=20260814,
                elo0=0,
                elo1=5,
                alpha=0.05,
                beta=0.05,
                max_moves=200,
                resume=False,
            )
        self.assertEqual(command.count("-engine"), 2)
        self.assertIn("args=-m src.uci taboun0_12 --no-book", command)
        self.assertIn("args=-m src.uci taboun0_11 --no-book", command)
        self.assertIn("tc=60+0.6", command)
        self.assertIn("-repeat", command)
        self.assertIn("-sprt", command)
        self.assertIn("model=normalized", command)
        self.assertIn("500", command)
        self.assertNotIn("-draw", command)
        self.assertNotIn("-resign", command)

    def test_options_reach_each_engine_and_name_the_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = build_sprt_command(
                Path("/usr/local/bin/fastchess"),
                candidate="taboun0_14",
                baseline="taboun0_14",
                python=Path(sys.executable),
                openings=root / "openings.pgn",
                run_dir=root,
                time_control="10+0.1",
                concurrency=2,
                max_pairs=500,
                seed=1,
                elo0=0,
                elo1=5,
                alpha=0.05,
                beta=0.05,
                max_moves=200,
                resume=False,
                candidate_options={},
                baseline_options={"NullMove": "false", "SyzygyPath": "/tables"},
            )
        self.assertIn("name=taboun0_14-candidate", command)
        self.assertIn("name=taboun0_14-baseline", command)
        self.assertEqual(command.count("args=-m src.uci taboun0_14 --no-book"), 2)
        baseline_start = command.index("name=taboun0_14-baseline")
        self.assertIn("option.NullMove=false", command[baseline_start:])
        self.assertIn("option.SyzygyPath=/tables", command[baseline_start:])
        self.assertNotIn("option.NullMove=false", command[:baseline_start])

    def test_option_parsing_and_engine_names(self) -> None:
        self.assertEqual(parse_options(["NullMove=false", " LMR = true "]), {"NullMove": "false", "LMR": "true"})
        self.assertEqual(parse_options(None), {})
        with self.assertRaises(ValueError):
            parse_options(["NullMove"])
        self.assertEqual(engine_names("taboun0_14", "taboun0_13"), ("taboun0_14", "taboun0_13"))
        self.assertEqual(engine_names("taboun0_14", "taboun0_14"), ("taboun0_14-candidate", "taboun0_14-baseline"))

    def test_decision_is_explicit(self) -> None:
        self.assertEqual(read_decision(["SPRT: H1 was accepted"]), "h1_accepted")
        self.assertEqual(read_decision(["SPRT: H0 was accepted"]), "h0_accepted")
        self.assertEqual(read_decision(["SPRT still running"]), "inconclusive_at_limit")


if __name__ == "__main__":
    unittest.main()
