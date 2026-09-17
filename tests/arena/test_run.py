from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.arena.run import Plan, describe, execute
from src.arena.run_tournament import DEFAULT_OPENINGS, GAUNTLET, BaseRun, TournamentConfig


def plan(base: BaseRun | None = None) -> Plan:
    names = ("taboun0_14", "taboun0_1", "taboun0_2") if base else ("taboun0_1", "taboun0_2")
    config = TournamentConfig(
        bot_names=names,
        openings_path=DEFAULT_OPENINGS,
        rounds=2,
        concurrency=1,
        time_control="1+0.01",
        seed=1,
        max_moves=50,
        time_margin_ms=100,
        python_executable=Path(sys.executable),
        use_affinity=False,
        tournament=GAUNTLET if base else "roundrobin",
        seeds=1 if base else 0,
    )
    return Plan(
        run_id="arena-test",
        config=config,
        base=base,
        fastchess=Path("/usr/local/bin/fastchess"),
        ordo=Path("/usr/local/bin/ordo"),
        anchor="taboun0_2",
        anchor_rating=1000.0,
        commit="0123456789abcdef",
    )


def fake_play(status: str = "complete", games: int = 4):
    def step(config, executable, run_id, *, base, runs_dir, output):
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True)
        output.write(b"Started game 1 of 4\n")
        pgn = "".join(f'[Event "g{i}"]\n[Result "1-0"]\n\n1-0\n\n' for i in range(games))
        (run_dir / ("played.pgn" if base else "games.pgn")).write_text(pgn, encoding="utf-8")
        return {"status": status, "return_code": 0 if status == "complete" else 3}

    return step


class ExecuteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.state_path = root / "runner-state.json"
        self.logs_dir = root / "runner-logs"
        self.runs_dir = root / "runs"
        self.calls: list[str] = []

    def tearDown(self) -> None:
        self.directory.cleanup()

    def state(self) -> dict:
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def run_pipeline(self, play_step, rank_step=None, publish_step=None):
        def rank(run_dir, ordo, *, anchor, anchor_rating):
            self.calls.append("rank")
            self.assertEqual(anchor, "taboun0_2")

        def publish(run_id, data_root, bots_path):
            self.calls.append("publish")
            return {"run_id": run_id}

        return execute(
            plan(),
            state_path=self.state_path,
            logs_dir=self.logs_dir,
            runs_dir=self.runs_dir,
            play_step=play_step,
            rank_step=rank_step or rank,
            publish_step=publish_step or publish,
            progress_seconds=0.01,
            echo=lambda line: None,
        )

    def test_publishes_and_reports_every_phase(self) -> None:
        latest = self.run_pipeline(fake_play())
        self.assertEqual(latest, {"run_id": "arena-test"})
        self.assertEqual(self.calls, ["rank", "publish"])
        state = self.state()
        self.assertEqual(state["state"], "published")
        self.assertEqual(state["runner"], "manual")
        self.assertEqual(state["run_id"], "arena-test")
        self.assertEqual(state["head"], "0123456789abcdef")
        self.assertEqual(state["games_total"], 4)
        self.assertEqual(state["games_done"], 4)
        self.assertIsNone(state["phase"])
        self.assertIsNotNone(state["finished_at"])
        self.assertIn("Started game", (self.logs_dir / "arena-test.log").read_text(encoding="utf-8"))

    def test_a_failed_tournament_stops_before_ranking(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_pipeline(fake_play(status="failed"))
        self.assertEqual(self.calls, [])
        state = self.state()
        self.assertEqual(state["state"], "failed")
        self.assertIn("code 3", state["error"])
        self.assertIn("Started game", state["log_tail"])

    def test_a_failed_publication_is_recorded_and_raised(self) -> None:
        def publish(run_id, data_root, bots_path):
            raise ValueError("ranking and PGN participants differ")

        with self.assertRaises(ValueError):
            self.run_pipeline(fake_play(), publish_step=publish)
        state = self.state()
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["error"], "ranking and PGN participants differ")

    def test_description_names_the_shape_and_the_inheritance(self) -> None:
        text = describe(plan())
        self.assertIn("round robin", text)
        self.assertIn("4 games", text)
        base = BaseRun("arena-0", Path("/nowhere"), {"publication": {"total_games": 300}}, ("taboun0_1", "taboun0_2"))
        text = describe(plan(base))
        self.assertIn("gauntlet of 1 new bot", text)
        self.assertIn("inherits 300 games from arena-0", text)


if __name__ == "__main__":
    unittest.main()
