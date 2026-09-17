# Arena modules

Each file has one job:

- `build_openings.py` creates a deterministic paired-opening suite from the
  Polyglot book.
- `run.py` plays, ranks and publishes one run with a single command, and
  keeps the website's state file up to date while it works.
- `run_tournament.py` launches fastchess, as a round robin or as a gauntlet of
  new bots against a published run, and records the exact run conditions in
  `manifest.json`.
- `ranking.py` calculates a relative rating list from a completed PGN with
  Ordo.
- `publish.py` validates a run and builds the read-only bundle consumed by the
  website.
- `run_sprt.py` runs a bounded candidate-versus-baseline acceptance test, with
  UCI options per side so a bot can be measured against itself.

Everything runs from the repository root with `python -m src.arena.<module>`.
Each engine is started by fastchess as `python -m src.uci <bot> --no-book`
with the repository as working directory.

## Principles

- Same clock for every bot, one thread per engine, mirrored opening pairs,
  internal books disabled.
- A tournament refuses to start from a dirty worktree, because the manifest
  records the commit that played.
- Ratings are relative to this pool: `taboun0_2` is fixed at 1000 as the
  origin, and the 95% margins from Ordo's simulations are published with them.
  `--anchor` changes the origin; the choice is recorded in `ranking.json`.
- A bot without a single point has an undefined rating. `ranking.py` lists it
  under `unrated`, removes its games from the fit, and repeats until every
  rated bot has scored. `taboun0_1` ends up there at real time controls.
- No adjudication by score: the UCI `info score` is a static evaluation, not
  a search result.
- A published run is immutable. Rerun under a new ID instead of editing.
- A tournament never resumes. fastchess drops its saved state beyond two
  engines and would replay the schedule while appending to the same PGN. An
  interrupted tournament is played again under a new run id.
- Old bots are frozen, so their games stay valid. A new bot does not need the
  whole pool to play again: a gauntlet plays it against the published pool and
  inherits the published games, and Ordo rates everyone on the union.

## Complete workflow

One command plays the tournament, builds the ranking and publishes the run.
It refuses a dirty worktree, prints its plan, then reports progress every
thirty seconds and writes `data/arena/runner-state.json` for the website.

```bash
python3 -m src.arena.run --official \
  --fastchess ~/.local/bin/fastchess --ordo ~/.local/bin/ordo \
  --python /path/to/venv/bin/python
```

Without `--official` the run is a pilot of ten openings. `--bots` restricts a
round robin to a list. `--dry-run` prints the plan and the fastchess command.

A new bot usually joins by a gauntlet instead of a full round robin. It plays
every participant of the latest published run, new bots also play each other,
and the run inherits the published games:

```bash
python3 -m src.arena.run --official --new taboun0_14 \
  --fastchess ~/.local/bin/fastchess --ordo ~/.local/bin/ordo \
  --python /path/to/venv/bin/python
```

The gauntlet needs the same clock, the same number of openings and the same
opening suite as the run it builds on, `--base` names another published run.
Its own games stay in `played.pgn`, `games.pgn` holds the inherited games then
the new ones, and `manifest.json` records the base run under `inherits`. The
ranking and the publication read `games.pgn` and see one complete run.

Each tournament copies its opening suite into its own run directory. This copy
is the file used by fastchess and makes the run self-contained. The three steps
can still be run one at a time:

```bash
python3 -m src.arena.run_tournament --official --fastchess ~/.local/bin/fastchess \
  --python /path/to/venv/bin/python --run-id 2026-08-14-pilot
python3 -m src.arena.ranking 2026-08-14-pilot --ordo ~/.local/bin/ordo
python3 -m src.arena.publish 2026-08-14-pilot
```

Publication validates every PGN move and every W/D/L total, creates the
per-game JSON files, then atomically updates `data/arena/latest.json`.

## State file

`data/arena/runner-state.json` tells the website and the monitor what the
arena is doing. `state` is `running`, `published` or `failed`, `phase` is
`tournament`, `ranking` or `publish` while running, `games_done` and
`games_total` count the games of this run, `error` and `log_tail` explain a
failure. fastchess's console output goes to `data/arena/runner-logs/<run-id>.log`.

## Published bundle

```text
data/arena/latest.json          # schema_version, run_id, published_at
data/arena/runs/<run-id>/
├── manifest.json               # settings, commit, tools, hardware, command, checksums, inherits
├── ranking.json                # rating list for the site, with margins and CFS
├── ranking.csv                 # same list for humans and spreadsheets
├── bots.json                   # copy of data/bots.json at publication time
├── games.pgn                   # canonical complete PGN, inherited games first in a gauntlet
├── played.pgn                  # the games of this run alone, gauntlets only
├── games/
│   ├── index.json              # id, colours, result, opening, termination
│   └── game-000001.json        # UCI/SAN moves and headers for the replay
└── openings.pgn                # the opening suite actually played
```

The website reads exactly this layout (`geheim-land/apps/taboun_chess_bot/arena`).
Any schema change is made here first, tested on a temporary bundle, then
supported on the site before the next run is published. `manifest.json`
carries `schema_version` for that purpose.

## Bot acceptance

A new version first plays the previous accepted version under identical
conditions and paired colors:

```bash
python3 -m src.arena.run_sprt taboun0_14 taboun0_13 \
  --fastchess ~/.local/bin/fastchess --python /path/to/venv/bin/python
```

The defaults test normalized Elo hypotheses H0 = 0 and H1 = +5 with
alpha = beta = 0.05, up to 500 opening pairs (1000 games). The bound prevents
an undecided test from running forever. Accepting H1 is evidence of a gain in
these conditions, not permission to skip the publication of a run.

One technique can be measured alone by playing a bot against itself with a
UCI option switched off on one side. The engines are then named after their
role, `taboun0_14-candidate` and `taboun0_14-baseline`:

```bash
python3 -m src.arena.run_sprt taboun0_14 taboun0_14 --baseline-option NullMove=false \
  --tc 10+0.1 --fastchess ~/.local/bin/fastchess --python /path/to/venv/bin/python
```
