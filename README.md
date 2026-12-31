# taboun

taboun is a series of chess bots. The first one plays random moves. Each following version keeps what the previous one does and adds one improvement, such as looking further ahead, judging positions better or managing its clock. All versions are kept side by side, so you can see what each idea changes.

You can play against any version, watch two of them play each other, or let them all compete in a tournament. The results are published on a public arena, [geheim.land](https://geheim.land/apps/taboun-chess-bot/arena), where every game can be replayed.

The whole project is written to be read. Each version is one small file, and every tournament can be reproduced.

## Versions

Versions come in lineages. The 0.x lineage is classical, hand-written search and evaluation, one idea per version. The 1.x lineage learns from data instead of relying on hand-written heuristics: 1.1 starts it with a small network trained on positions scored by Stockfish, 1.2 moves to a two-perspective NNUE with phase buckets, 1.3 adds king buckets with horizontal mirroring, lazy incremental updates and self-play training, 1.4 replaces both NNUE and alpha-beta with an 8-layer Chess Transformer (policy + value) searched with pure neural MCTS (PUCT), 1.5 upgrades to a 10-layer BT4-lite Transformer (dynamic Smolgen attention, SwiGLU, WDL and Moves-Left heads, QInt8 ONNX) with Leela-style MCTS (tree reuse, transposition cache, Moves-Left utility, early stop), and 1.6 distills a 15-layer 28.4M Teacher trained with Muon, 128-bin HL-Gauss value and uncertainty on 28 million deep Lichess, puzzle and Stockfish DAgger positions into a CPU-fast 10-layer Student searched with 2-fold repetition detection, an exact checkmate solver and dominance-safe LCB. A bot's id is its lineage and its number, `taboun0_14` for version 0.14, and its file, its class and its card carry the same name.

| Version | Change | What it does |
| --- | --- | --- |
| 0.1 | Random legal move | The baseline. Everyone has to beat it. |
| 0.2 | Minimax with material counting | Looks two moves ahead and counts the pieces. |
| 0.3 | Piece-square tables | Learns that a knight in the centre is worth more than one in the corner. |
| 0.4 | Alpha-beta pruning | Skips the branches that cannot change the result, and reaches three plies. |
| 0.5 | Move ordering | Looks at captures and checks first, which makes pruning far more effective. |
| 0.6 | Quiescence search | Follows capture sequences to the end before judging a position. |
| 0.7 | Transposition table | Remembers positions it has already analysed. |
| 0.8 | Iterative deepening | Searches one ply, then two, then three, and reuses what it learnt each time. |
| 0.9 | Improved evaluation | Adds mobility, the bishop pair, pawn structure and king safety. |
| 0.10 | Time management | Stops when its time is up and keeps the best move found so far. |
| 0.11 | Opening book | Plays the first moves from the Komodo book. |
| 0.12 | Mate distance and a smarter table | Prefers the fastest mate and stores the best move of every position. |
| 0.13 | PeSTO evaluation | Replaces the hand-written evaluation by tables tuned automatically and blended by game phase. |
| 0.14 | Modern search | Killer moves, history heuristic, null move pruning, principal variation search with aspiration windows, late move reductions, futility pruning and optional Syzygy tablebases. Each technique has a switch. |
| 1.1 | Learned evaluation | Keeps 0.14's search and replaces PeSTO with a small neural network trained on 2 million positions scored by Stockfish. Its weights are downloaded separately, see [Weights of 1.x](#weights-of-1x). |
| 1.2 | Two-perspective NNUE with phase buckets | Replaces 1.1's MLP with a two-perspective NNUE (`(768 -> 128) x 2 -> 32 -> 8 phase buckets`, SCReLU), trained with horizontal mirroring on 8 million quiet positions. |
| 1.3 | Incremental king-bucketed NNUE + self-play | Adds horizontal mirroring on the king, 8 king buckets with a shared factorizer, a lazy incremental accumulator during search, and Stockfish self-play training blended with real win/draw/loss outcomes. |
| 1.4 | Chess Transformer + MCTS (PUCT) | Replaces alpha-beta and NNUE with an 8-layer Chess Transformer (policy + value, 2.9M params, exported to ONNX) trained on 10 million Lichess and Stockfish self-play positions, searched with pure neural Monte Carlo Tree Search. |
| 1.5 | BT4-lite Transformer + Leela-style MCTS | Upgrades to a 10-layer BT4-lite Transformer (8.55M params, dynamic Smolgen attention biases, SwiGLU, WDL + Moves-Left heads, 50-move clock, QInt8 ONNX) trained on 20 million multi-PV positions including forced mates and 1.4's arena games, with tree reuse, transposition cache, Moves-Left utility and smart early stop. |
| 1.6 | Distilled BT4 v2 Transformer + Leela-grade MCTS | Distills a 15-layer x 384-dim (28.4M) Teacher trained with Muon, 128-bin HL-Gauss value, uncertainty head and repetition awareness on 28 million deep Lichess, tactical puzzle and Stockfish DAgger positions into a CPU-fast 10-layer x 256-dim Student (8.84M params, dynamic-batch QInt8 ONNX), searched with 2-fold repetition detection, exact checkmate solver, dominance-safe LCB, 65k LRU cache and batched virtual loss. |

Every bot has the same interface. It takes a board and returns a move.

## Ratings

The bots are rated against each other in the arena. The arena rating is relative to this pool, with 0.2 fixed at 1000 as the origin. It is not a FIDE or Lichess rating. Every number comes with its 95% margin, and every published run links to its games and to the exact commit that played them. The **Lichess Blitz** column lists the approximate rating observed on the live Lichess bot account [`Tab0un`](https://lichess.org/@/Tab0un) (`3+2` rated against humans and bots) for versions that have played there.

Standings after the 1.6 gauntlet played on 31 December 2026 (3800 games against the pool, inheriting the 34200 games played from 23 to 28 December 2026, 38000 games in all) at 60 seconds plus 0.6 second per move, 100 mirrored openings, 200 games per pairing.

| Rank | Bot | Rating | Margin | Lichess Blitz |
| --- | --- | --- | --- | --- |
| 1 | 1.6 | 3191 | 61 | ~2300+ (live) |
| 2 | 1.5 | 3069 | 57 | ~2304 (200g) |
| 3 | 1.4 | 2569 | 36 | — |
| 4 | 1.3 | 2309 | 32 | — |
| 5 | 0.14 | 2298 | 32 | — |
| 6 | 1.2 | 2231 | 31 | — |
| 7 | 1.1 | 2170 | 31 | — |
| 8 | 0.13 | 2105 | 30 | — |
| 9 | 0.12 | 1978 | 29 | — |
| 10 | 0.10 | 1732 | 27 | — |
| 11 | 0.11 | 1694 | 27 | — |
| 12 | 0.9 | 1574 | 26 | — |
| 13 | 0.8 | 1483 | 26 | — |
| 14 | 0.6 | 1444 | 26 | — |
| 15 | 0.7 | 1406 | 25 | — |
| 16 | 0.5 | 1334 | 25 | — |
| 17 | 0.4 | 1290 | 25 | — |
| 18 | 0.3 | 1197 | 25 | — |
| 19 | 0.2 | 1000 | origin | — |
| 20 | 0.1 | 374 | 79 | — |

0.1 scored 11 points (22 draws) out of 3800, hence its wide margin. A bot that scores no point at all cannot be rated and is listed as unrated.

## Play against a bot

```bash
python -m src.main
```

The game asks a few questions. Start from the initial position or load a FEN or a PGN. Choose human against bot, or bot against bot. Pick a bot and a colour. Then type your moves in standard notation such as `e4`, `Nf3` or `O-O`, or in UCI form such as `e2e4`. Type `resign` to give up. The board is printed after every move, the move list grows in chess notation, and at the end you can save the game as a PGN file.

## Use the bots in a chess app

Every bot speaks UCI, the protocol chess programs use to talk to engines. Point your GUI or tournament manager at this command, run from the repository root.

```bash
python -m src.uci taboun0_14
python -m src.uci taboun0_14 --no-book
```

The adapter understands game clocks, fixed time per move, fixed depth, stop, FEN positions and move histories. 0.11 to 0.14 expose the standard `OwnBook` option. 0.14 also exposes one option per search technique, `KillerMoves`, `HistoryHeuristic`, `NullMove`, `PVS`, `AspirationWindows`, `LMR` and `Futility`, all on by default, so that each one can be measured on its own. Its `SyzygyPath` option points at a folder of Syzygy tablebases, for example the tables up to five pieces downloaded into `data/syzygy/`, which git ignores. With the path empty the bot plays without tables. The `info score` line is a static evaluation of the position after the chosen move. It exists for tooling and must never be used to adjudicate games.

## Installation

You need Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate        # on Windows PowerShell, venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest
```

Tournaments also need the fastchess and Ordo binaries. Their paths are passed on the command line.

### Weights of 1.x

The 1.x bots play with trained networks whose weights are not in git. They are on Hugging Face at [saadtaleb/taboun](https://huggingface.co/saadtaleb/taboun), public, and no account is needed. From the repository root:

```bash
pip install huggingface_hub
hf download saadtaleb/taboun --include "taboun1_1/*" --local-dir data/weights
hf download saadtaleb/taboun --include "taboun1_2/*" --local-dir data/weights
hf download saadtaleb/taboun --include "taboun1_3/*" --local-dir data/weights
hf download saadtaleb/taboun --include "taboun1_4/*" --local-dir data/weights
hf download saadtaleb/taboun --include "taboun1_5/*" --local-dir data/weights
hf download saadtaleb/taboun --include "taboun1_6/*" --local-dir data/weights
```

The weights land in `data/weights/taboun1_x/taboun1_x.npz` (and `.onnx` for 1.4, 1.5 and 1.6), where each bot reads them. The 0.x bots need nothing.

To train them yourself instead, install the training libraries and run any `train_1_x` script. Each script downloads its prepared dataset automatically from [saadtaleb/taboun-data](https://huggingface.co/datasets/saadtaleb/taboun-data) if it is not already on disk, or you can rebuild the datasets from scratch with `prepare_data`, `selfplay`, `prepare_policy_data`, `prepare_bt4_data` and `prepare_v6_data`.

```bash
pip install -r requirements-train.txt
python -m src.training.train_1_1   # downloads evals_quiet (2M) if missing
python -m src.training.train_1_2   # downloads evals_quiet_8m (8M) if missing
python -m src.training.train_1_3   # downloads evals_quiet_8m + selfplay (2.5M) if missing
python -m src.training.train_1_4   # downloads policy_lichess_8m + policy_selfplay_2m (10M) if missing
python -m src.training.train_1_5   # downloads bt4_lichess_16m + bt4_selfplay_4m (20M) if missing
python -m src.training.train_1_6 --arch teacher  # train the 15x384 Teacher on 28M V6 positions
python -m src.training.train_1_6 --arch student --teacher-checkpoint data/training/checkpoints/taboun1_6_teacher_15x384.pt
```

To rebuild the datasets from scratch instead of downloading them:

```bash
python -m src.training.prepare_data                                            # 2M positions for 1.1
python -m src.training.prepare_data --name evals_quiet_8m --positions 8000000  # 8M positions for 1.2 and 1.3
python -m src.training.selfplay --stockfish /path/to/stockfish --positions 2500000
python -m src.training.prepare_policy_data --source lichess --positions 8000000
python -m src.training.prepare_policy_data --source selfplay --stockfish /path/to/stockfish --positions 2000000
python -m src.training.prepare_bt4_data --source lichess --positions 16000000
python -m src.training.prepare_bt4_data --source selfplay --stockfish /path/to/stockfish --positions 3700000
python -m src.training.prepare_v6_data --source lichess --positions 24000000
python -m src.training.prepare_v6_data --source puzzles --stockfish /path/to/stockfish --positions 2000000
python -m src.training.prepare_v6_data --source dagger --stockfish /path/to/stockfish --positions 2000000
```

## Adding a version

1. It is written as one new file with one new idea, and registered next to the others.
2. It plays its predecessor in a sequential probability ratio test. Same clock, same mirrored openings, books off, until the test decides whether it is better.
3. It is committed on `main`, then it plays the published pool in a gauntlet on the official conditions. The older versions are frozen, so their games are inherited rather than replayed.
4. The run is published as an immutable bundle with its games, its ranking and its manifest, and the website picks it up.

Older versions never change. When a version receives a time budget it did not have historically, the budget only bounds its search. It never deepens it.

## Running a tournament

Everything runs from the repository root and writes only under `data/arena/`.

```bash
python -m src.arena.build_openings                                                        # the deterministic 100-opening suite
python -m src.arena.run --fastchess /path/to/fastchess --ordo /path/to/ordo               # 10-opening pilot, every bot
python -m src.arena.run --fastchess /path/to/fastchess --ordo /path/to/ordo --official    # 100 openings, the official size
python -m src.arena.run --fastchess /path/to/fastchess --ordo /path/to/ordo --official --new taboun0_14
```

One command plays the tournament, ranks it with Ordo and publishes it. With `--new` the listed bots play a gauntlet against the participants of the latest published run and against each other, and the run inherits the published games, so a new bot costs a few thousand games instead of a full round robin. The three steps also exist on their own as `run_tournament`, `ranking` and `publish`, see `src/arena/README.md`.

Each run lives in `data/arena/runs/ID` with its PGN, its logs, the opening file it used and a manifest that records the code revision, tool versions, hardware and complete command. The ranking step writes `ranking.json` and `ranking.csv`. Publication validates every move and every total, then atomically updates `data/arena/latest.json`. A published run is immutable. Rerun under a new ID instead of editing. A tournament never resumes, an interrupted one is played again under a new ID.

The website reads `data/arena/runner-state.json`, which the command keeps up to date, to show whether a run is in progress and how far it is.

To test a candidate against the previous version before spending a full round robin, run the sequential test. It stops on its own, with a hard limit of 500 opening pairs.

```bash
python -m src.arena.run_sprt taboun0_14 taboun0_13 --fastchess /path/to/fastchess --tc 10+0.1
python -m src.arena.run_sprt taboun0_14 taboun0_14 --baseline-option NullMove=false --fastchess /path/to/fastchess --tc 10+0.1
```

## Technical details

### Arena rules

1. **Historical behaviour preserved.** Without arguments every bot plays as it always did. A time budget bounds a search, it never deepens it beyond the bot's historical maximum depth.
2. **Same computing opportunity.** Same clock for everyone, one thread per engine, mirrored opening pairs, internal books disabled.
3. **Reproducible.** Seed, tool versions, Git commit, exact command and hardware are stored in every run manifest. A tournament refuses to start from a dirty worktree.
4. **Honest rating.** Ratings are relative to this pool with their 95% margins. 0.2 fixed at 1000 is an origin convention, not an absolute Elo. A bot that scores no point in a run cannot be placed on the scale. It is listed as unrated and its games do not count for the other ratings.
5. **Publication decoupled from computation.** Replaying a published game runs no bot. The website only reads immutable artefacts.
6. **No score adjudication** while the bots do not report a real search score.

### Evaluation functions

| Function | File | Used by | Scores terminal positions |
| --- | --- | --- | --- |
| `evaluate_material` | `src/evaluation/material.py` | 0.2 | yes |
| `evaluate_simplified` | `src/evaluation/simplified_evaluation_function.py` | 0.3 to 0.8 | yes |
| `evaluate_improved` | `src/evaluation/improved_evaluation_function.py` | 0.9 to 0.11 | yes |
| `evaluate_fast` | `src/evaluation/fast_evaluation_function.py` | 0.12 | no, the search does |
| `evaluate_pesto` | `src/evaluation/pesto_evaluation_function.py` | 0.13 and 0.14 | no, the search does |
| `evaluate_neural` | `src/evaluation/neural_evaluation_function.py` | 1.1 | no, the search does |
| `evaluate_nnue` | `src/evaluation/nnue_evaluation_function.py` | 1.2 | no, the search does |
| `evaluate_king_nnue` | `src/evaluation/king_nnue_evaluation_function.py` | 1.3 | no, the search does |
| `evaluate_transformer` | `src/evaluation/transformer_evaluation_function.py` | 1.4 | no, the search does |
| `evaluate_bt4` | `src/evaluation/bt4_evaluation_function.py` | 1.5 | no, the search does |
| `evaluate_bt4_v2` | `src/evaluation/bt4_v2_evaluation_function.py` | 1.6 | no, the search does |

The first three return a flat mate score that does not depend on how far away the mate is, so every mating line looks equally good and a bot can shuffle instead of mating. 0.10 draws king and queen against king for that reason. An evaluation cannot fix this because it does not know the search ply. `evaluate_fast` therefore scores only live positions, and 0.12 scores mates in the search by their distance.

`evaluate_simplified` and `evaluate_improved` were made faster, by 13 and 3.3 times, without changing a single score, so 0.3 to 0.11 still play exactly the same moves.

`evaluate_pesto` drops every hand-written term. It is PeSTO, the evaluation of the engine RofChade. Two piece-square tables per piece, one for the middlegame and one for the endgame, tuned automatically and blended by a game phase computed from the remaining material. 0.13 runs 0.12's search on it. 0.14 keeps it and replaces the search by a negamax with the classic pruning and ordering techniques, each behind a switch. With every switch off 0.14 plays exactly like 0.13, which the tests check.

`evaluate_neural` is learned rather than written. It reads the board as 768 inputs, one per piece type, side and square, seen from the side to move. A network of 768, 128, 32 and 1 neurons turns them into one number, and that number times 400 is the score in centipawns. The network is trained with PyTorch by `src/training/train_1_1.py`, but playing only needs NumPy.

`evaluate_nnue` reads both perspectives in one pass over the board (768 inputs for the side to move, 768 for the opponent), sums them through the same 768 to 128 layer with SCReLU (`clip(x, 0, 1)^2`), passes the 256 values through a 32-unit SCReLU layer, and picks one of 8 output weight vectors according to how many pieces remain on the board. Trained with horizontal mirroring by `src/training/train_1_2.py`, played with NumPy.

`evaluate_king_nnue` adds horizontal mirroring on each side's king (files `e..h` flip to `a..d`), 8 king buckets per perspective (`6144` inputs) trained with a shared 768-input factorizer merged into `w1` at export, and a lazy incremental accumulator (`NnueAccumulator`) updated on `push`/`pop` during search. Trained on Lichess plus Stockfish self-play blended with real win/draw/loss outcomes by `src/training/train_1_3.py`, played with NumPy.

`evaluate_transformer` reads the board from the side to move's perspective as 64 square tokens plus 12 castling/en-passant flags and runs an 8-layer Pre-LN Transformer (6 heads, 192 dim, 384 FFN, learned 64×64 pairwise attention bias per layer) exported to ONNX via `onnxruntime` on a single CPU thread. One forward pass outputs both a 4,168-move policy distribution (all moves and promotions) and a spatial value head in `[-1, +1]`, which `Taboun1_4` searches with pure Monte Carlo Tree Search (PUCT + First Play Urgency). Trained on 10 million Lichess and Stockfish self-play positions (including tactical captures, checks and promotions) by `src/training/train_1_4.py`.

`evaluate_bt4` upgrades the architecture to a 10-layer BT4-lite Transformer (8 heads, 256 dim, 384 SwiGLU FFN, RMSNorm, dynamic Smolgen 64×64 attention biases, 8.55M params) with a 13th global flag for the 50-move clock, quantized to QInt8 per-channel ONNX (~11.2 MB, 1.9× faster than FP32 on a single CPU thread). It outputs move priors, 3-class WDL probabilities `(loss, draw, win)` and predicted remaining plies (`moves_left`). `Taboun1_5` searches it with Leela-style MCTS (tree reuse across moves, Zobrist evaluation cache, policy-weighted FPU, Moves-Left utility and smart early stop). Trained on 20 million multi-PV positions including forced mates and 1.4's arena games by `src/training/train_1_5.py`.

`evaluate_bt4_v2` adds a 14th metadata flag for repetition history (`is_repeated`), a 128-bin HL-Gauss distributional value head blended with 3-class WDL, a value-error uncertainty head, and dynamic-batch (1..64) QInt8 per-channel ONNX inference (~12 MB, ~243 eval/s on a single CPU thread). `src/training/train_1_6.py` first trains a 15-layer x 384-dim Teacher (28.4M params) with Muon + AdamW on 28 million deep Lichess, Lichess puzzle and 20k-node Stockfish DAgger positions (`prepare_v6_data.py`), then distills it live into a CPU-fast 10-layer x 256-dim Student (8.84M params) that retains ~99.5% of the Teacher's accuracy at 2.6× the speed. `Taboun1_6` searches it with 2-fold repetition detection inside MCTS, an exact checkmate solver (`PROVEN_WIN` / `PROVEN_LOSS` with shortest mate distance), dominance-safe Lower Confidence Bound (LCB) root selection, a 65k LRU transposition cache, and optional batched virtual loss (`BatchSize`, `Threads`, `AdaptiveTime`).

### Time limits and opening books

0.2 to 0.9 accept an optional `time_limit` in seconds.

```python
bot = Taboun0_7(time_limit=2.0)
```

The default is `None`, which preserves the historical fixed-depth behaviour. With a limit, the bot uses iterative deepening up to its historical maximum depth and returns the best move from the last completed depth. 0.10 to 0.14 keep their historical default of one second.

0.11 to 0.14 read the Komodo Polyglot book in `data/openings/books/komodo3.bin` before searching. The book can be disabled, and tournaments always do.

```python
bot = Taboun0_14(use_book=False)
```

### Published bundle

```text
data/arena/latest.json          # schema_version, run_id, published_at
data/arena/runs/<run-id>/
├── manifest.json               # settings, commit, tools, hardware, command, checksums
├── ranking.json                # rating list for the site, with margins, CFS and unrated bots
├── ranking.csv                 # same list for humans and spreadsheets
├── bots.json                   # the cards of the bots that played, from data/bots.json
├── games.pgn                   # canonical complete PGN
├── games/
│   ├── index.json              # id, colours, result, opening, termination
│   └── game-000001.json        # UCI and SAN moves plus headers for the replay
└── openings.pgn                # the opening suite actually played
```

Runs that were not published, such as sequential tests, keep their folder but have no `publication` key in their manifest and are ignored by the website.

### Website

The website lives in the sibling repository `geheim-land`, app `apps/taboun_chess_bot`. taboun stays a standalone provider, a command line and files. Three containers touch this repository.

| Container | Sees | Role |
| --- | --- | --- |
| `web` | `data/`, read only | Arena page, replay, PostgreSQL archive of published runs, bot cards from `data/bots.json` |
| `chess-engine` | the repository, read only | interactive Play page, bots with a 2 second budget; restarts itself when the registry changes |
| `arena-runner` | repository read only, `data/arena` writable | runs the arena command by hand, then the website reads the published run |

Adding a bot takes five steps. Write `src/bot/taboun0_15.py`. Register it in `src/bot/__init__.py`. Add its card to `data/bots.json`. Commit on `main`, because the tournament records the commit it plays and refuses a dirty tree. Then launch the arena with `python -m src.arena.run --official --new taboun0_15`, which plays the new bot against the published pool and inherits the published games, about half a day at 100 openings instead of several days for a full round robin. The sequential test stays a development tool, run it before committing if you want the number. When the run is published, the Arena shows the new list and Play already knows the bot.

### Layout

```text
taboun/
├── README.md
├── requirements.txt            # python-chess, NumPy and onnxruntime, to play
├── requirements-train.txt      # PyTorch, ONNX export and Hugging Face datasets, to train 1.x
├── data/
│   ├── bots.json               # editorial card of each bot version, shown on the site
│   ├── syzygy/                 # optional Syzygy tablebases for 0.14 (not in git)
│   ├── weights/                # trained weights of 1.x, downloaded from Hugging Face (not in git)
│   ├── training/               # datasets prepared for training (not in git)
│   ├── openings/
│   │   ├── books/komodo3.bin   # Polyglot book used by 0.11 to 0.14 and by the opening builder
│   │   ├── arena_openings.pgn  # deterministic 25-opening suite played in tournaments
│   │   └── arena_openings.json # seed, count and SHA-256 of that suite
│   └── arena/
│       ├── runs/<run-id>/      # one immutable folder per tournament (not in git)
│       └── latest.json         # pointer to the last validated run (not in git)
├── src/
│   ├── bot/                    # one file per bot version, plus time_control.py
│   ├── evaluation/             # one evaluation function per file
│   ├── training/               # prepare_data.py, selfplay.py, prepare_policy_data.py, prepare_bt4_data.py, prepare_v6_data.py and train_1_1..1_6.py
│   ├── opening/                # Polyglot book lookup
│   ├── uci/                    # UCI engine, engine.py, score.py, __main__.py
│   ├── arena/                  # arena command, fastchess, Ordo, publication, SPRT, see src/arena/README.md
│   └── game/  ui/  main.py     # terminal game against a bot
└── tests/
    ├── bots/                   # historical moves, time limits, opening book switch, 0.12 to 0.14
    ├── uci/                    # protocol parsing, clock allocation, subprocess sessions
    ├── evaluation/             # PeSTO tables, phase and symmetry, neural evaluation
    ├── training/               # data preparation and training
    └── arena/                  # openings, tournament and gauntlet commands, arena run, ranking, publication, SPRT
```

Every module is imported through the `src` package, for example `from src.bot import BOT_REGISTRY`, and every command runs from the repository root with `python -m`. Generated files only live in the folders of `data/` that git ignores.
