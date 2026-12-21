"""Weight file discovery and optional Hugging Face download helper.

Runtime bots never touch the network automatically: they read local weights
from ``data/weights/<bot_id>.npz`` (or an explicit path passed via constructor
/ UCI ``WeightsPath`` option). Run this module as a CLI to fetch published
weights from Hugging Face explicitly::

    python -m src.nn.weights taboun1_1
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = REPO_ROOT / "data" / "weights"
DEFAULT_HF_REPO = "saadtaleb/taboun"


def default_weights_path(bot_id: str) -> Path:
    return WEIGHTS_DIR / f"{bot_id}.npz"


def resolve_weights_path(bot_id: str, weights_path: str | Path = "") -> Path:
    """Return the local weights path for ``bot_id`` without doing any network I/O."""
    raw = str(weights_path).strip()
    if raw:
        return Path(raw)
    return default_weights_path(bot_id)


def download_weights(
    bot_id: str,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str = "main",
    destination: Path | None = None,
) -> Path:
    """Download ``<bot_id>/<bot_id>.npz`` from Hugging Face into ``data/weights/``."""
    target = destination or default_weights_path(bot_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{bot_id}/{bot_id}.npz"
    tmp = target.with_suffix(".npz.tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download published taboun weights from Hugging Face.")
    parser.add_argument("bot_id", help="Bot id, for example taboun1_1.")
    parser.add_argument("--repo", default=DEFAULT_HF_REPO, help="Hugging Face model repo id.")
    parser.add_argument("--revision", default="main", help="Git revision or tag on Hugging Face.")
    args = parser.parse_args(argv)

    path = download_weights(args.bot_id, repo_id=args.repo, revision=args.revision)
    print(f"Downloaded {args.bot_id} weights to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
