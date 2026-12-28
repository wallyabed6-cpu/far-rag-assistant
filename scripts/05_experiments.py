"""Compare retrieval methods, chunk sizes and the abstention rule."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from metrics import summarize


ROOT = Path(__file__).resolve().parents[1]
SIZES = [200, 400]
MODES = ["vector", "bm25", "hybrid"]


def command(script, size, options):
    # each subprocess reads its own chunk size without changing the app
    env = dict(os.environ, FAR_CHUNK_SIZE=str(size))
    cmd = [sys.executable, script, *options]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def prepare(size):
    command("scripts/02_chunk.py", size, [])
    command("tests/check_chunks.py", size, [])
    command("scripts/03_index.py", size, [])
    command("tests/check_index.py", size, [])


def experiment(args, size, mode, rule):
    label = "on" if rule else "off"
    name = f"{args.run}/{size}-{mode}-{label}"
    options = ["--run", name, "--mode", mode, "--questions", str(args.questions)]
    options.append("--abstain-rule" if rule else "--no-abstain-rule")
    if args.examples:
        options.append("--examples")
    if args.resume:
        options.append("--resume")

    print(f"Running {name}", flush=True)
    try:
        command("scripts/04_eval.py", size, options)
    except subprocess.CalledProcessError:
        # retry once from the first unanswered question
        print(f"Retrying {name}", flush=True)
        if "--resume" not in options:
            options.append("--resume")
        command("scripts/04_eval.py", size, options)


def grid(args):
    folder = ROOT / "results" / args.run
    if folder.exists() and not (args.resume or args.rescore):
        raise ValueError("Use a new run name or --resume")
    if not args.rescore:
        # stop before indexing when the selected dataset is empty
        data = pd.read_csv(args.questions, dtype=str, keep_default_na=False)
        marked = data["notes"].str.strip().str.upper().str.startswith("EXAMPLE")
        if not (marked == args.examples).any():
            raise ValueError("No matching questions. Use --examples only for a pilot.")

    rows = []
    for size in SIZES:
        if not args.rescore:
            prepare(size)
        for mode in MODES:
            for rule in [True, False]:
                label = "on" if rule else "off"
                path = folder / f"{size}-{mode}-{label}"
                if args.rescore:
                    summarize(path)
                else:
                    experiment(args, size, mode, rule)
                rows.append(pd.read_csv(path / "summary.csv"))

    # keep the full metrics and all denominators together
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(folder / "summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Group name under results/")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval/questions.csv")
    parser.add_argument("--examples", action="store_true", help="Run only the five pilot templates")
    parser.add_argument("--resume", action="store_true", help="Continue a matching group")
    parser.add_argument("--rescore", action="store_true", help="Update summaries from hand grades only")
    args = parser.parse_args()
    args.questions = args.questions.resolve()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run):
        parser.error("Use letters, numbers, underscores or hyphens for the group name")
    grid(args)
