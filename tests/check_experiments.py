"""Check all grid combinations and simulate a failed local run."""

import importlib
import subprocess
import sys
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from metrics import summarize

grid = importlib.import_module("05_experiments")
runner = importlib.import_module("04_eval")


def check_resume(temp):
    path = ROOT / "eval/questions.csv"
    options = Namespace(run="pilot/test", questions=path, examples=True,
                        mode="vector", k=5, abstain_rule=True)
    folder = temp / options.run
    questions = runner.read_questions(path, True)
    with patch.object(runner, "answer", side_effect=RuntimeError("interrupted")):
        try:
            runner.run(options, folder)
        except RuntimeError:
            pass
    assert not (folder / "responses.csv").exists()

    # keep the first response and retry only the other four
    outputs = []
    for row in questions:
        outputs.append(dict(row, answer="test", correct=0, unsupported=1, hit=0,
                            abstained=0, right_citations=0, citation_count=0,
                            citations="", evidence="[]", latency_s=1))
    with patch.object(runner, "evaluate", side_effect=[outputs[0], RuntimeError("stopped")]):
        try:
            runner.run(options, folder, resume=True)
        except RuntimeError:
            pass
    with patch.object(runner, "evaluate", side_effect=outputs[1:]) as evaluate:
        runner.run(options, folder, resume=True)
        assert evaluate.call_count == 4
    assert summarize(folder)["questions"] == 5
    review = folder / "review.csv"
    grades = pd.read_csv(review, keep_default_na=False)
    grades.loc[0, "hand_correct"] = "1"
    grades.to_csv(review, index=False)
    runner.run(options, folder, resume=True)
    assert summarize(folder)["hand_graded"] == 1

    options.mode = "hybrid"
    try:
        runner.run(options, folder, resume=True)
    except ValueError as err:
        assert "mode" in str(err)
    else:
        raise AssertionError("Accepted a different search mode")


def check_grid(temp):
    options = Namespace(run="grid", questions=ROOT / "eval/questions.csv",
                        examples=True, resume=False, rescore=False)
    jobs = []

    def fake_command(script, size, flags):
        assert script == "scripts/04_eval.py"
        name = flags[flags.index("--run") + 1]
        mode = flags[flags.index("--mode") + 1]
        rule = "--abstain-rule" in flags
        assert "--examples" in flags
        if not jobs and "--resume" not in flags:
            raise subprocess.CalledProcessError(1, script)
        jobs.append((size, mode, rule))
        folder = temp / "results" / name
        folder.mkdir(parents=True)
        pd.DataFrame([{"run": name}]).to_csv(folder / "summary.csv", index=False)

    with (patch.object(grid, "ROOT", temp), patch.object(grid, "command", side_effect=fake_command) as command,
          patch.object(grid, "prepare") as prepare):
        grid.grid(options)
        assert prepare.call_count == 2 and command.call_count == 13
    assert len(set(jobs)) == 12
    summary = pd.read_csv(temp / "results/grid/summary.csv")
    assert len(summary) == summary["run"].nunique() == 12


if __name__ == "__main__":
    with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
        check_resume(Path(temp))
        check_grid(Path(temp))
    print("Verified 12 combinations, retry, resume, protected hand grades and changed settings.")
