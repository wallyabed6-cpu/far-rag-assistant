"""Verify evaluation math and hand review without making model calls."""

import importlib
import sys
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from config import ABSTAIN
from eval import judge
from metrics import summarize

runner = importlib.import_module("04_eval")


def expect_error(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError("Expected invalid input to be rejected")


def response(refs, abstain=False):
    chunks = []
    evidence = []
    for ref in refs:
        chunks.append({"chunk_id": ref, "citation": ref, "text": "full passage"})
        evidence.append({"chunk_id": ref, "citation": ref, "claim": "test"})
    return {"answer": ABSTAIN if abstain else "test", "abstained": abstain,
            "abstain_reason": "low_confidence" if abstain else None,
            "chunks": chunks, "citations": [] if abstain else refs,
            "evidence": [] if abstain else evidence}


def check_grader():
    reply = {"model": "local-test", "message": {"content": '{"correct":true,"supported":false}'}}
    with patch.object(judge, "JUDGE_PROVIDER", "local"), patch.object(judge, "ollama", return_value=reply):
        assert judge.grade("q", "g", "a", []) == (True, False, "local-test")
        reply["message"]["content"] = '{"correct":"yes","supported":true}'
        expect_error(judge.grade, "q", "g", "a", [])

    # check the hosted branch without sending a request
    output = ('{"correct":false,"supported":true}', "hosted-test")
    with patch.object(judge, "JUDGE_PROVIDER", "openai"):
        with patch.object(judge, "hosted_grade", return_value=output):
            assert judge.grade("q", "g", "a", []) == (False, True, "hosted-test")

    # missing citations count as unsupported even if the judge approves
    with patch.object(runner, "answer", return_value=response([])):
        with patch.object(runner, "grade", return_value=(True, True, "test")):
            row = {"question": "q", "type": "answerable", "gold_answer": "a", "gold_sections": "FAR 1.104"}
            assert runner.evaluate(row, "vector", 3, True)["unsupported"] == 1


def check_run(temp):
    examples = ROOT / "eval/questions.csv"
    assert len(runner.read_questions(examples, True)) == 5
    expect_error(runner.read_questions, examples, False)
    sample = pd.read_csv(examples, keep_default_na=False)
    sample.loc[0, "notes"] = "verified"
    path = temp / "questions.csv"
    sample.to_csv(path, index=False)
    assert len(runner.read_questions(path, False)) == 1
    sample.loc[0, "gold_sections"] = "FAR 999.999"
    sample.to_csv(path, index=False)
    expect_error(runner.read_questions, path, False)

    # one good answer, one partial citation match and one false abstention
    rows = runner.read_questions(examples, True)
    rows = [rows[0], rows[3], rows[2], rows[4], dict(rows[4], id="extra")]
    results = [response(["FAR 1.602-2", "FAR 1.602-2"]), response(["FAR 1.602-1", "FAR 1.104"]),
               response(["FAR 1.104"], True), response([], True), response(["FAR 1.104"])]
    grades = [(True, True, "test"), (False, False, "test"), (True, False, "test")]
    args = Namespace(run="test", questions=examples, examples=True, mode="bm25", k=2, abstain_rule=False)
    folder = temp / args.run
    with patch.object(runner, "read_questions", return_value=rows):
        with (patch.object(runner, "answer", side_effect=results) as ask,
              patch.object(runner, "grade", side_effect=grades) as grade):
            runner.run(args, folder)
            assert ask.call_args.kwargs == {"mode": "bm25", "k": 2, "use_abstain_rule": False}
            assert grade.call_count == 3
            assert grade.call_args.args[3][0]["passage"] == "full passage"

    score = summarize(folder)
    assert score["retrieval_hit_at_k"] == 0.666667
    assert score["citation_accuracy"] == 0.5
    assert score["answer_correctness"] == 0.4
    assert score["abstain_precision"] == score["abstain_recall"] == 0.5
    assert score["false_abstain_rate"] == 0.333333
    assert score["unsupported_answer_rate"] == 0.666667
    assert score["avg_latency_s"] >= 0 and score["judge_agreement"] is None

    # grades still match after the reviewer sorts the file
    path = folder / "review.csv"
    review = pd.read_csv(path, keep_default_na=False)
    assert "correct" not in review and "unsupported" not in review
    review["hand_correct"] = ["1", "1", "0", "", ""]
    review.iloc[::-1].to_csv(path, index=False)
    score = summarize(folder)
    assert score["hand_graded"] == 3 and score["judge_pairs"] == 2
    assert score["judge_agreement"] == 0.5
    review.loc[0, "hand_correct"] = "maybe"
    review.to_csv(path, index=False)
    expect_error(summarize, folder)

    # one abstention with no gold sources leaves several rates undefined
    review.iloc[[3]].to_csv(path, index=False)
    path = folder / "responses.csv"
    saved = pd.read_csv(path, keep_default_na=False)
    saved.iloc[[3]].to_csv(path, index=False)
    score = summarize(folder)
    assert score["retrieval_hit_at_k"] is None and score["citation_accuracy"] is None
    assert score["unsupported_answer_rate"] is None and score["abstain_recall"] == 1


if __name__ == "__main__":
    check_grader()
    with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
        check_run(Path(temp))
    print("Passed input, grading, metric, hand review and empty denominator checks.")
