"""Exercise retrieval cutoffs and review flags without running a model."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ABSTAIN, MIN_COSINE
from rag import answer, passes_retrieval_check


def check_cutoffs():
    # use different scales for cosine similarity, keyword matches and fused rank
    row = {"regulation": "FAR", "section": "1.000", "section_title": "Test",
           "text": "alpha beta gamma", "score": MIN_COSINE, "cosine": None}
    question = "What is alpha beta gamma delta epsilon?"
    assert passes_retrieval_check(question, [row], "vector")
    row["score"] -= 0.001
    assert not passes_retrieval_check(question, [row], "vector")
    assert passes_retrieval_check("FAR 1.000", [row], "vector")
    assert not passes_retrieval_check("FAR 1.000", [], "vector")

    with patch("rag.MIN_TERM_COVERAGE", 0.60):
        for mode in ("bm25", "hybrid"):
            assert passes_retrieval_check(question, [row], mode)
            weak = dict(row, text="alpha beta", score=100)
            assert not passes_retrieval_check(question, [weak], mode)
            other = dict(row, text="gamma delta")
            assert not passes_retrieval_check(question, [weak, other], mode)
        weak["cosine"] = MIN_COSINE
        assert passes_retrieval_check(question, [weak], "hybrid")
    print("Passed vector, keyword, hybrid and citation boundary checks.")


def check_review(result, reason):
    assert result["answer"] == ABSTAIN
    assert result["abstained"] and result["needs_human_review"]
    assert result["abstain_reason"] == reason
    assert not result["citations"] and not result["evidence"]


def check_switch():
    # isolate the optional check from the model and evidence safeguards
    with patch("rag.generate_claims") as generate:
        check_review(answer("DFARS 15.304"), "no_results")
        question = "What is the capital of France?"
        weak = answer(question, "bm25", use_abstain_rule=True)
        check_review(weak, "low_confidence")
        assert weak["chunks"]
        generate.assert_not_called()

        generate.return_value = []
        baseline = answer(question, "bm25", use_abstain_rule=False)
        check_review(baseline, "model_abstained")
        assert baseline["chunks"] == weak["chunks"]
        generate.assert_called_once()

        generate.return_value = [{"source": 1, "claim": "Test", "evidence": "invented"}]
        check_review(answer(question, "bm25", use_abstain_rule=False), "invalid_evidence")

    # distinguish a cut-off reply from a model that found no evidence
    with patch("rag.ollama", return_value={"done_reason": "length"}):
        check_review(answer("FAR 1.000", "bm25"), "invalid_output")
    print("Passed all five review reasons and the on/off comparison.")


def check_cli():
    # keep the exact fallback on stdout and put the review note on stderr
    path = Path(__file__).resolve().parents[1] / "rag.py"
    cmd = [sys.executable, str(path), "DFARS 15.304", "--answer", "--no-abstain-rule"]
    run = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == ABSTAIN
    assert run.stderr.strip() == "Needs human review (no_results)"
    print("Passed CLI fallback and review output check.")


if __name__ == "__main__":
    check_cutoffs()
    check_switch()
    check_cli()
