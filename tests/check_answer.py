"""Check evidence handling and run the local answer model on real retrievals."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ABSTAIN
from rag import answer, find_quote, format_answer, retrieve


def check_evidence():
    # accept formatting differences but reject partial words and changed numbers
    assert find_quote("a fair offer.", "A fair\noffer!") == "A fair offer"
    assert find_quote("fair", "unfair") is None
    assert find_quote("5 days", "15 days") is None
    assert find_quote("30 days", "90 days") is None
    assert find_quote("...", "Text...") is None

    # exercise the formatter independently of the model
    chunks = retrieve("FAR 1.000", "bm25")
    item = {"source": 1, "evidence": "basic policies and general information",
            "claim": "The part covers basic policies and general information."}
    result = format_answer([item], chunks)
    assert result["answer"] == item["claim"] + " [FAR 1.000]"
    assert result["citations"] == ["FAR 1.000"]
    assert result["evidence"][0]["source_url"] == chunks[0]["source_url"]

    # verify that a second claim retains its own source
    second = retrieve("FAR 1.602-2", "bm25", k=1)
    other = {"source": 2, "evidence": "impartial, fair, and equitable treatment",
             "claim": "Contractors must receive impartial, fair, and equitable treatment."}
    result = format_answer([item, other], chunks + second)
    assert result["citations"] == ["FAR 1.000", "FAR 1.602-2"]
    assert result["answer"].splitlines()[1] == other["claim"] + " [FAR 1.602-2]"
    assert format_answer([item, other], second + chunks)["answer"] == ABSTAIN

    # a second bad claim must invalidate the whole response
    bad = [
        dict(item, source=0),
        dict(item, source=2),
        dict(item, source=True),
        dict(item, claim=""),
        dict(item, claim="See FAR 99.999 for exceptions."),
        dict(item, evidence="invented text"),
        dict(item, evidence=" "),
        {},
    ]
    for invalid in bad:
        result = format_answer([item, invalid], chunks)
        assert result == {"answer": ABSTAIN, "citations": [], "evidence": []}
    assert answer("DFARS 15.304")["answer"] == ABSTAIN
    print("Passed citation, malformed claim and empty retrieval checks.")


def check_live():
    # check that every displayed citation has a matching retrieved passage
    question = "How must contracting officers treat contractors?"
    result = answer(question)
    print(question, result["answer"], sep="\n", flush=True)
    assert not result["abstained"] and not result["needs_human_review"]
    assert result["abstain_reason"] is None
    assert "FAR 1.602-2" in result["citations"]
    assert "treatment" in result["answer"].lower() or "fair" in result["answer"].lower()
    assert result["evidence"]
    for entry in result["evidence"]:
        assert entry["citation"] in result["citations"]
        assert f"[{entry['citation']}]" in result["answer"]
        matching = [row for row in result["chunks"] if row["chunk_id"] == entry["chunk_id"]]
        assert len(matching) == 1
        source = matching[0]
        assert entry["citation"] == source["citation"]
        assert entry["quote"] in " ".join(source["text"].split())
        assert entry["source_url"] == source["source_url"]

    question = "What is the capital of France?"
    result = answer(question, use_abstain_rule=False)
    print(question, result["answer"], sep="\n")
    assert result["chunks"]
    assert result["abstained"] and result["needs_human_review"]
    assert result["abstain_reason"] == "model_abstained"
    assert result["answer"] == "I can't find this in the FAR/DFARS"
    assert not result["citations"] and not result["evidence"]


if __name__ == "__main__":
    check_evidence()
    check_live()
