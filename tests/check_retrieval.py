"""Check retrieval mechanics against both local indexes with Ollama running."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RRF_K
from rag import CHUNKS, citation_ids, fuse, retrieve


def check_fusion():
    # a shared result should win even when the raw score scales differ
    vectors = [("A", 0.9), ("B", 0.7)]
    keywords = [("B", 100), ("C", 90)]
    hits = fuse(vectors, keywords)
    assert [key for key, score in hits] == ["B", "A", "C"]
    assert math.isclose(hits[0][1], 1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert fuse([], []) == []


def check_inputs():
    assert retrieve("  ") == []
    assert retrieve("zzzznotacorpusterm", "bm25") == []
    assert retrieve("DFARS 15.304") == []
    assert citation_ids("Explain FAR 15.304", {}) is None
    for mode, k in [("unknown", 5), ("vector", 0), ("bm25", -1), ("hybrid", 1.5)]:
        try:
            retrieve("test", mode, k)
        except ValueError:
            continue
        raise AssertionError((mode, k))


def main():
    check_fusion()
    check_inputs()
    source = {}
    for line in CHUNKS.read_bytes().splitlines():
        row = json.loads(line)
        source[row["chunk_id"]] = row

    # check citations and passages against the original chunk file
    cases = [
        ("FAR 15.304", "FAR 15.304"),
        ("dfars § 252.204-7012", "DFARS 252.204-7012"),
        ("What are the duties of a contracting officer?", None),
        ("What is the deadline to report a cyber incident to DoD?", None),
    ]
    for question, target in cases:
        print(question)
        expected = 5
        if target:
            count = 0
            for row in source.values():
                if row["regulation"] + " " + row["section"] == target:
                    count += 1
            assert count > 0
            expected = min(count, 5)
        for mode in ["bm25", "vector", "hybrid"]:
            hits = retrieve(question, mode, k=5)
            assert len(hits) == expected
            assert len(set(hit["chunk_id"] for hit in hits)) == expected
            scores = [hit["score"] for hit in hits]
            assert scores == sorted(scores, reverse=True)
            for hit in hits:
                original = source[hit["chunk_id"]]
                for field in original:
                    assert original[field] == hit[field], field
                assert hit["citation"] == hit["regulation"] + " " + hit["section"]
                if target:
                    assert hit["citation"] == target
            print(f"  {mode}: {hits[0]['chunk_id']} ({scores[0]:.5f})")
    print("Passed all three modes, citation checks, input checks and rank fusion.")


if __name__ == "__main__":
    main()
