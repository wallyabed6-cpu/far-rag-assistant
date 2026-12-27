"""Reopen both local indexes and verify them against the chunk file."""

import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import chromadb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import EMBED_MODEL
from rag import CHUNKS, document, index_folder, tokenize


def main():
    raw = CHUNKS.read_bytes()
    folder = index_folder(raw)
    rows = [json.loads(line) for line in raw.splitlines()]

    # only open the pickle built locally by 03_index.py
    with (folder / "bm25.pkl").open("rb") as file:
        ids, bm25 = pickle.load(file)
    assert ids == [row["chunk_id"] for row in rows]
    assert bm25.corpus_size == len(rows) == len(set(ids))
    for i, row in enumerate(rows):
        words = tokenize(document(row))
        assert bm25.doc_freqs[i] == Counter(words), ids[i]
    print(f"BM25: verified token counts for {len(ids)} chunks.")

    client = chromadb.PersistentClient(path=str(folder / "chroma"))
    collection = client.get_collection("regulations", embedding_function=None)
    assert collection.metadata["model"] == EMBED_MODEL
    assert set(collection.get(include=[])["ids"]) == set(ids)
    by_id = {}
    for row in rows:
        by_id[row["chunk_id"]] = row

    # Chroma can return a different order than the requested IDs
    dim = None
    for start in range(0, len(ids), 128):
        batch = ids[start:start + 128]
        result = collection.get(ids=batch, include=["documents", "metadatas", "embeddings"])
        assert set(result["ids"]) == set(batch)
        for i, key in enumerate(result["ids"]):
            row = by_id[key]
            assert result["documents"][i] == row["text"], key
            meta = result["metadatas"][i]
            for field in row:
                if field not in ("text", "chunk_id"):
                    assert meta.get(field) == row[field], (key, field)
            vector = result["embeddings"][i]
            if dim is None:
                dim = len(vector)
            assert len(vector) == dim, key
            assert math.isclose(math.hypot(*vector), 1, abs_tol=0.001), key
    print(f"Chroma: verified {len(ids)} documents, citations and {dim}-dimensional vectors.")


if __name__ == "__main__":
    main()
