"""Build persistent Chroma and BM25 indexes over the same section chunks."""

import json
import pickle
import sys
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import BATCH_SIZE, EMBED_MODEL
from rag import CHUNKS, document, embed, index_folder, tokenize


def build_bm25(rows, folder):
    # store the chunk IDs in the same order as the BM25 scores
    ids = [row["chunk_id"] for row in rows]
    tokens = [tokenize(document(row)) for row in rows]
    index = BM25Okapi(tokens)
    temp = folder / "bm25.tmp"
    with temp.open("wb") as out:
        pickle.dump((ids, index), out)
    temp.replace(folder / "bm25.pkl")
    print(f"BM25: {index.corpus_size} chunks")


def metadata(row):
    # Chroma does not need a second copy of the document or its ID
    meta = row.copy()
    del meta["text"], meta["chunk_id"]
    if meta["subpart"] is None:
        del meta["subpart"]
    return meta


def build_vectors(rows, folder):
    client = chromadb.PersistentClient(path=str(folder / "chroma"))
    collection = client.get_or_create_collection(
        "regulations", embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"model": EMBED_MODEL},
    )

    # resume a partial build without re-embedding saved chunks
    saved = set(collection.get(include=[])["ids"])
    todo = [row for row in rows if row["chunk_id"] not in saved]
    print(f"Chroma: {len(saved)} saved, {len(todo)} remaining")
    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i:i + BATCH_SIZE]
        texts = ["search_document: " + document(row) for row in batch]
        vectors = embed(texts)
        collection.add(
            ids=[row["chunk_id"] for row in batch],
            embeddings=vectors,
            documents=[row["text"] for row in batch],
            metadatas=[metadata(row) for row in batch],
        )
        done = len(saved) + i + len(batch)
        if i % (10 * BATCH_SIZE) == 0 or done == len(rows):
            print(f"Chroma: {done}/{len(rows)}", flush=True)

    ids = set(collection.get(include=[])["ids"])
    if ids != set(row["chunk_id"] for row in rows):
        raise ValueError("Chroma IDs differ from the input chunks")


def main():
    raw = CHUNKS.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = set(row["chunk_id"] for row in rows)
    if not rows or len(ids) != len(rows):
        raise ValueError("Expected nonempty chunks with unique IDs")
    folder = index_folder(raw)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Index: {folder.relative_to(ROOT)} ({EMBED_MODEL})", flush=True)
    build_bm25(rows, folder)
    build_vectors(rows, folder)
    print(f"Both indexes contain the same {len(rows)} chunk IDs.")


if __name__ == "__main__":
    main()
