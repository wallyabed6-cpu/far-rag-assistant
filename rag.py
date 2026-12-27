"""Build search inputs and retrieve cited passages from the local indexes."""

import hashlib
import json
import os
import pickle
import re
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config import EMBED_MODEL, HYBRID_DEPTH, OLLAMA_URL, RRF_K, TOP_K


ROOT = Path(__file__).resolve().parent
CHUNKS = ROOT / "data/chunks/chunks.jsonl"


def index_folder(raw):
    # isolate different chunk files and embedding models
    key = hashlib.sha256(EMBED_MODEL.encode() + raw).hexdigest()[:16]
    return ROOT / "index/local" / key


def tokenize(text):
    # keep section numbers such as 252.204-7012 intact
    return re.findall(r"\d+\.\d+(?:-\d+)*|\w+", text.lower())


def document(row):
    # make the title and citation searchable in both indexes
    heading = f"{row['regulation']} {row['section']} {row['section_title']}"
    return heading + "\n" + row["text"]


def embed(texts):
    # reject oversized inputs instead of silently losing the end of a clause
    data = {"model": EMBED_MODEL, "input": texts, "truncate": False}
    data["options"] = {"num_thread": min(8, os.cpu_count() or 1)}
    req = Request(OLLAMA_URL + "/api/embed", data=json.dumps(data).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=300) as res:
            vectors = json.load(res)["embeddings"]
    except HTTPError as err:
        raise RuntimeError(err.read().decode()) from err
    except URLError as err:
        raise RuntimeError(f"Check that Ollama is running at {OLLAMA_URL}") from err
    if len(vectors) != len(texts) or not all(vectors):
        raise ValueError("Missing embeddings in the Ollama response")
    return vectors


@lru_cache(maxsize=1)
def load_chunks(modified):
    # a changed file timestamp invalidates the cached rows
    raw = CHUNKS.read_bytes()
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        rows[row["chunk_id"]] = row
    if not rows:
        raise ValueError("No chunks found. Run scripts/02_chunk.py first.")
    return index_folder(raw), rows


@lru_cache(maxsize=1)
def load_bm25(folder):
    # only load the local pickle built by 03_index.py
    with (folder / "bm25.pkl").open("rb") as file:
        return pickle.load(file)


@lru_cache(maxsize=1)
def load_vectors(folder):
    import chromadb

    client = chromadb.PersistentClient(path=str(folder / "chroma"))
    collection = client.get_collection("regulations", embedding_function=None)
    if collection.metadata["model"] != EMBED_MODEL:
        raise ValueError("The index and query embedding models differ.")
    return collection


def citation_ids(question, rows):
    # only restrict the scope when the entire input is a section reference
    pattern = r"(?:(DFARS|FAR)\s+)?(?:§\s*)?(\d{1,3}\.\d{3,4}(?:-\d+)*)\.?"
    match = re.fullmatch(pattern, question.upper())
    if not match:
        return None

    reg, section = match.groups()
    ids = []
    for key, row in rows.items():
        if row["section"] == section and (not reg or row["regulation"] == reg):
            ids.append(key)
    return ids


def keyword_search(folder, question, limit, allowed):
    ids, index = load_bm25(folder)
    scores = index.get_scores(tokenize(question))

    # exclude zero scores so unrelated chunks get no votes in fusion
    hits = []
    for key, score in zip(ids, scores):
        if score > 0 and (allowed is None or key in allowed):
            hits.append((key, float(score)))
    hits.sort(key=lambda hit: hit[1], reverse=True)
    return hits[:limit]


def vector_search(folder, question, limit, allowed, count):
    collection = load_vectors(folder)
    if collection.count() != count:
        raise ValueError("Incomplete vector index. Rerun scripts/03_index.py.")

    # use Nomic's query prefix and convert cosine distance to similarity
    vector = embed(["search_query: " + question])
    result = collection.query(
        query_embeddings=vector, n_results=limit, ids=allowed, include=["distances"]
    )
    hits = []
    for key, distance in zip(result["ids"][0], result["distances"][0]):
        hits.append((key, 1.0 - distance))
    return hits


def fuse(vector_hits, keyword_hits):
    # each list contributes one vote per chunk based on its rank
    scores = {}
    for hits in (vector_hits, keyword_hits):
        for rank, (key, _) in enumerate(hits, start=1):
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda hit: hit[1], reverse=True)


def retrieve(question, mode="hybrid", k=TOP_K):
    """Return up to k ranked chunks with their original text and citation."""
    if mode not in ("bm25", "vector", "hybrid"):
        raise ValueError("Choose bm25, vector or hybrid.")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer.")
    question = question.strip()
    if not tokenize(question):
        return []

    folder, rows = load_chunks(CHUNKS.stat().st_mtime_ns)
    allowed = citation_ids(question, rows)
    count = len(rows) if allowed is None else len(allowed)
    if count == 0:
        return []

    # rank a larger candidate pool before trimming hybrid results to k
    depth = max(k, HYBRID_DEPTH) if mode == "hybrid" else k
    limit = min(depth, count)
    if mode == "bm25":
        hits = keyword_search(folder, question, limit, allowed)
    elif mode == "vector":
        hits = vector_search(folder, question, limit, allowed, len(rows))
    else:
        vectors = vector_search(folder, question, limit, allowed, len(rows))
        keywords = keyword_search(folder, question, limit, allowed)
        hits = fuse(vectors, keywords)

    # copy each row so a later query cannot change earlier results
    results = []
    for key, score in hits[:k]:
        row = rows[key].copy()
        row["citation"] = f"{row['regulation']} {row['section']}"
        row["score"] = score
        results.append(row)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Find cited FAR and DFARS passages.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("-k", type=int, default=TOP_K)
    args = parser.parse_args()
    print(json.dumps(retrieve(args.question, args.mode, args.k), indent=2))
