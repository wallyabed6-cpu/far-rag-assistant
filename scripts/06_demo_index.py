"""Build the portable MiniLM index once on a development machine."""

import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from portable import BUNDLE, MODEL, embed_cpu
from rag import CHUNKS, document

indexer = importlib.import_module("03_index")
BUILD = ROOT / "index/local/minilm"


def build():
    # isolate the build from the local Ollama indexes
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / "chunks.jsonl"
    if path.exists() and path.read_bytes() != CHUNKS.read_bytes():
        raise ValueError("Move the old index/local/minilm build before changing chunks")
    shutil.copyfile(CHUNKS, path)
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            rows.append(json.loads(line))
    indexer.build_bm25(rows, BUILD)

    # the text and metadata already live in chunks.jsonl
    client = chromadb.PersistentClient(path=str(BUILD / "chroma"))
    collection = client.get_or_create_collection(
        "regulations", embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}}, metadata={"model": MODEL},
    )
    saved = set(collection.get(include=[])["ids"])
    todo = [row for row in rows if row["chunk_id"] not in saved]
    for start in range(0, len(todo), 12):
        batch = todo[start:start + 12]
        vectors = embed_cpu([document(row) for row in batch])
        collection.add(ids=[row["chunk_id"] for row in batch], embeddings=vectors)
        if start % 120 == 0:
            print(f"MiniLM {collection.count()}/{len(rows)}", flush=True)
    if set(collection.get(include=[])["ids"]) != set(row["chunk_id"] for row in rows):
        raise ValueError("Incomplete portable index")
    print(f"Verified {len(rows)} MiniLM IDs")


def package():
    # the builder exits before we archive Chroma's database files
    archive = ROOT / "index/local/demo.zip"
    shutil.make_archive(str(archive.with_suffix("")), "zip", BUILD)
    BUNDLE.mkdir(parents=True, exist_ok=True)
    for old in BUNDLE.glob("part-*"):
        old.unlink()

    # small parts fit the GitHub connection's upload limit
    digest = hashlib.sha256()
    with archive.open("rb") as file:
        i = 0
        while part := file.read(1_500_000):
            digest.update(part)
            (BUNDLE / f"part-{i:02d}").write_bytes(part)
            i += 1
    BUNDLE.with_suffix(".sha256").write_text(digest.hexdigest() + "\n")
    print(f"Packaged {archive.stat().st_size:,} bytes in {i} parts")


if __name__ == "__main__":
    if "--build-only" in sys.argv:
        build()
    else:
        subprocess.run([sys.executable, __file__, "--build-only"], check=True)
        package()
