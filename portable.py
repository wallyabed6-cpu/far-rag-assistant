"""Shared CPU embeddings for the prebuilt index and its queries."""

import atexit
import hashlib
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


MODEL = "all-MiniLM-L6-v2"
BUNDLE = Path(__file__).resolve().parent / "index/demo"


@lru_cache(maxsize=1)
def load_index():
    from rag import parse_chunks

    # give Chroma a writable copy shared by this server's visitors
    folder = Path(tempfile.mkdtemp(prefix="far-demo-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    path = folder / "demo.zip"
    with path.open("wb") as out:
        for part in sorted(BUNDLE.glob("part-*")):
            with part.open("rb") as file:
                shutil.copyfileobj(file, out)

    # verify the archive before opening the BM25 pickle
    expected = BUNDLE.with_suffix(".sha256").read_text().strip()
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("The demo archive is incomplete or changed")
    with ZipFile(path) as archive:
        archive.extractall(folder)
    path.unlink()
    return folder, parse_chunks((folder / "chunks.jsonl").read_bytes())


@lru_cache(maxsize=1)
def encoder():
    model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    # let Chroma fetch and verify its model before using the tokenizer
    model(["warmup"])
    return model


def windows(text, tokenizer):
    # split at a word boundary until every piece fits the model
    if not tokenizer.encode(text).overflowing:
        return [text]
    words = text.split()
    if len(words) < 2:
        raise ValueError("Cannot split this input into smaller pieces")
    mid = len(words) // 2
    left = windows(" ".join(words[:mid]), tokenizer)
    right = windows(" ".join(words[mid:]), tokenizer)
    return left + right


def embed_cpu(texts):
    model = encoder()
    pieces = []
    counts = []
    for text in texts:
        parts = windows(text, model.tokenizer)
        pieces.extend(parts)
        counts.append(len(parts))

    # combine the pieces into one vector per original passage
    vectors = model(pieces)
    output = []
    start = 0
    for count in counts:
        mean = sum(vectors[start:start + count]) / count
        output.append(mean.tolist())
        start += count
    return output
