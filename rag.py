"""Shared text and embedding helpers for the local indexes."""

import hashlib
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config import EMBED_MODEL, OLLAMA_URL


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
