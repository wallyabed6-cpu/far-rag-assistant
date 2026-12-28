"""Run after 02_chunk.py to check the generated file against the clean sections."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CHUNK_NAME, CHUNK_OVERLAP, CHUNK_SIZE


def check_section(row, lines, seen):
    # read exactly the windows expected from this section
    text = row["text"]
    words = text.split()
    start = 0
    end = 0
    rebuilt = ""
    while start < len(words):
        chunk = json.loads(next(lines))
        key = chunk["chunk_id"]
        assert key not in seen, key
        seen.add(key)
        for field in row:
            if field != "text":
                assert chunk[field] == row[field], (key, field)

        # verify the word window independently of the character offsets
        expected = words[start:start + CHUNK_SIZE]
        assert chunk["text"].split() == expected, key
        assert chunk["word_count"] == len(expected), key
        left = chunk["start_char"]
        right = chunk["end_char"]
        assert 0 <= left < right <= len(text), key
        assert text[left:right] == chunk["text"], key

        # append only the characters beyond the previous window
        assert left <= end < right, key
        rebuilt += chunk["text"][end - left:]
        end = right
        if start + len(expected) == len(words):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
    assert rebuilt == text, row["section"]


def main():
    data = ROOT / "data"
    seen = set()
    count = 0
    with (data / "chunks" / CHUNK_NAME).open(encoding="utf-8") as lines:
        for name in ["far", "dfars"]:
            path = data / "clean" / f"{name}.json"
            for row in json.loads(path.read_text(encoding="utf-8")):
                check_section(row, lines, seen)
                count += 1
        assert next(lines, None) is None, "Unexpected extra chunks"
    print(f"Verified {len(seen)} unique chunks and reconstructed {count} sections.")


if __name__ == "__main__":
    main()
