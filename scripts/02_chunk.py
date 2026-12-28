"""Split the clean FAR and DFARS sections into overlapping word windows."""

import json
import re
import sys
from pathlib import Path

# load settings from the project root when running this script directly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CHUNK_NAME, CHUNK_OVERLAP, CHUNK_SIZE


def split_section(row, size, overlap):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Use a positive size and an overlap from 0 to size - 1.")

    # slice the original string to preserve line breaks and table rows
    text = row["text"]
    words = list(re.finditer(r"\S+", text))
    if not words:
        raise ValueError(f"Empty section: {row['section']}")

    chunks = []
    start = 0
    while start < len(words):
        stop = min(start + size, len(words))
        left = words[start].start() if start else 0
        right = words[stop - 1].end()

        # keep trailing spaces in empty table cells and between adjacent windows
        if stop == len(words):
            right = len(text)
        elif overlap == 0:
            right = words[stop].start()

        # copy the citation from this section only
        chunk = row.copy()
        num = len(chunks) + 1
        chunk["chunk_id"] = f"{row['regulation']}:{row['section']}:{num}"
        chunk["start_char"] = left
        chunk["end_char"] = right
        chunk["word_count"] = stop - start
        chunk["text"] = text[left:right]
        chunks.append(chunk)

        # stop before creating a final chunk made entirely of overlap
        if stop == len(words):
            break
        start = stop - overlap
    return chunks


def main():
    data = ROOT / "data"
    folder = data / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / CHUNK_NAME
    temp = path.with_suffix(".tmp")
    total = 0
    print(f"Size: {CHUNK_SIZE} words, overlap: {CHUNK_OVERLAP} words")

    # replace the previous output only after both regulations finish
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        for reg in ["FAR", "DFARS"]:
            source = data / "clean" / f"{reg.lower()}.json"
            rows = json.loads(source.read_text(encoding="utf-8"))
            count = 0
            for row in rows:
                chunks = split_section(row, CHUNK_SIZE, CHUNK_OVERLAP)
                for chunk in chunks:
                    out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                count += len(chunks)
            total += count
            print(f"{reg}: {len(rows)} sections, {count} chunks")
    temp.replace(path)
    print(f"Total: {total} chunks in {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
