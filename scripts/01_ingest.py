"""Download a dated copy of Title 48 and keep FAR and DFARS section text."""

import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
DATE = "2026-12-22"
SITE = "https://www.ecfr.gov"
URL = f"{SITE}/api/versioner/v1/full/{DATE}/title-48.xml"


def download():
    # cache the dated source for offline reruns
    path = DATA / "raw" / f"title-48-{DATE}.xml"
    if not path.exists():
        req = Request(URL, headers={"Accept-Encoding": "gzip"})
        with urlopen(req, timeout=120) as res:
            raw = res.read()
        if raw.startswith(b"\x1f\x8b"):
            raw = gzip.decompress(raw)
        if ET.fromstring(raw).find("./DIV1[@N='48']") is None:
            raise ValueError("Expected eCFR Title 48 XML")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    print("Source", URL)
    print("SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return ET.parse(path)


def plain(node):
    # keep inline emphasis attached to the surrounding punctuation
    for br in node.iter("br"):
        br.text = " "
    return " ".join("".join(node.itertext()).split())


def lines(node):
    # skip amendment history and editorial notes
    for child in node:
        tag = child.tag
        if tag in ("HEAD", "CITA", "EDNOTE"):
            continue
        if tag == "TR":
            yield " | ".join(plain(cell) for cell in child)
        elif tag == "img":
            yield f"[See source graphic {SITE}{child.get('src')}]"
        elif tag in ("EXTRACT", "NOTE", "EXAMPLE", "FTNT", "SCOL2", "MATH",
                     "DIV", "TABLE", "THEAD", "TBODY", "TFOOT"):
            yield from lines(child)
        else:
            yield plain(child)


def parse(root, reg, chapter, first, last):
    ch = root.find(f"./DIV1/DIV3[@N='{chapter}']")
    if ch is None:
        raise ValueError(f"Missing chapter {chapter}")
    rows = []
    seen = set()
    reserved = 0
    empty = 0
    total = 0

    # read subpart numbers from the hierarchy when present
    for part in ch.iter("DIV5"):
        num = part.get("N")
        if not num.isdigit() or not first <= int(num) <= last:
            continue
        total += len(part.findall(".//DIV8"))
        for group in [part] + part.findall("DIV6"):
            sub = group.get("N") if group.tag == "DIV6" else None
            for sec in group.findall("DIV8"):
                code = sec.get("N")
                head = plain(sec.find("HEAD")).lstrip("§ ")
                if "[reserved]" in head.lower() and len(sec) == 1:
                    reserved += 1
                    continue
                body = "\n".join(line for line in lines(sec) if line)
                if not body:
                    empty += 1
                    continue

                # reject duplicates and mismatched citations
                title = head.removeprefix(code).strip()
                if code in seen or not code.startswith(num + "."):
                    raise ValueError(f"Check {reg} part {num}, section {code}")
                if not title or title == head:
                    raise ValueError(f"Check heading for {code}: {head}")
                seen.add(code)
                rows.append({
                    "regulation": reg,
                    "part": num,
                    "subpart": sub,
                    "section": code,
                    "section_title": title,
                    "source_url": f"{SITE}/on/{DATE}/title-48/section-{code}",
                    "text": body,
                })

    if not rows or len(rows) + reserved + empty != total:
        raise ValueError(f"Unexpected {reg} section structure")
    parts = set(row["part"] for row in rows)
    print(f"{reg}: {len(parts)} parts, {len(rows)} sections "
          f"({total} entries, {reserved} reserved, {empty} without body)")
    return rows


def main():
    root = download()
    far = parse(root, "FAR", 1, 1, 53)
    dfars = parse(root, "DFARS", 2, 201, 253)
    folder = DATA / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in [("far", far), ("dfars", dfars)]:
        with (folder / f"{name}.json").open("w", encoding="utf-8") as out:
            json.dump(rows, out, ensure_ascii=False, indent=2)
            out.write("\n")
    print(f"Total: {len(far) + len(dfars)} sections")


if __name__ == "__main__":
    main()
