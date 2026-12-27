# FAR and DFARS data notes

Pulled December 26, 2026 (Eastern) from the [eCFR Title 48 XML for December 22, 2026](https://www.ecfr.gov/api/versioner/v1/full/2026-12-22/title-48.xml).
December 22 was the latest available date for Title 48 in the [eCFR titles feed](https://www.ecfr.gov/api/versioner/v1/titles.json) when checked. The edition date is fixed so the text and citations stay together.

The [Acquisition.gov FAR](https://www.acquisition.gov/far) and [DFARS](https://www.acquisition.gov/dfars) pages offer DITA XML. The DFARS archive served during this pull contained files dated July 15, 2025, while the page listed a May 7, 2026 change. File dates alone cannot establish the edition. Using one dated eCFR export avoids combining uncertain vintages. The scope is the codified rules, excluding agency deviations, guidance, PGI and appendices. This is a study dataset and may lag changes.

## Coverage

| Regulation | Chapter and part range | Parts with text | XML section entries | Reserved | Other entries without body text | Saved sections |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FAR | 1, parts 1–53 | 51 | 3,399 | 132 | 154 | 3,113 |
| DFARS | 2, parts 201–253 | 48 | 1,929 | 73 | 176 | 1,680 |
| Total | | 99 | 5,328 | 205 | 330 | 4,793 |

FAR parts 20 and 21 are reserved. The DFARS chapter has no parts 220, 221, 238, 240 or 248. DFARS part 270 falls outside the requested range. No other part was cut for size. A reserved range counts as one XML entry. Many empty entries are headings for separately numbered children, such as FAR 1.602. The children keep their own citations.

## Reproduce the pull

Run `python scripts/01_ingest.py` from the repository root with Python 3.12. Only the standard library is needed. The first run requests compressed XML. Later runs use the ignored cache in `data/raw/`. Remove the dated cache file to fetch the same edition again.

The SHA-256 digest of the uncompressed XML was `c2a507c3387e281d0fea0e8e90b6ef13c18615d825596796d25322ae84bf4415`.

The script writes UTF-8 arrays in `data/clean/far.json` and `data/clean/dfars.json`. Each row contains regulation, part, subpart, section, section_title, source_url and text. Identifiers are strings. The 194 sections directly under a part have a null subpart. The dated links for [FAR 15.304](https://www.ecfr.gov/on/2026-12-22/title-48/section-15.304) and [DFARS 252.204-7012](https://www.ecfr.gov/on/2026-12-22/title-48/section-252.204-7012) were checked against the page titles.

## Parsing and checks

- Keep paragraph labels, clause text, alternates and footnotes. Store the section heading separately and omit editorial notes and amendment history.
- Normalize whitespace and separate blocks with newlines. The 140 tables use one line per row and pipes between cells. Spanning cells and visual layout can be ambiguous.
- Eleven graphics across nine sections are linked in the text. Their contents, including some formulas, require a visual check at the source. No OCR was performed.
- The initial review checked all 4,793 bodies against the corresponding XML text, ignoring whitespace, table separators and added graphic links. No mismatches or duplicate section IDs were found. This checks transcription only. The two JSON files also matched byte for byte after an offline rerun.

## Build and verify chunks

Run these commands from the project root. Both run offline with standard Python.

```sh
python scripts/02_chunk.py
python tests/check_chunks.py
```

The defaults in `config.py` are 400 words per chunk and 50 words of overlap. Change `CHUNK_SIZE` and `CHUNK_OVERLAP` to try another setting, then rerun both commands. The overlap must be between zero and one less than the chunk size. The script counts whitespace-separated words. Model token counts can differ, and a window can cut through a sentence or table.

The generated `data/chunks/chunks.jsonl` stays local. Each line contains one chunk with the original section metadata, a word count and a chunk ID such as `FAR:15.304:2`. Numbering starts at 1 for each section. IDs refer to a specific build, so rebuild downstream indexes after changing the settings. The text is an exact slice of the section from `start_char` (inclusive) to `end_char` (exclusive).

| Regulation | Sections | Chunks at 400 words with 50 overlapping |
| --- | ---: | ---: |
| FAR | 3,113 | 4,434 |
| DFARS | 1,680 | 2,324 |
| Total | 4,793 | 6,758 |

Of the 4,793 sections, 3,931 fit in a single chunk and 862 required multiple chunks. The check verifies unique IDs, metadata, word windows and character offsets, then reconstructs each section exactly, including whitespace in empty table cells.
