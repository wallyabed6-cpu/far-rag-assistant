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

## Build the local indexes

Use Python 3.12 and a running [Ollama](https://ollama.com/download) instance. Start the desktop app or run `ollama serve` in a separate terminal. Install the packages and download the model once. The build can then run offline from the two clean JSON files.

```sh
python -m pip install -r requirements.txt
ollama pull nomic-embed-text:v1.5
python scripts/02_chunk.py
python tests/check_chunks.py
python scripts/03_index.py
python tests/check_index.py
```

The builder uses the regulation name, section number, title and passage text for both indexes.

- BM25Okapi lowercases terms and preserves identifiers such as `252.204-7012`. The local pickle stores the ordered chunk IDs alongside the index. Only load a pickle you built or trust.
- Chroma stores the original passage, citation metadata and an Ollama vector for each chunk ID. A missing subpart is omitted in Chroma. The collection uses cosine distance. [Nomic's model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) specifies `search_document: ` for passages and `search_query: ` for later queries.
- The script sends 16 passages per [local embedding request](https://docs.ollama.com/api/embed) by default. It disables truncation. If a passage exceeds the model context, lower the word limit in `config.py` and rebuild the chunks before retrying.

The model tag and chunk file determine the subfolder under `index/local/`. Changing either creates a separate build. The folder contains `bm25.pkl` and `chroma/` and stays out of Git. If a build stops, rerun `python scripts/03_index.py`. It rebuilds BM25, skips saved vectors and checks that both indexes cover the same IDs. Run one build at a time. If you replace model weights under the same tag or change the document format, move the old folder aside before rebuilding.

The verification script reopens the saved files without Ollama. It checks every BM25 term frequency, the IDs in both indexes, the original text and metadata, and the dimensions and length of each vector. Retrieval quality will be evaluated separately.

### Local build check

The December 26, 2026 CPU run used Python 3.12, Ollama 0.40.26, `nomic-embed-text:v1.5`, ChromaDB 1.5.9 and rank_bm25 0.2.2. Building both indexes took 33 minutes 32 seconds on this machine, excluding installation and model downloads.

| Regulation | Chunks | BM25 entries | Chroma vectors |
| --- | ---: | ---: | ---: |
| FAR | 4,434 | 4,434 | 4,434 |
| DFARS | 2,324 | 2,324 | 2,324 |
| Total | 6,758 | 6,758 | 6,758 |

The vectors have 768 dimensions. Ollama reported zero truncated inputs. The longest passage with its heading and prefix used 1,671 tokens. The local files totaled about 105.3 MiB. The largest individual file was 78.5 MiB. These sizes describe this local build only.

The checks passed in a new process. A repeat run with Ollama stopped found 6,758 stored IDs and needed zero new embeddings. In a separate five-chunk test, deleting one vector and rerunning the builder restored only that missing vector.

## Search the local indexes

Run these commands from the repository root after building the indexes. BM25 works with Ollama stopped. Vector and hybrid search require the local embedding model.

```sh
python rag.py "FAR 15.304" --mode bm25 -k 2
python rag.py "What are the duties of a contracting officer?" --mode vector -k 5
python rag.py "What is the deadline to report a cyber incident to DoD?" --mode hybrid -k 5
python tests/check_retrieval.py
```

In Python, call `retrieve(question, mode="hybrid", k=5)` from `rag.py`. The default count comes from `TOP_K`. Each result contains the chunk text, ID, section title, citation, dated source URL, original metadata and score. Several passages can share one section. The CLI prints the same data as JSON.

| Mode | How results are ranked |
| --- | --- |
| `bm25` | Score the query terms against the saved BM25 index. Omit chunks with zero matches. |
| `vector` | Embed the question with the Nomic query prefix and rank by cosine similarity in Chroma. |
| `hybrid` | Rank up to 50 candidates from each mode, or more if k is larger. For each chunk, sum 1 / (60 + rank) across the lists where it appears. Ranks start at 1. |

The hybrid settings are `HYBRID_DEPTH` and `RRF_K`. A chunk that appears in both lists gets two contributions and one result. Equal fusion scores keep the order in which chunks were first seen, starting with the vector list. The score scales differ by mode. A score alone does not establish that a passage answers a question.

All modes limit a citation-only lookup such as `DFARS 252.204-7012` to that section. A missing section returns an empty list. Full questions, including ones that mention a citation, search the entire corpus. The citation filter is shared across modes and should be accounted for when interpreting evaluation results.

### Example from the retrieval check

For “What are the duties of a contracting officer?” the first vector result was FAR 1.602-2 (Responsibilities). Hybrid placed it second behind FAR 1.604 (Contracting Officer’s Representative). BM25 returned DFARS 252.229-7001 (Tax Relief) first. This example illustrates a ranking error. The checks verify passage identity, ordering, citations and fusion mechanics. They do not grade answer quality.

## Generate a cited answer locally

With the existing indexes and Ollama running, download the [Qwen3 4B instruction model](https://ollama.com/library/qwen3:4b-instruct) once. It is separate from the embedding model. Changing the answer model leaves both indexes intact.

```sh
ollama pull qwen3:4b-instruct
python rag.py "How must contracting officers treat contractors?" --answer
python rag.py "What is the capital of France?" --answer
python tests/check_answer.py
```

The CLI still returns raw retrieval results when you omit `--answer`. Choose `--mode bm25`, `--mode vector` or `--mode hybrid` to change retrieval. Even BM25 needs Ollama to generate an answer. The generation setting `MODE` in `config.py` defaults to `local`. No hosted service is configured.

In Python, `answer(question, mode="hybrid", k=5, use_abstain_rule=True)` returns these fields.

| Field | Contents |
| --- | --- |
| `answer` | Text with a bracketed section citation after each claim, or the fallback message |
| `citations` | Unique cited sections in order of first use |
| `evidence` | Each claim with its supporting quote, citation, chunk ID and dated source URL |
| `chunks` | All retrieved passages, including those the model did not cite |
| `abstained` | True when the assistant returns the fallback |
| `needs_human_review` | True for every abstention, including when the optional check is off |
| `abstain_reason` | One of the reasons below, or `None` for a cited answer |

The prompt limits the model to the numbered passages. It requests up to three short claims through [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs). The app matches each supporting quote to the specified chunk, allowing differences in capitalization, whitespace and outer punctuation. It takes the quote and citation from the source. Empty retrievals, missing evidence, invalid passage numbers and malformed or cut-off claims produce the same response.

> I can't find this in the FAR/DFARS

A connection or model error is reported separately. The quote check verifies that the text appears in the cited passage. A real quote can still be misinterpreted, omit an exception or address a different question. Read the full linked section before relying on an answer. This is a study tool and does not provide legal advice.

## Check retrieval strength before generation

The optional check runs after retrieval. A weak match returns the exact fallback, keeps the retrieved chunks available for review and skips the answer model. Vector and hybrid retrieval still use the embedding model. A citation-only lookup that finds the requested section bypasses this score check because its results were already restricted to that section.

| Mode | When the check allows generation |
| --- | --- |
| Vector | The top cosine similarity is at least `MIN_COSINE` (0.65). |
| BM25 | At least one returned passage, including its heading, contains at least `MIN_TERM_COVERAGE` (60%) of distinct query terms after removing common words. |
| Hybrid | A returned passage passes either test. The original cosine is retained when available. The fused rank score only orders the results. |

These cutoffs are starting assumptions based on a few development queries. They are not calibrated probabilities. A keyword match can miss paraphrases, while a high cosine score can occur for a related but unanswerable question. Tune the cutoffs on separate development data before reporting final results.

Set `USE_ABSTAIN_RULE` in `config.py` or override it for a single call with `use_abstain_rule=False`. The switch controls only this retrieval check. Both settings keep the same prompt, required evidence and citation checks. The CLI prints review notices separately on standard error.

```sh
python rag.py "What is the capital of France?" --answer --abstain-rule
python rag.py "What is the capital of France?" --answer --no-abstain-rule
python tests/check_abstain.py
```

| Reason | What happened |
| --- | --- |
| `no_results` | Retrieval returned no passages. |
| `low_confidence` | No returned passage passed the enabled retrieval check. |
| `model_abstained` | The model returned an empty claims list. |
| `invalid_output` | The generated response was cut off, unreadable or missing its claims field. |
| `invalid_evidence` | A claim, passage reference or supporting quote failed validation. |

An Ollama connection failure or missing index still raises an error. It should not be counted as an abstention. A false review flag only means the answer passed the checks. It does not certify correctness.

## Run the local chat

From the repository root, activate your Python 3.12 environment and start Ollama. Install the requirements and pull the models once. For a fresh checkout, build the chunks and indexes from the included clean sections.

```sh
python -m pip install -r requirements.txt
ollama pull nomic-embed-text:v1.5
ollama pull qwen3:4b-instruct
python scripts/02_chunk.py
python scripts/03_index.py
python -m streamlit run app.py
```

If you already have both models and matching indexes, update the requirements and run the last command. Open the local URL printed by Streamlit. Try “How must contracting officers treat contractors?” or enter a section such as `FAR 15.304`. Hybrid is the default. Switching modes affects the next question. Each question stands alone, and **New chat** clears the session history.

Read each claim alongside its quote. Select a citation to open the dated eCFR section in a browser, or expand **Retrieved passages** to inspect the full local chunks in rank order. The cited chunks are marked. A review warning explains why the assistant declined to answer. Even then, any retrieved passages remain available. Opening external links requires internet access. Local search and generation can run offline after setup.

This is a study tool, not legal advice. The linked edition may differ from the current rule. A matching quotation does not prove the model interpreted it correctly.

Run `python tests/check_interface.py` for a quick interface check with fixed inputs. It runs without Ollama or the local indexes.
