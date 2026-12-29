# FAR/DFARS RAG Assistant

Search 4,793 federal contracting sections and verify each answer against a linked regulation and a direct quote.

**[Live Demo ↗](https://far-rag-assistant.streamlit.app/)** · [Pilot results](#pilot-results) · [Failure analysis](findings.md) · [Run locally](#run-locally)

[<img src="docs/hero.png" width="520" alt="The live assistant answers a contractor treatment question with a quote and a link to FAR 1.602-2.">](https://far-rag-assistant.streamlit.app/)

## The problem

What limits a contracting officer’s authority, and how must they treat contractors? In a [five-question pilot](eval/questions.csv), **all 12 configurations found the section on authority and missed the one on treatment**. On that question, every search counted as a hit, yet no answer earned credit.

The assistant uses retrieval-augmented generation (RAG) so readers can check each claim against the passages the model saw. The evaluation tracks retrieval, citations and answer quality separately.

## How it works

The [December 22, 2026 eCFR snapshot](data_notes.md) covers 99 parts of the Federal Acquisition Regulation (FAR) and the Defense Federal Acquisition Regulation Supplement (DFARS). Each of the 6,758 passages in the default index belongs to one section.

```mermaid
flowchart TD
    A[Import eCFR sections] --> B[Split into overlapping passages]
    B --> C[Hybrid search combines vector and keyword rankings]
    C --> D{Strong enough match?}
    D -->|Yes| E[Draft a cited answer from the top five passages]
    E --> F{Does every claim have a matching quote?}
    F -->|Yes| G[Show answer and sources]
    D -->|No| H[Abstain and flag for review]
    F -->|No| H
```

**Vector** search uses ChromaDB to find related meanings. **BM25** looks for matching terms. **Hybrid**, the default, combines both rankings using reciprocal rank fusion. The [evidence checks](rag.py) can verify a quote even when the model misinterprets it.

## Pilot results

The pilot reused **five examples across 12 configurations** for 60 responses. Qwen3 4B Instruct generated and graded the answers locally. No human grades were recorded.

| Measure | Pilot finding |
| --- | --- |
| Retrieval | Hybrid and vector search found a reference section in the top five for 4/4 answerable questions. BM25 did so for 3/4. |
| Answer quality | With 200-word passages, hybrid scored 3/5 versus 2/5 for vector. At 400 words, both scored 3/5. |
| Abstention | All runs declined the one out-of-scope question. Failed evidence checks accounted for 21 of 22 declines on answerable questions. |

Among the nine runs scoring 3/5, [400-word vector search with the threshold off](results/pilot/400-vector-off/responses.csv) was fastest at 13.35 seconds per question. It still declined two answerable questions. The next test should use that run as a baseline and track how often retrieval finds **every** required section.

<details>
<summary><strong>Compare all 12 configurations and open the individual responses</strong></summary>

Each split uses a 50-word overlap. The rule checks retrieval strength before generation. Quote validation stays on in every run. Hit@5 counts questions with any reference section in the first five passages. Answer scores include correct abstentions. The final column measures mean retrieval and generation time in seconds.

| Words | Search | Rule | Hit@5 | Correct citations | Correct answers | Abstention precision | False abstentions | Unsupported answers | Mean seconds |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | [Vector](results/pilot/200-vector-on/responses.csv) | On | 4/4 | 2/3 | 2/5 | 1/3 | 2/4 | 1/2 | 23.56 |
| 200 | [Vector](results/pilot/200-vector-off/responses.csv) | Off | 4/4 | 1/1 | 2/5 | 1/4 | 3/4 | 0/1 | 16.28 |
| 200 | [BM25](results/pilot/200-bm25-on/responses.csv) | On | 3/4 | 2/3 | 3/5 | 1/2 | 1/4 | 1/3 | 20.48 |
| 200 | [BM25](results/pilot/200-bm25-off/responses.csv) | Off | 3/4 | 2/3 | 3/5 | 1/2 | 1/4 | 1/3 | 13.96 |
| 200 | [Hybrid](results/pilot/200-hybrid-on/responses.csv) | On | 4/4 | 2/2 | 3/5 | 1/3 | 2/4 | 0/2 | 19.70 |
| 200 | [Hybrid](results/pilot/200-hybrid-off/responses.csv) | Off | 4/4 | 2/2 | 3/5 | 1/3 | 2/4 | 0/2 | 15.09 |
| 400 | [Vector](results/pilot/400-vector-on/responses.csv) | On | 4/4 | 2/2 | 3/5 | 1/3 | 2/4 | 0/2 | 18.04 |
| 400 | [Vector](results/pilot/400-vector-off/responses.csv) | Off | 4/4 | 2/2 | 3/5 | 1/3 | 2/4 | 0/2 | 13.35 |
| 400 | [BM25](results/pilot/400-bm25-on/responses.csv) | On | 3/4 | 1/4 | 2/5 | 1/3 | 2/4 | 1/2 | 31.92 |
| 400 | [BM25](results/pilot/400-bm25-off/responses.csv) | Off | 3/4 | 2/5 | 3/5 | 1/2 | 1/4 | 1/3 | 26.57 |
| 400 | [Hybrid](results/pilot/400-hybrid-on/responses.csv) | On | 4/4 | 2/2 | 3/5 | 1/3 | 2/4 | 0/2 | 27.46 |
| 400 | [Hybrid](results/pilot/400-hybrid-off/responses.csv) | Off | 4/4 | 2/2 | 3/5 | 1/3 | 2/4 | 0/2 | 16.32 |

Abstention recall was 1/1 for every row. Citation counts cover distinct cited sections per response. Unsupported answer rates cover only questions the assistant answered. See [metric definitions](eval/README.md#how-to-read-the-summary) and the [summary CSV](results/pilot/summary.csv).

</details>

[Inspect five failures](findings.md) · [Review the pilot data](results/pilot/README.md) · [See the grading rubric](eval/judge.py)

## Try the public demo

Choose **How must contracting officers treat contractors?** in the [live demo](https://far-rag-assistant.streamlit.app/). Expand **Retrieved passages** and compare the quote with FAR 1.602-2(b). Then select **New chat** and try the out-of-scope question.

<details>
<summary><strong>See the walkthrough in three screenshots</strong></summary>

**1. Choose a question and search mode.**

![The demo offers four acquisition questions and an out-of-scope example.](docs/start.png)

**2. Check the section marked Cited.**

![The third passage shows FAR 1.602-2, including the wording in paragraph (b) used in the answer.](docs/passage.png)

**3. Check what happens when the sources are insufficient.**

![A geography question triggers an abstention and a human review notice.](docs/review.png)

</details>

## Run locally

<details>
<summary><strong>Set up Ollama and reproduce the pilot</strong></summary>

Use Python 3.12 and a running Ollama installation. In a fresh virtual environment, run these commands from the repository root. The [clean sections](data/clean/) are included. The first index build embeds all 6,758 passages.

```sh
python -m pip install -r requirements.txt
ollama pull nomic-embed-text:v1.5
ollama pull qwen3:4b-instruct
python scripts/02_chunk.py
python scripts/03_index.py
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Search and generation work offline after setup. Opening eCFR links requires internet access.

To repeat the pilot with a fresh run name, run `python scripts/05_experiments.py --run my-pilot --examples`. The [evaluation guide](eval/README.md) explains how to add verified questions, review answers blind and compare human grades with the model judge.

</details>

## Scope and limitations

- **Study tool, not legal advice.** This dated snapshot excludes agency deviations, guidance and appendices. Check the current regulation before relying on an answer.
- **Five examples limit what the scores tell us.** The references still need independent verification. The automated judge accepted an answer that omitted an exception. One changed grade moves a run's score by 20 percentage points.
- **The demo uses different models.** The pilot used Nomic embeddings and local Qwen. The public app uses MiniLM embeddings and hosted GPT-6 Luna. The pilot scores apply only to the local setup.
- **Use public information only.** The demo can send your question and retrieved text to OpenAI. It accepts up to 100 submissions per UTC day on one server. See [DEPLOY.md](DEPLOY.md) for setup, secrets and usage limits.
