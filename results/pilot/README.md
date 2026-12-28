# Five-example pilot

[Combined summary](summary.csv) · [Question templates](../../eval/questions.csv) · [Metric definitions and reproduction](../../eval/README.md)

The 12 configurations reuse the same three single-section questions, one multi-section question and one unanswerable question. The 60 responses are repeated measurements on five templates. A single grade changes a run's correctness by 20 percentage points. Use these files to check the workflow and inspect individual errors. The templates still need independent verification.

## Run details

- Both splits cover the same 99 parts and 4,793 sections. The 200-word split has 10,745 chunks and the 400-word split has 6,758. Each uses 50 words of overlap.
- Vector, BM25 and hybrid search each returned five passages. The on/off suffix controls the retrieval threshold. Both settings keep the evidence checks.
- Ollama ran locally on CPU with nomic-embed-text:v1.5 for embeddings and qwen3:4b-instruct for both answers and judging. Hand grades are blank. An empty agreement cell means there were no paired grades.
- Each configuration was run separately. Model output varied even on some identical retrievals. Differences between paired runs can reflect that variation as well as the threshold.
- Latency includes retrieval and generation for completed attempts. It excludes grading, index construction and failed attempts. Cold starts and prompt reuse can affect these times.
- During the first question in the 400-word BM25 run with the rule enabled, the local model stopped during grading. The runner automatically retried the question. Only the completed attempt appears in the results.

## Inspect the evidence

Each configuration folder includes `responses.csv`, a blind `review.csv` and a one-row `summary.csv`. Use the question ID to compare configurations. A hit means at least one gold section was retrieved. Citation accuracy counts distinct cited sections per response. It can be high even when the system abstains frequently.
