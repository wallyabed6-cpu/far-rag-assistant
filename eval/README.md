# Evaluating a run

Use the five **EXAMPLE ONLY** rows to check the workflow. They are templates for review. Leave them marked or delete them before building the real set. Their scores do not estimate accuracy on a held-out set.

The [example run](../results/example-check/) includes real local outputs and blank hand grades. For ex04 the first five results contained only one of two gold sections. It counted as a retrieval hit even though the assistant declined to answer. On ex03 the judge accepted an answer that omitted the exception in the template reference. These are good cases to check by hand.

## Try the examples

From the repository root, install the requirements, build the chunks and indexes as described in [data_notes.md](../data_notes.md), and start Ollama with both local models installed. Then run

```sh
python -m pip install -r requirements.txt
python tests/check_eval.py
python scripts/04_eval.py --run my-examples --examples
```

Each new run needs a unique name. The script saves one row per completed question in `results/<run>/responses.csv`. After the last question, it writes `review.csv` and `summary.csv`. Errors stop the run and leave any completed rows available for inspection. An interrupted run has no final summary. Use a new name to retry.

## Write your questions

Edit [questions.csv](questions.csv) or pass another CSV with `--questions`. Save it as UTF-8. A suggested target is roughly 100 verified questions, including about 20 that should trigger abstention. Write and verify the references before looking at model outputs.

| Column | How to fill it in |
| --- | --- |
| id | Use a unique identifier such as q001. |
| question | Write one self-contained question. |
| type | Use `answerable`, `multi_section` or `unanswerable`. |
| gold_sections | Use exact section labels such as `FAR 1.602-1\|FAR 1.602-2`. Separate multiple labels with a pipe. A multi-section question requires at least two distinct labels. Leave blank for unanswerable questions. |
| gold_answer | State the verified answer, including material conditions and exceptions. Leave blank for unanswerable questions. |
| notes | Record your source checks or other notes. A note beginning with EXAMPLE marks a template. |

A normal run excludes templates. The `--examples` option runs only templates. If there are no eligible questions, the script stops before loading a model.

```sh
python scripts/04_eval.py --run baseline --mode hybrid -k 5
```

Choose `vector`, `bm25` or `hybrid`. Pass `--no-abstain-rule` to disable the retrieval threshold while keeping the prompt and evidence checks. After changing the chunk settings, rebuild both chunks and indexes before evaluating. The summary records the settings from config.py.

## Review a sample

1. Open the run's `review.csv` before looking at `responses.csv`. The review file omits model grades. Select a sample independently of the scores.
2. Compare the answer with the gold answer and the cited text. In `hand_correct`, enter **1** for a fully correct answer or **0** for a material error or omission. Leave other cells blank. Keep all rows and original IDs. Sorting is fine.
3. Save the CSV and rerun the summary with the same run name.

```sh
python scripts/04_eval.py --run baseline --rescore
```

Rescoring reads the existing CSVs and only replaces `summary.csv`. It makes no model calls. The response file contains the ranked chunk IDs, section labels, claim-to-passage evidence, scores, timing, configuration and the model used for each judge call.

## How to read the summary

All rates are fractions from 0 to 1. An undefined rate is blank in the CSV and appears as N/A in the terminal.

| Metric | Calculation |
| --- | --- |
| retrieval_hit_at_k | Fraction of answerable and multi-section questions with at least one gold section in the top k. A hit does not establish full coverage. |
| citation_accuracy | Correctly cited gold labels divided by all cited labels. Count each distinct label once per response. A citation on an unanswerable question counts as incorrect. |
| answer_correctness | Fraction of all questions answered correctly. The judge checks substantive answers against their references. An abstention is correct only on an unanswerable question. An answer on an unanswerable question is always incorrect. |
| abstain_precision | Correct abstentions divided by all abstentions. |
| abstain_recall | Correct abstentions divided by all unanswerable questions. |
| false_abstain_rate | Abstentions on answerable or multi-section questions divided by all such questions. |
| unsupported_answer_rate | Fraction of non-abstaining answers with a missing citation, missing evidence or at least one claim the judge found unsupported by its own passage. |
| avg_latency_s | Mean elapsed seconds for retrieval, generation and answer checks. Includes cold starts and abstentions. Excludes judging and CSV writes. |
| judge_agreement | Exact matches between hand grades and judge correctness grades divided by paired grades. Deterministically scored cases are excluded. Compare hand_graded, judge_pairs and agreements to see the counts. |

## Judge settings

The fixed [rubric](judge.py) grades correctness and support separately. The default judge uses local Ollama and the same model as the assistant. It can repeat the assistant's mistakes. Inspect a hand-graded sample before relying on the results. A matching section number alone does not establish that a claim is supported.

For an optional hosted judge, set `JUDGE_PROVIDER = "openai"` and set `JUDGE_MODEL` to a compatible [structured output model](https://platform.openai.com/docs/guides/structured-outputs) in config.py. Supply `OPENAI_API_KEY` through the environment. Never commit a key. This option sends the question, reference, answer and cited evidence to OpenAI for grading and may incur charges. Retrieval, embeddings and answer generation stay local. Keep the default for offline work.
