# FAR/DFARS assistant · Pilot findings

**All 12 configurations retrieved a relevant section for the two-part question. None retrieved both required sections, and none answered it correctly.** This is the clearest reason to measure whether retrieval covers the whole question.

The pilot ran [five example questions](eval/questions.csv) under 12 settings. Nine settings scored 3/5 and three scored 2/5. The same five questions account for all 60 responses. One grade changes a configuration's score by 20 percentage points.

## Which configuration to carry forward

**Use 400-word vector search with the retrieval threshold off as a baseline for the next evaluation.** Among runs tied for the highest automated score, it had the lowest mean response time at 13.35 seconds. It found a reference section for all four answerable questions and both citations it produced matched the references. It also declined two answerable questions. The app still defaults to hybrid search with the threshold on.

The strongest reason to keep testing the threshold is its effect on the out-of-scope question. With the threshold on, all six runs skipped generation and averaged 0.27 seconds on that question. With it off, the model still declined in all six runs but averaged 22.18 seconds. A single geography question cannot establish how the rule handles plausible procurement questions outside the dataset.

## Results by configuration

Select a search mode to inspect that run's answers and evidence. Counts show how many observations each metric rests on.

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

**Abstention recall was 1/1 in every run.** Hit@5 credits any reference section in the first five passages. Citation accuracy counts distinct cited sections per response. The judge checked support only for substantive answers. A correct abstention counts toward the answer score. Turning the rule off preserved quote and citation validation. See the [combined CSV](results/pilot/summary.csv) and [scoring definitions](eval/README.md#how-to-read-the-summary).

## Five failures worth inspecting

### 1. Keyword search picked the wrong actor

In [200-word BM25 with the rule on](results/pilot/200-bm25-on/responses.csv), `ex01` asked how contracting officers should treat contractors. The top five missed FAR 1.602-2. The answer used FAR 22.1302 and attributed a contractor employment obligation to contracting officers. The quote matched the passage, but the actor changed. Reviewers should check who must take the stated action.

### 2. The confidence rule rejected a first-ranked match

On `ex02`, [400-word BM25](results/pilot/400-bm25-on/responses.csv) ranked FAR 1.104 first. That passage matched two of six distinct query terms after filtering. The best overlap in any passage was three of six, below the 60% cutoff. With the [rule off](results/pilot/400-bm25-off/responses.csv), the same five passages yielded a correct answer. Test whether an explicit section number embedded in a question should affect this check.

### 3. A correct retrieval still failed evidence validation

On the same question, [400-word vector search with the rule off](results/pilot/400-vector-off/responses.csv) ranked FAR 1.104 first and returned `invalid_evidence`. Across the pilot, **21 of 22 false abstentions** had this reason. The [validator](rag.py) rejects the entire response when a claim, passage reference or quote fails. The saved reason does not identify which check failed for this answer. Recording that detail would help target the next fix.

### 4. A partial match hid a missing section

For `ex04`, all runs found FAR 1.602-1 on delegated authority and missed FAR 1.602-2 on contractor treatment. Eleven declined to answer. [200-word vector search with the rule on](results/pilot/200-vector-on/responses.csv) answered, citing FAR 47.207-8 for part of the response. The judge flagged it as unsupported. Report the share of questions with **all required sections retrieved** alongside Hit@5 on the larger set.

### 5. The judge overlooked a missing exception

Every run received credit for `ex03`. In the [400-word hybrid response](results/pilot/400-hybrid-on/responses.csv), the answer made an unconditional statement about funding sources. The DFARS 201.104 passage and the reference both included an exception. The judge accepted the answer despite the [rubric](eval/judge.py) requiring material exceptions. The table preserves the original scores so a reviewer can audit that decision.

## Scope and limitations

- The [December 22, 2026 eCFR snapshot](data_notes.md) covers 99 parts and 4,793 sections. With 50 words of overlap, the 200-word split produced 10,745 chunks and the 400-word split produced 6,758.
- The examples still need independent verification. Local Qwen3 4B Instruct generated and judged the answers. No human grades were entered, so judge agreement is unknown.
- Mean latency covers retrieval and answer generation on CPU. It excludes grading, indexing and the [failed attempt that was retried](results/pilot/README.md#run-details). Model startup, prompt reuse and output variation limit timing comparisons.
- Before choosing a default, repeat the comparison on an independently verified set with more multi-section and out-of-scope questions. Grade a blind sample, including answers that omit exceptions, and report agreement with the judge.

This is a study tool, not legal advice.
