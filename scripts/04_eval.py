"""Run one local evaluation or rescore a saved run after hand grading."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import ABSTAIN, CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, JUDGE_MODEL
from config import JUDGE_PROVIDER, LLM_MODEL, TOP_K, USE_ABSTAIN_RULE
from eval.judge import grade
from metrics import summarize
from rag import CHUNKS, answer


FIELDS = ["id", "question", "type", "gold_sections", "gold_answer", "notes"]


def sections(value):
    if not value:
        return []
    return [part.strip() for part in value.split("|")]


def read_questions(path, examples):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if list(df.columns) != FIELDS:
        raise ValueError(f"Expected columns {FIELDS}")
    for name in FIELDS:
        df[name] = df[name].str.strip()
    marked = df["notes"].str.upper().str.startswith("EXAMPLE")
    df = df[marked == examples]
    if df.empty:
        raise ValueError("No matching rows. Use --examples for templates or add verified rows.")
    if df["id"].duplicated().any():
        raise ValueError("Question IDs must be unique")

    # check gold references against the exact corpus used for retrieval
    valid = set()
    with CHUNKS.open(encoding="utf-8") as file:
        for line in file:
            chunk = json.loads(line)
            valid.add(chunk["regulation"] + " " + chunk["section"])
    for row in df.to_dict("records"):
        key = row["id"]
        refs = sections(row["gold_sections"])
        if not key or not row["question"]:
            raise ValueError("Every row needs an ID and a question")
        if len(set(refs)) != len(refs) or not set(refs).issubset(valid):
            raise ValueError(f"{key} has duplicate or unknown sections")
        if row["type"] == "unanswerable":
            if refs or row["gold_answer"] not in ("", ABSTAIN):
                raise ValueError(f"{key} must have no sources and expect abstention")
        elif row["type"] in ("answerable", "multi_section"):
            minimum = 2 if row["type"] == "multi_section" else 1
            if len(refs) < minimum or row["gold_answer"] in ("", ABSTAIN):
                raise ValueError(f"{key} needs a gold answer and at least {minimum} section(s)")
        else:
            raise ValueError(f"{key} has an unknown type")
    return df.to_dict("records")


def get_evidence(result):
    # pair each claim with its own full chunk, not a neighboring section
    evidence = []
    for item in result["evidence"]:
        for chunk in result["chunks"]:
            if item["chunk_id"] == chunk["chunk_id"] and item["citation"] == chunk["citation"]:
                evidence.append(dict(item, passage=chunk["text"]))
                break
    return evidence


def evaluate(row, mode, k, rule):
    start = perf_counter()
    result = answer(row["question"], mode=mode, k=k, use_abstain_rule=rule)
    latency = perf_counter() - start
    gold = set(sections(row["gold_sections"]))
    retrieved = [chunk["citation"] for chunk in result["chunks"]]
    cited = set(result["citations"])
    evidence = get_evidence(result)
    expected = row["type"] == "unanswerable"

    # abstention is exact, so no judge call is needed for it
    correct = expected
    unsupported = None
    model = ""
    if not result["abstained"]:
        reference = row["gold_answer"] or ABSTAIN
        correct, supported, model = grade(row["question"], reference, result["answer"], evidence)
        if expected:
            correct = False
        sources = set(item["citation"] for item in evidence)
        complete = len(evidence) == len(result["evidence"]) and sources == cited
        unsupported = not (cited and complete and supported)

    out = row.copy()
    out["answer"] = result["answer"]
    out["abstained"] = int(result["abstained"])
    out["abstain_reason"] = result["abstain_reason"]
    out["retrieved"] = "|".join(retrieved)
    out["chunk_ids"] = "|".join(chunk["chunk_id"] for chunk in result["chunks"])
    out["citations"] = "|".join(sorted(cited))
    out["evidence"] = json.dumps(evidence, ensure_ascii=False)
    out["hit"] = int(bool(gold.intersection(retrieved))) if gold else None
    out["right_citations"] = len(cited.intersection(gold))
    out["citation_count"] = len(cited)
    out["correct"] = int(correct)
    out["unsupported"] = int(unsupported) if unsupported is not None else None
    out["latency_s"] = round(latency, 4)
    out["judge_used"] = model
    return out


def previous_rows(path, questions, settings):
    # only resume an unchanged sequence of questions and settings
    if not path.exists():
        return []
    rows = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    if len(rows) > len(questions):
        raise ValueError("The previous run has more questions")
    for saved, question in zip(rows, questions):
        expected = dict(question, **settings)
        for name, value in expected.items():
            if saved[name] != str(value):
                raise ValueError(f"Cannot resume with a different {name}")
    return rows


def run(args, folder, resume=False):
    if args.k < 1:
        raise ValueError("k must be positive")
    if JUDGE_PROVIDER not in ("local", "openai") or not JUDGE_MODEL:
        raise ValueError("Check JUDGE_PROVIDER and JUDGE_MODEL in config.py")
    if JUDGE_PROVIDER == "openai" and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Hosted grading requires OPENAI_API_KEY")
    questions = read_questions(args.questions, args.examples)
    if folder.exists() and not resume:
        raise ValueError("Run already exists. Pick another name or use --rescore.")
    folder.mkdir(parents=True, exist_ok=resume)
    settings = {"run": args.run, "examples": args.examples, "mode": args.mode,
                "k": args.k, "abstain_rule": args.abstain_rule, "chunk_size": CHUNK_SIZE,
                "overlap": CHUNK_OVERLAP, "answer_model": LLM_MODEL, "embed_model": EMBED_MODEL,
                "judge_provider": JUDGE_PROVIDER, "judge_model": JUDGE_MODEL}
    path = folder / "responses.csv"
    rows = previous_rows(path, questions, settings)
    if (folder / "review.csv").exists():
        if len(rows) != len(questions):
            raise ValueError("A completed review already exists for a different set")
        return

    for i in range(len(rows), len(questions)):
        row = questions[i]
        print(f"{i + 1}/{len(questions)} {row['id']} {row['question']}", flush=True)
        out = evaluate(row, args.mode, args.k, args.abstain_rule)
        out.update(settings)
        rows.append(out)
        print(out["answer"], flush=True)
        # keep completed rows if a later model call fails
        pd.DataFrame([out]).to_csv(path, mode="a", header=i == 0, index=False)

    # keep the model grades out of the hand review
    df = pd.DataFrame(rows)
    review = df[["id", "question", "gold_sections", "gold_answer", "answer", "citations", "evidence"]].copy()
    review["hand_correct"] = ""
    review.to_csv(folder / "review.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="New directory name under results/")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval/questions.csv")
    parser.add_argument("--examples", action="store_true", help="Use only marked example rows")
    parser.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    parser.add_argument("-k", type=int, default=TOP_K)
    parser.add_argument("--abstain-rule", action=argparse.BooleanOptionalAction, default=USE_ABSTAIN_RULE)
    parser.add_argument("--resume", action="store_true", help="Continue a matching partial run")
    parser.add_argument("--rescore", action="store_true", help="Read existing grades without model calls")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)?", args.run):
        parser.error("Use a run name or group/name with letters, numbers, underscores or hyphens")
    folder = ROOT / "results" / args.run
    try:
        if not args.rescore:
            run(args, folder, args.resume)
        summarize(folder)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
