"""Compute one summary from saved responses and optional hand grades."""

import pandas as pd


def ratio(count, total):
    # a missing denominator is different from a zero score
    if not total:
        return None
    return round(float(count / total), 6)


def summarize(folder):
    df = pd.read_csv(folder / "responses.csv", dtype={"id": str}, keep_default_na=False)
    review = pd.read_csv(folder / "review.csv", dtype=str, keep_default_na=False)
    if df["id"].duplicated().any() or review["id"].duplicated().any():
        raise ValueError("Duplicate IDs in the results or review")
    if set(df["id"]) != set(review["id"]):
        raise ValueError("Keep all review rows and leave ungraded cells blank")
    answers = df.set_index("id")["answer"].astype(str)
    saved = review.set_index("id")["answer"]
    if not answers.equals(saved.reindex(answers.index)):
        raise ValueError("Review answers do not match the original responses")
    review["hand_correct"] = review["hand_correct"].str.strip()
    if not review["hand_correct"].isin(["", "0", "1"]).all():
        raise ValueError("Use 1, 0 or a blank for hand_correct")
    df = df.merge(review[["id", "hand_correct"]], on="id", validate="one_to_one")

    # count abstentions as positive predictions of an unanswerable question
    unknown = df["type"] == "unanswerable"
    abstained = df["abstained"] == 1
    true_abstain = (unknown & abstained).sum()
    false_abstain = (~unknown & abstained).sum()
    hits = pd.to_numeric(df.loc[~unknown, "hit"]).sum()
    unsupported = pd.to_numeric(df.loc[~abstained, "unsupported"]).sum()

    # compare only cases where the judge determined correctness
    graded = (df["hand_correct"] != "") & ~unknown & ~abstained
    hand = df.loc[graded, "hand_correct"].astype(int)
    agree = (hand == df.loc[graded, "correct"]).sum()

    settings = ["run", "examples", "mode", "k", "abstain_rule", "chunk_size", "overlap",
                "answer_model", "embed_model", "judge_provider", "judge_model"]
    summary = df.loc[0, settings].to_dict()
    summary["questions"] = len(df)
    summary["answerable"] = (~unknown).sum()
    summary["unanswerable"] = unknown.sum()
    summary["retrieval_hit_at_k"] = ratio(hits, (~unknown).sum())
    summary["citations"] = df["citation_count"].sum()
    summary["citation_accuracy"] = ratio(df["right_citations"].sum(), summary["citations"])
    summary["answer_correctness"] = ratio(df["correct"].sum(), len(df))
    summary["abstentions"] = abstained.sum()
    summary["abstain_precision"] = ratio(true_abstain, abstained.sum())
    summary["abstain_recall"] = ratio(true_abstain, unknown.sum())
    summary["false_abstain_rate"] = ratio(false_abstain, (~unknown).sum())
    summary["unsupported_answer_rate"] = ratio(unsupported, (~abstained).sum())
    summary["avg_latency_s"] = round(df["latency_s"].mean(), 4)
    summary["hand_graded"] = (df["hand_correct"] != "").sum()
    summary["judge_pairs"] = len(hand)
    summary["agreements"] = agree
    summary["judge_agreement"] = ratio(agree, len(hand))

    pd.DataFrame([summary]).to_csv(folder / "summary.csv", index=False)
    for name, value in summary.items():
        print(name, value if value is not None else "N/A")
    return summary
