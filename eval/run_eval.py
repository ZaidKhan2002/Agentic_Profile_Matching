"""
Scores semantic, hybrid and hybrid_rerank against human relevance labels.

Run from the repo root:  python3 -m eval.run_eval
Writes eval/results.md (generated; never edit the numbers by hand).

eval/labels.json format:
    {
      "provenance": "who judged, how, when (free text)",
      "labels": [{"query_id": "q01", "resume_path": "resumes/resume_07.txt", "grade": 2}, ...]
    }
A bare list of label objects is also accepted. grade >= 1 means relevant.
Queries with no labels, or with no relevant resume, are excluded and listed.
"""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from eval.common import (
    EVAL_DIR, MODES, QUERIES_PATH, TOP_K, corpus_stats, embedding_cache, load_queries, run_modes,
)
from eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from rag_engine import job_matcher

LABELS_PATH = EVAL_DIR / "labels.json"
RESULTS_PATH = EVAL_DIR / "results.md"

METRICS = {
    "recall@5": lambda ranking, grades: recall_at_k(ranking, grades, k=5),
    "MRR": reciprocal_rank,
    "nDCG@10": lambda ranking, grades: ndcg_at_k(ranking, grades, k=10),
}
COMPARISONS = [("hybrid", "semantic"), ("hybrid_rerank", "hybrid")]
TIE = 1e-9


def load_labels(path):
    """Returns (grades {query_id: {resume_path: grade}}, provenance, sha256, count)."""
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if isinstance(data, list):
        items, provenance = data, None
    else:
        items, provenance = data["labels"], data.get("provenance")

    grades = {}
    for item in items:
        qid, resume, grade = item["query_id"], item["resume_path"], item["grade"]
        if not isinstance(grade, (int, float)) or grade < 0:
            raise ValueError(f"Bad grade {grade!r} for {qid} / {resume}")
        per_query = grades.setdefault(qid, {})
        if resume in per_query:
            raise ValueError(f"Duplicate label for {qid} / {resume}")
        per_query[resume] = grade
    return grades, provenance, hashlib.sha256(raw).hexdigest(), len(items)


def evaluate(queries, grades, n_pool):
    """Returns (per-query rows, excluded [(query_id, reason)], unjudged {mode: count})."""
    rows, excluded = [], []
    unjudged = {mode: 0 for mode in MODES}
    with embedding_cache():
        for query in queries:
            qid = query["id"]
            judged = grades.get(qid)
            if not judged:
                excluded.append((qid, "no labels"))
                continue
            relevant = sum(1 for g in judged.values() if g > 0)
            if relevant == 0:
                excluded.append((qid, "no relevant resume labelled"))
                continue

            rankings = run_modes(query, n_pool)
            scores = {}
            for mode, ranking in rankings.items():
                unjudged[mode] += sum(1 for path in ranking if path not in judged)
                scores[mode] = {name: fn(ranking, judged) for name, fn in METRICS.items()}
            rows.append({"query_id": qid, "relevant": relevant, "scores": scores})
    return rows, excluded, unjudged


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def win_loss(rows, mode, baseline, metric):
    wins, losses, ties = [], [], []
    for row in rows:
        diff = row["scores"][mode][metric] - row["scores"][baseline][metric]
        (wins if diff > TIE else losses if diff < -TIE else ties).append(row["query_id"])
    return wins, losses, ties


def render(rows, excluded, unjudged, meta):
    out = ["# Retrieval eval results", ""]
    out += [
        f"- Date: {meta['date']}",
        f"- Embedding model: {meta['embed_model']}",
        f"- Reranker: {meta['rerank_model']} (top {job_matcher.RERANK_POOL} hybrid results)",
        f"- Corpus: {meta['resumes']} resumes ({meta['chunks']} chunks)",
        f"- Queries: {meta['queries']} in queries.json, {len(rows)} evaluated, {len(excluded)} excluded",
        f"- Labels: {meta['labels_path']}, {meta['label_count']} judgements, sha256 {meta['labels_sha']}",
        f"- Labels provenance: {meta['provenance'] or 'not recorded in labels.json'}",
        f"- Settings: min_years=0, n_pool={meta['chunks']}, top_k={TOP_K}; "
        "relevant = grade >= 1; nDCG gain = grade; unjudged results count as grade 0",
        "",
        "## Means",
        "",
        "| metric | " + " | ".join(MODES) + " |",
        "|---" * (len(MODES) + 1) + "|",
    ]
    for metric in METRICS:
        means = [mean([r["scores"][mode][metric] for r in rows]) for mode in MODES]
        out.append(f"| {metric} | " + " | ".join(f"{v:.3f}" for v in means) + " |")

    out += ["", "## Per query", ""]
    header = ["query", "relevant"] + [f"{metric} {mode}" for metric in METRICS for mode in MODES]
    out.append("| " + " | ".join(header) + " |")
    out.append("|---" * len(header) + "|")
    for r in rows:
        cells = [r["query_id"], str(r["relevant"])]
        cells += [f"{r['scores'][mode][metric]:.3f}" for metric in METRICS for mode in MODES]
        out.append("| " + " | ".join(cells) + " |")

    out += ["", "## Wins / losses per query", ""]
    for mode, baseline in COMPARISONS:
        out += [f"**{mode} vs {baseline}**", "",
                "| metric | wins | losses | ties | won on | lost on |", "|---|---|---|---|---|---|"]
        for metric in METRICS:
            wins, losses, ties = win_loss(rows, mode, baseline, metric)
            out.append(f"| {metric} | {len(wins)} | {len(losses)} | {len(ties)} | "
                       f"{', '.join(wins) or '-'} | {', '.join(losses) or '-'} |")
        out.append("")

    out += ["## Excluded queries", ""]
    out += [f"- {qid}: {reason}" for qid, reason in excluded] or ["- none"]

    out += ["", "## Unjudged results in the top 10", ""]
    out.append(", ".join(f"{mode}: {unjudged[mode]}" for mode in MODES)
               + ("  (non-zero means eval/pool.json is out of date; re-pool and label the new resumes)"
                  if any(unjudged.values()) else ""))

    out += ["", "_Generated by `python3 -m eval.run_eval`. Do not edit by hand._", ""]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="Score the retrieval modes against eval/labels.json.")
    parser.add_argument("--queries", default=QUERIES_PATH)
    parser.add_argument("--labels", default=LABELS_PATH)
    parser.add_argument("--out", default=RESULTS_PATH)
    args = parser.parse_args()

    queries = load_queries(args.queries)
    grades, provenance, sha, label_count = load_labels(args.labels)
    known = {q["id"] for q in queries}
    for qid in sorted(set(grades) - known):
        print(f"Warning: labels for unknown query {qid} are ignored")

    resumes, chunks = corpus_stats()
    rows, excluded, unjudged = evaluate(queries, grades, n_pool=chunks)

    report = render(rows, excluded, unjudged, {
        "date": date.today().isoformat(),
        "embed_model": job_matcher.EMBED_MODEL,
        "rerank_model": job_matcher.RERANK_MODEL,
        "resumes": resumes,
        "chunks": chunks,
        "queries": len(queries),
        "labels_path": Path(args.labels).name,
        "label_count": label_count,
        "labels_sha": sha[:12],
        "provenance": provenance,
    })
    print(report)
    Path(args.out).write_text(report)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
