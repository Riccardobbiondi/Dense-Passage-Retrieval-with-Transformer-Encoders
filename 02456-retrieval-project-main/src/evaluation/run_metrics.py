"""
Retrieval metrics computed from saved run files (the JSONL written by
src.retrievers.ranking.save_run). One single definition for the whole project.

Definitions (per query, top-k of the run):
    P@k    = relevant in top k / k
    R@k    = relevant in top k / number of relevant documents of the query
    MRR@k  = 1 / rank of the first relevant document within the top k (0 if none)
Everything is averaged over queries. Queries with no relevant document are skipped.

Usage:
    python -m src.evaluation.run_metrics outputs/runs --ks 1 5 10 --md results/results.md --csv results/results.csv
"""

import argparse
import csv
import json
from pathlib import Path


# ----------------------------------------------------------------------------
# Per-query metrics (plain lists, binary relevance in ranked order)
# ----------------------------------------------------------------------------
def precision_at_k(relevancies, k):
    return sum(relevancies[:k]) / k


def recall_at_k(relevancies, n_relevant, k):
    return sum(relevancies[:k]) / n_relevant


def reciprocal_rank(relevancies, k):
    for rank, rel in enumerate(relevancies[:k], start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def query_scores(record, ks):
    """Metrics of one query record of a run file."""
    gold = set(record["relevant_document_ids"])
    rel = [1 if hit["document_id"] in gold else 0 for hit in record["hits"]]
    out = {}
    for k in ks:
        out[f"P@{k}"] = precision_at_k(rel, k)
        out[f"R@{k}"] = recall_at_k(rel, len(gold), k)
    kmax = max(ks)
    out[f"MRR@{kmax}"] = reciprocal_rank(rel, kmax)
    return out


# ----------------------------------------------------------------------------
# Run files
# ----------------------------------------------------------------------------
def load_run(path):
    """-> (metadata dict, list of query records)."""
    with open(path, encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        records = [json.loads(line) for line in stream if line.strip()]
    return meta, records


def evaluate_run(path, ks=(1, 5, 10)):
    """
    -> dict(meta, scores={metric: mean}, per_query={qid: {metric: value}}, n_queries)
    per_query lets you compare methods query by query or run significance tests.
    """
    meta, records = load_run(path)
    if max(ks) > meta["k"]:
        raise ValueError(f"{path}: run saved with k={meta['k']}, cannot compute @{max(ks)}")
    per_query = {
        r["query_id"]: query_scores(r, ks) for r in records if r["relevant_document_ids"]
    }
    if not per_query:
        raise ValueError(f"{path}: no query with relevant documents")
    names = next(iter(per_query.values())).keys()
    scores = {m: sum(q[m] for q in per_query.values()) / len(per_query) for m in names}
    return {"meta": meta, "scores": scores, "per_query": per_query, "n_queries": len(per_query)}


def run_label(meta):
    """Name shown in the table: explicit label, else method + parameters."""
    if meta.get("label"):
        return meta["label"]
    params = meta.get("parameters") or {}
    if params:
        return meta["method"] + " (" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")"
    return meta["method"]


def collect_runs(root, ks=(1, 5, 10)):
    """Evaluate every *.jsonl under root. -> list of evaluate_run results, sorted."""
    paths = [root] if Path(root).is_file() else sorted(Path(root).rglob("*.jsonl"))
    results = []
    for path in paths:
        res = evaluate_run(path, ks)
        res["path"] = str(path)
        results.append(res)
    results.sort(key=lambda r: (r["meta"]["dataset"], r["meta"]["split"], run_label(r["meta"])))
    return results


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def table_rows(results):
    """Group results by (dataset, split) -> list of row dicts."""
    groups = {}
    for res in results:
        meta = res["meta"]
        row = {"Method": run_label(meta), **res["scores"]}
        if "index_time_s" in meta:
            row["Index (s)"] = meta["index_time_s"]
        if "ms_per_query" in meta:
            row["ms/query"] = meta["ms_per_query"]
        groups.setdefault((meta["dataset"], meta["split"]), []).append(row)
    return groups


def to_markdown(groups, bold_best=True):
    lines = []
    for (dataset, split), rows in groups.items():
        columns = list(rows[0])
        metric_cols = [c for c in columns if c[:2] in ("P@", "R@") or c.startswith("MRR@")]
        best = {c: max(r[c] for r in rows) for c in metric_cols}
        lines += [f"### {dataset} ({split})", "", "| " + " | ".join(columns) + " |",
                  "|" + "|".join("---" for _ in columns) + "|"]
        for row in rows:
            cells = []
            for c in columns:
                v = row[c]
                if c == "Method":
                    cells.append(v)
                elif c in metric_cols:
                    s = f"{v:.3f}"
                    cells.append(f"**{s}**" if bold_best and len(rows) > 1 and v == best[c] else s)
                else:
                    cells.append(f"{v:.2f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def to_csv(groups, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = None
        for (dataset, split), rows in groups.items():
            for row in rows:
                full = {"dataset": dataset, "split": split, **row}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(full), extrasaction="ignore")
                    writer.writeheader()
                writer.writerow(full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="run file or folder containing *.jsonl run files")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--md", help="write the markdown tables here")
    parser.add_argument("--csv", help="write the results as CSV here")
    args = parser.parse_args()

    groups = table_rows(collect_runs(args.root, tuple(args.ks)))
    markdown = to_markdown(groups)
    print(markdown)
    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
    if args.csv:
        to_csv(groups, args.csv)


if __name__ == "__main__":
    main()