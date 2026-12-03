"""
Per-query comparison of a lexical run (BM25) with one or more dense runs (DPR), from the run files.

    python reporting/analyze_lexical_vs_dense.py outputs/runs/fiqa/test/bm25_top10_all.jsonl \
        outputs/runs/fiqa/test/dpr_default_top10_all.jsonl outputs/runs/fiqa/test/dpr_bert_top10_all.jsonl

The first run is the reference. Writes <out>/<dataset>_analysis.md and <out>/<dataset>_per_query.csv.

Contents:
  - MRR@k / R@k / hit@k per method, paired difference vs the reference (bootstrap 95% CI, Wilcoxon p)
  - hit contingency (both / only reference / only dense / neither) and per-query win/tie/loss on RR
  - oracle MRR (best of the two per query): upper bound for a hybrid
  - breakdown by lexical overlap between the query and its relevant passage, and by query length
  - examples where each side wins clearly
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))  # project root, for `src` and the top-level scripts

from src.evaluation.run_metrics import load_run


STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves s t don can't won't i'm it's what's
""".split())

OVERLAP_BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
LENGTH_BINS = [(1, 3), (4, 5), (6, 8), (9, 1000)]


def content_terms(text):
    return {t for t in re.findall(r"[^\W_]+", text.lower()) if t not in STOPWORDS}


def per_query(records, k):
    """{query_id: dict(rr, recall, hit, first_rank, top1)}"""
    out = {}
    for r in records:
        gold = set(r["relevant_document_ids"])
        if not gold:
            continue
        hits = r["hits"][:k]
        ranks = [h["rank"] for h in hits if h["document_id"] in gold]
        first = min(ranks) if ranks else None
        out[r["query_id"]] = {
            "rr": 1.0 / first if first else 0.0,
            "recall": len(ranks) / len(gold),
            "hit": 1.0 if ranks else 0.0,
            "first_rank": first,
            "top1": hits[0]["document_id"] if hits else None,
            "gold": sorted(gold),
        }
    return out


def bootstrap_ci(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def snippet(text, n=220):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def fmt(x, d=3):
    return f"{x:.{d}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="reference run (lexical) first, then dense runs")
    parser.add_argument("--out", default=str(ROOT_DIR / "outputs" / "analysis"))
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()

    loaded = [load_run(p) for p in args.runs]
    metas = [m for m, _ in loaded]
    dataset, split = metas[0]["dataset"], metas[0]["split"]
    k = min(m["k"] for m in metas)
    for m in metas:
        assert (m["dataset"], m["split"]) == (dataset, split), "all runs must be on the same dataset/split"
    labels = [m.get("label", m["method"]) for m in metas]
    scores = [per_query(records, k) for _, records in loaded]
    qids = sorted(set.intersection(*[set(s) for s in scores]))

    # texts for overlap and examples
    from src.data_utils.corpus import Corpus, get_queries
    corpus = Corpus(dataset_name=dataset, base_dir=ROOT_DIR / "retrieval_data")
    qtext = {q.id: q.text for q in get_queries(corpus, split=split)}
    passages = corpus.passages

    overlap, qlen = {}, {}
    for qid in qids:
        terms = content_terms(qtext[qid])
        qlen[qid] = len(terms)
        gold = scores[0][qid]["gold"]
        overlap[qid] = max(len(terms & content_terms(passages[d])) / len(terms) for d in gold) if terms else 0.0

    ref = labels[0]
    L = []  # markdown lines
    L.append(f"# Lexical vs dense retrieval — {dataset} ({split})\n")
    L.append(f"{len(qids)} queries with at least one relevant passage, top-{k}. Reference: **{ref}**.\n")

    # 1. overall
    L.append("## Overall\n")
    L.append(f"| Method | MRR@{k} | R@{k} | hit@{k} | Δ MRR vs {ref} [95% CI] | Wilcoxon p |")
    L.append("|---|---|---|---|---|---|")
    rr = {lab: np.array([s[q]["rr"] for q in qids]) for lab, s in zip(labels, scores)}
    for lab, s in zip(labels, scores):
        rec = np.mean([s[q]["recall"] for q in qids]); hit = np.mean([s[q]["hit"] for q in qids])
        if lab == ref:
            extra = "— | —"
        else:
            diff = rr[lab] - rr[ref]
            lo, hi = bootstrap_ci(diff)
            p = wilcoxon(rr[lab], rr[ref]).pvalue if np.any(diff != 0) else 1.0
            extra = f"{diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.1e}"
        L.append(f"| {lab} | {fmt(rr[lab].mean())} | {fmt(rec)} | {fmt(hit)} | {extra} |")
    L.append("")

    # 2. pairwise vs reference
    for lab, s in zip(labels[1:], scores[1:]):
        a, b = rr[ref], rr[lab]
        h_a = np.array([scores[0][q]["hit"] for q in qids]); h_b = np.array([s[q]["hit"] for q in qids])
        L.append(f"## {ref} vs {lab}\n")
        L.append(f"| | {lab} finds it | {lab} misses |")
        L.append("|---|---|---|")
        L.append(f"| **{ref} finds it** | {int(((h_a == 1) & (h_b == 1)).sum())} | {int(((h_a == 1) & (h_b == 0)).sum())} |")
        L.append(f"| **{ref} misses** | {int(((h_a == 0) & (h_b == 1)).sum())} | {int(((h_a == 0) & (h_b == 0)).sum())} |")
        L.append("")
        L.append(f"Per-query reciprocal rank: **{ref} better on {int((a > b).sum())}**, "
                 f"**{lab} better on {int((b > a).sum())}**, tied on {int((a == b).sum())} "
                 f"(of which {int(((a == 0) & (b == 0)).sum())} both 0).  ")
        L.append(f"Oracle MRR@{k} (best of the two per query): **{fmt(np.maximum(a, b).mean())}** "
                 f"vs {fmt(a.mean())} / {fmt(b.mean())} — upper bound for a hybrid of the two.\n")

    # 3. breakdowns
    def breakdown(title, key, bins, label_fmt, note):
        L.append(f"## MRR@{k} by {title}\n")
        L.append(note + "\n")
        L.append("| " + title + " | n | " + " | ".join(labels) + " | best |")
        L.append("|---|---|" + "---|" * len(labels) + "---|")
        for lo, hi in bins:
            sel = [i for i, q in enumerate(qids) if lo <= key[q] < hi] if isinstance(lo, float) else \
                  [i for i, q in enumerate(qids) if lo <= key[q] <= hi]
            if not sel:
                continue
            vals = [rr[lab][sel].mean() for lab in labels]
            best = labels[int(np.argmax(vals))]
            L.append(f"| {label_fmt(lo, hi)} | {len(sel)} | " + " | ".join(fmt(v) for v in vals) + f" | {best} |")
        L.append("")

    breakdown("query–passage term overlap", overlap, OVERLAP_BINS,
              lambda lo, hi: f"{int(lo * 100)}–{min(int(hi * 100), 100)}%",
              "Overlap = share of the query's content words (stop-words removed) that appear in its best-matching "
              "relevant passage. Low overlap = the answer uses different words than the question.")
    breakdown("query length", qlen, LENGTH_BINS,
              lambda lo, hi: f"{lo}–{hi}" if hi < 1000 else f"≥{lo}",
              "Number of distinct content words in the query.")

    # 4. examples
    for lab, s in zip(labels[1:], scores[1:]):
        a, b = rr[ref], rr[lab]
        for winner, loser, sign in ((ref, lab, 1), (lab, ref, -1)):
            d = sign * (a - b)
            order = [i for i in np.argsort(-d, kind="stable") if d[i] > 0][: args.examples]
            if not order:
                continue
            L.append(f"## Examples: {winner} wins over {loser}\n")
            for i in order:
                q = qids[i]
                sw = scores[labels.index(winner)][q]; sl = scores[labels.index(loser)][q]
                gold = sw["gold"]
                L.append(f"**{q}** — “{snippet(qtext[q], 200)}”  ")
                L.append(f"term overlap {overlap[q]:.0%} · first relevant rank: {winner} {sw['first_rank']}, "
                         f"{loser} {sl['first_rank'] or f'>{k}'}  ")
                L.append(f"- relevant passage: {snippet(passages[gold[0]])}")
                if sl["top1"] and sl["top1"] not in gold:
                    L.append(f"- {loser} top-1 instead: {snippet(passages[sl['top1']])}")
                L.append("")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    md_path = out / f"{dataset}_analysis.md"
    md_path.write_text("\n".join(L), encoding="utf-8")

    csv_path = out / f"{dataset}_per_query.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "query", "n_content_terms", "term_overlap"]
                   + [f"{lab}_{m}" for lab in labels for m in ("rr", "recall", "first_rank")])
        for q in qids:
            row = [q, qtext[q], qlen[q], round(overlap[q], 4)]
            for s in scores:
                row += [round(s[q]["rr"], 4), round(s[q]["recall"], 4), s[q]["first_rank"] or ""]
            w.writerow(row)

    print(f"Wrote {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
