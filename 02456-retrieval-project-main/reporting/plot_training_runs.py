"""
Tables and figures for a set of DPR training runs (hyper-parameter sweep): training curves from history.json and
retrieval results from the run files written by run_benchmark.py.

    python reporting/plot_training_runs.py --ckpt-dir checkpoints2/dpr --runs-dir outputs/runs_ckpt2 \
        --reference-runs outputs/runs --out outputs/figures/ckpt2

Writes to --out:
  summary.md / summary.csv     one row per run: what changed vs the baseline config, best epoch, val metrics, retrieval
  retrieval_<dataset>.png      MRR@10 and R@10 per run
  val_curves_<dataset>.png     validation loss and in-batch accuracy per epoch (marker = epoch kept in best.pt)
  train_val_<dataset>.png      train vs validation loss, one panel per run (generalisation gap)
  context_<dataset>.png        best run of the sweep next to the main results (BM25, DPR BERT, ...)
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))  # project root, for `src` and the top-level scripts

from src.evaluation.run_metrics import collect_runs


# series colours
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})

# config keys shown in the summary when they differ from the baseline
KEYS = ["retriever.batch_size", "retriever.lr", "retriever.scale", "retriever.weight_decay", "retriever.epochs",
        "model.dropout", "model.pooling_type"]


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out.update(flat(v, key + ".") if isinstance(v, dict) else {key: v})
    return out


def load_training_runs(ckpt_dir):
    """{dataset: {run_name: {"history": [...], "config": {...}}}}"""
    runs = {}
    for hist in sorted(Path(ckpt_dir).glob("*/*/history.json")):
        run_dir = hist.parent
        cfg_path = run_dir / "config.yaml"
        cfg = flat(yaml.safe_load(cfg_path.read_text(encoding="utf-8"))) if cfg_path.exists() else {}
        runs.setdefault(run_dir.parent.name, {})[run_dir.name] = {
            "history": json.loads(hist.read_text(encoding="utf-8")), "config": cfg}
    return runs


def changes(cfg, base):
    diff = []
    for k in KEYS:
        if k in cfg and cfg.get(k) != base.get(k):
            diff.append(f"{k.split('.')[-1]}={cfg[k]}")
    return ", ".join(diff) or "baseline"


def best_epoch(history):
    return min(history, key=lambda r: r["val_loss"])


def save(fig, out, name):
    fig.savefig(out / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / name)


# ----------------------------------------------------------------------------- figures
def plot_retrieval(dataset, names, scores, out):
    """Two panels (MRR@10, R@10), one horizontal bar per run, value labels."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.5 * len(names) + 1.4), sharey=True)
    y = range(len(names))
    for ax, metric in zip(axes, ["MRR@10", "R@10"]):
        vals = [scores[n][metric] for n in names]
        ax.barh(list(y), vals, height=0.6, color=SERIES[0])
        for i, v in zip(y, vals):
            ax.text(v, i, f" {v:.3f}", va="center", ha="left", fontsize=8, color=TEXT)
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_title(metric, loc="left", fontsize=10, color=TEXT)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(y), names)
    axes[0].invert_yaxis()
    fig.suptitle(f"Retrieval on the full {dataset} corpus (checkpoint best.pt)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, out, f"retrieval_{dataset}.png")


def plot_val_curves(dataset, runs, out):
    """Validation loss and in-batch accuracy vs epoch, one line per run, marker on the epoch kept in best.pt."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "val_loss", "Validation loss"),
                           (axes[1], "val_in_batch_acc", "Validation in-batch accuracy")]:
        for i, (name, run) in enumerate(runs.items()):
            h = run["history"]
            color = SERIES[i % len(SERIES)]
            ep = [r["epoch"] for r in h]
            ax.plot(ep, [r[key] for r in h], color=color, linewidth=2, label=name)
            b = best_epoch(h)
            ax.plot(b["epoch"], b[key], "o", markersize=8, color=color, markeredgecolor="white", markeredgewidth=2)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("epoch")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"{dataset}: validation curves (● = epoch saved as best.pt, lowest val loss). "
                 "Loss and accuracy are not comparable across batch sizes (more in-batch negatives).",
                 x=0.01, ha="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    save(fig, out, f"val_curves_{dataset}.png")


def plot_train_val(dataset, runs, out):
    """Small multiples: train vs validation loss per run (generalisation gap)."""
    n = len(runs)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False, sharey=True)
    for ax, (name, run) in zip(axes.flat, runs.items()):
        h = run["history"]
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r["train_loss"] for r in h], color=SERIES[0], linewidth=2, label="train")
        ax.plot(ep, [r["val_loss"] for r in h], color=SERIES[1], linewidth=2, label="validation")
        b = best_epoch(h)
        ax.axvline(b["epoch"], color=TEXT_2, linewidth=1, linestyle=":")
        ax.text(b["epoch"], max(r["train_loss"] for r in h), f" best.pt (ep {b['epoch']})",
                fontsize=7, color=TEXT_2, va="top")
        ax.set_title(name, loc="left", fontsize=9, color=TEXT)
        ax.set_xlabel("epoch")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{dataset}: train vs validation loss", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, out, f"train_val_{dataset}.png")


def plot_context(dataset, best_name, best_scores, reference, out):
    """Best run of the sweep next to the main results, MRR@10."""
    items = sorted(reference.items(), key=lambda kv: -kv[1]) + [(f"{best_name} (best of sweep)", best_scores)]
    items = sorted(items, key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(items) + 1.2))
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = [SERIES[1] if "best of sweep" in k else SERIES[0] for k in names]
    ax.barh(range(len(items)), vals, height=0.6, color=colors)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(items)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"MRR@10 on {dataset}: sweep (orange) vs main results", loc="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    save(fig, out, f"context_{dataset}.png")


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt-dir", default="checkpoints2/dpr")
    parser.add_argument("--runs-dir", default="outputs/runs_ckpt2")
    parser.add_argument("--reference-runs", default="outputs/runs", help="main results, for the context figure")
    parser.add_argument("--baseline", default="run1_baseline")
    parser.add_argument("--out", default="outputs/figures/ckpt2")
    args = parser.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    training = load_training_runs(args.ckpt_dir)
    retrieval = {}
    for r in collect_runs(args.runs_dir):
        label = r["meta"].get("label", r["meta"]["method"]).removeprefix("dpr:")
        retrieval.setdefault(r["meta"]["dataset"], {})[label] = r["scores"]
    reference = {}
    if args.reference_runs and Path(args.reference_runs).exists():
        for r in collect_runs(args.reference_runs):
            reference.setdefault(r["meta"]["dataset"], {})[r["meta"].get("label", r["meta"]["method"])] = \
                r["scores"]["MRR@10"]

    rows = []
    for dataset, runs in training.items():
        base = runs.get(args.baseline, next(iter(runs.values())))["config"]
        for name, run in runs.items():
            h = run["history"]; b = best_epoch(h); last = h[-1]
            s = retrieval.get(dataset, {}).get(name, {})
            rows.append({
                "dataset": dataset, "run": name, "change vs baseline": changes(run["config"], base),
                "batch": run["config"].get("retriever.batch_size"), "scale": run["config"].get("retriever.scale"),
                "best epoch": b["epoch"], "epochs": last["epoch"],
                "val loss (best)": round(b["val_loss"], 3), "val acc (best)": round(b["val_in_batch_acc"], 3),
                "val acc (last)": round(last["val_in_batch_acc"], 3), "train loss (last)": round(last["train_loss"], 3),
                **{m: round(s[m], 3) for m in ("P@1", "R@5", "R@10", "MRR@10") if m in s},
            })
        if len(runs) > 1:
            plot_val_curves(dataset, runs, out)
        plot_train_val(dataset, runs, out)
        scored = [n for n in runs if n in retrieval.get(dataset, {})]
        if len(scored) > 1:
            plot_retrieval(dataset, scored, retrieval[dataset], out)
        if scored and reference.get(dataset):
            best = max(scored, key=lambda n: retrieval[dataset][n]["MRR@10"])
            plot_context(dataset, best, retrieval[dataset][best]["MRR@10"], reference[dataset], out)

    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for dataset in training:
        ds_rows = [r for r in rows if r["dataset"] == dataset]
        best_mrr = max((r.get("MRR@10", -1) for r in ds_rows), default=-1)
        for r in ds_rows:
            cells = [str(r.get(c, "")) for c in cols]
            if r.get("MRR@10") == best_mrr and len(ds_rows) > 1:
                cells = [f"**{c}**" if c else c for c in cells]
            md.append("| " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out / "summary.md", "and", out / "summary.csv")


if __name__ == "__main__":
    main()
