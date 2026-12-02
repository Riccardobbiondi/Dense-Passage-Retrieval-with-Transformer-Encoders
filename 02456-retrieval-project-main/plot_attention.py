"""
Attention maps of the DPR encoders on real FiQA text (track goal: "qualitatively visualize and examine attention
maps in the Transformer encoder to investigate how information is exchanged between tokens").

DPR is a bi-encoder: the query and the passage are encoded separately, so every map is *self*-attention inside one
text (query tokens x query tokens, or passage tokens x passage tokens). Query and passage only meet in the final
inner product.

    python plot_attention.py                       # example picked from the BM25-vs-DPR analysis
    python plot_attention.py --query "How do I deduct home office expenses?"

Models compared (same text): fine-tuned DPR BERT, the same BERT without fine-tuning (zero-shot), and the DPR encoder
trained from scratch. Figures are written to outputs/figures/attention/.
"""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT_DIR / "outputs" / "figures" / "attention"


# ----------------------------------------------------------------------------- models
def load_model(spec, device):
    """spec: a checkpoint path, or 'zero-shot:<hf model name>' for a pretrained model without fine-tuning."""
    from omegaconf import OmegaConf
    from src.retrievers.dpr import DPR
    if spec.startswith("zero-shot:"):
        name = spec.split(":", 1)[1]
        cfg = OmegaConf.create({"model": {"name": name, "backbone": "pretrained", "pretrained_name": name,
                                          "pooling_type": "cls"}, "retriever": {}, "device": device})
        return DPR(cfg, device=device)
    return DPR(checkpoint_path=spec, device=device)


def default_models(dataset):
    ckpt = ROOT_DIR / "checkpoints" / "dpr" / dataset
    specs = {}
    if (ckpt / "bert_cls" / "best.pt").exists():
        specs["DPR BERT (fine-tuned)"] = str(ckpt / "bert_cls" / "best.pt")
    specs["BERT zero-shot"] = "zero-shot:bert-base-uncased"
    if (ckpt / "default_mean" / "best.pt").exists():
        specs["DPR default (from scratch)"] = str(ckpt / "default_mean" / "best.pt")
    return specs


def pooling(dpr):
    return dpr.model_config.get("pooling_type", "cls")


@torch.no_grad()
def attention(dpr, text, which):
    """-> (list of n_layers tensors [heads, T, T], tokens)"""
    encoder = dpr.query_encoder if which == "query" else dpr.passage_encoder
    max_len = dpr.max_query_len if which == "query" else dpr.max_passage_len
    batch = dpr.tokenize([text], max_len)
    ids = batch["input_ids"].to(dpr.device)
    mask = batch["attention_mask"].to(dpr.device)
    encoder.eval()  # the default encoder applies dropout to the attention weights it stores
    if dpr.backbone == "pretrained":
        model = encoder.model
        # SDPA/flash attention do not return the weights
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        else:
            model.config._attn_implementation = "eager"
        maps = model(input_ids=ids, attention_mask=mask, output_attentions=True).attentions
        if maps is None or maps[0] is None:
            raise RuntimeError("the model did not return attention weights")
    else:
        encoder(ids, mask)
        maps = encoder.attention_maps()
    tokens = dpr.tokenizer.convert_ids_to_tokens(ids[0].tolist())
    return [m[0].float().cpu() for m in maps], tokens


# ----------------------------------------------------------------------------- plots
def heatmap(ax, att, tokens, title, fontsize=7):
    im = ax.imshow(att, cmap="viridis", vmin=0)
    ax.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=fontsize)
    ax.set_yticks(range(len(tokens)), tokens, fontsize=fontsize)
    ax.set_title(title, fontsize=9)
    return im


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=200)
    plt.close(fig)
    print("wrote", OUT_DIR / name)


def plot_layers(maps, tokens, model, which, slug):
    """First / middle / last layer, mean over heads."""
    layers = sorted({0, len(maps) // 2, len(maps) - 1})
    fig, axes = plt.subplots(1, len(layers), figsize=(5.6 * len(layers), 5.5))
    for ax, l in zip(axes, layers):
        im = heatmap(ax, maps[l].mean(0), tokens, f"layer {l + 1}/{len(maps)} (mean over heads)")
        fig.colorbar(im, ax=ax, shrink=0.7)
    axes[0].set_ylabel("attending token (query of attention)")
    fig.suptitle(f"{model} – {which}", fontsize=11)
    save(fig, f"{slug}_{which}_layers.png")


def plot_heads(maps, tokens, model, which, slug, layer=-1):
    """Every head of one layer."""
    att = maps[layer]
    n = att.shape[0]
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for h, ax in enumerate(axes.flat):
        if h < n:
            heatmap(ax, att[h], tokens, f"head {h + 1}", fontsize=5)
        else:
            ax.axis("off")
    fig.suptitle(f"{model} – {which}, layer {len(maps) if layer == -1 else layer + 1}, all heads", fontsize=11)
    save(fig, f"{slug}_{which}_heads.png")


def plot_received(all_maps, which, tokens_by_model, pooling_by_model):
    """Per layer: for CLS pooling the [CLS] row (what the pooled vector looks at); for mean pooling the attention
    each token receives (column mean over tokens and heads)."""
    n = len(all_maps)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.6 * n), squeeze=False)
    for ax, (model, maps) in zip(axes[:, 0], all_maps.items()):
        tokens = tokens_by_model[model]
        if pooling_by_model[model] != "cls":   # mean pooling: attention received, averaged over all tokens
            rows = torch.stack([m.mean(0).mean(0) for m in maps])
            label = "attention received (mean over tokens and heads)"
        else:                    # CLS pooling: the [CLS] row is what the embedding is built from
            rows = torch.stack([m.mean(0)[0] for m in maps])
            label = "[CLS] → token (mean over heads)"
        im = ax.imshow(rows, cmap="viridis", aspect="auto", vmin=0)
        ax.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=7)
        ax.set_yticks(range(len(maps)), [str(i + 1) for i in range(len(maps))], fontsize=6)
        ax.set_ylabel("layer")
        ax.set_title(f"{model}: {label}", fontsize=9)
        fig.colorbar(im, ax=ax)
    save(fig, f"compare_{which}_received.png")


def plot_compare_last(all_maps, which, tokens_by_model):
    """Last layer, mean over heads, all models side by side."""
    n = len(all_maps)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False)
    for ax, (model, maps) in zip(axes[0], all_maps.items()):
        im = heatmap(ax, maps[-1].mean(0), tokens_by_model[model], f"{model}\nlast layer, mean over heads")
        fig.colorbar(im, ax=ax, shrink=0.7)
    save(fig, f"compare_{which}_last_layer.png")


# ----------------------------------------------------------------------------- example
SPLITS = {"fiqa": "test", "squad": "validation"}


def first_ranks(run_path):
    """{query_id: rank of the first relevant hit, or None}"""
    out = {}
    with open(run_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "query" or not rec["relevant_document_ids"]:
                continue
            gold = set(rec["relevant_document_ids"])
            ranks = [h["rank"] for h in rec["hits"] if h["document_id"] in gold]
            out[rec["query_id"]] = (min(ranks) if ranks else None, rec["relevant_document_ids"][0])
    return out


def pick_example(dataset, hit_runs, miss_runs):
    """Shortest-to-read query (6-14 words) that every run in hit_runs ranks correctly at 1 and every run in
    miss_runs misses in its top-k. Without hit/miss runs on FiQA: the BM25-vs-DPR analysis example (fine-tuned DPR
    at rank 1, BM25 misses, lowest word overlap). Returns (query_id, query, relevant passage text)."""
    from src.data_utils.corpus import Corpus, get_queries
    split = SPLITS.get(dataset, "test")
    corpus = Corpus(dataset_name=dataset, base_dir=ROOT_DIR / "retrieval_data")
    qtext = {q.id: q.text for q in get_queries(corpus, split=split)}
    analysis = ROOT_DIR / "outputs" / "analysis" / f"{dataset}_per_query.csv"

    if not hit_runs and not miss_runs and analysis.exists():
        with open(analysis, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if r.get("dpr:bert_first_rank") == "1" and not r.get("bm25_first_rank")
                    and 4 <= int(r["n_content_terms"]) <= 10]
        qid = min(rows, key=lambda r: float(r["term_overlap"]))["query_id"]
        hit_runs = [str(ROOT_DIR / "outputs" / "runs" / dataset / split / "dpr_bert_top10_all.jsonl")]
    else:
        hits = [first_ranks(p) for p in hit_runs]
        misses = [first_ranks(p) for p in miss_runs]
        cands = [q for q in sorted(hits[0] if hits else misses[0])
                 if all(h.get(q, (None,))[0] == 1 for h in hits)
                 and all(q in m and m[q][0] is None for m in misses)
                 and 6 <= len(qtext.get(q, "").split()) <= 14]
        if not cands:
            raise SystemExit("no query matches the hit/miss conditions")
        qid = cands[0]
    gold = first_ranks((hit_runs or miss_runs)[0])[qid][1]
    return qid, qtext[qid], corpus.passages[gold]


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="fiqa")
    parser.add_argument("--model", action="append", default=[], metavar="LABEL=CHECKPOINT|zero-shot:NAME",
                        help="models to compare, in order (default: fine-tuned BERT, zero-shot BERT, from-scratch)")
    parser.add_argument("--hit-run", action="append", default=[],
                        help="run file(s) that must rank the example's relevant passage first")
    parser.add_argument("--miss-run", action="append", default=[],
                        help="run file(s) that must miss the example's relevant passage")
    parser.add_argument("--query", help="query text (default: picked automatically)")
    parser.add_argument("--passage", help="passage text (default: the relevant passage of the picked query)")
    parser.add_argument("--passage-tokens", type=int, default=40, help="truncate the passage for readable plots")
    parser.add_argument("--out", default=None, help="default: outputs/figures/attention[/<dataset>]")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.out:
        OUT_DIR = Path(args.out)
    elif args.dataset != "fiqa" or args.model:
        OUT_DIR = OUT_DIR / args.dataset

    if args.query:
        qid, query, passage = "custom", args.query, args.passage
    else:
        qid, query, passage = pick_example(args.dataset, args.hit_run, args.miss_run)
    print(f"example {qid}\n  query:   {query}\n  passage: {(passage or '')[:200]} ...")

    specs = dict(m.split("=", 1) for m in args.model) if args.model else default_models(args.dataset)
    models = {label: load_model(spec, args.device) for label, spec in specs.items()}
    texts = {"query": query}
    if passage:
        tok = next(iter(models.values())).tokenizer
        ids = tok(passage, add_special_tokens=False, truncation=True, max_length=args.passage_tokens)["input_ids"]
        texts["passage"] = tok.decode(ids)

    pooling_by_model = {model: pooling(dpr) for model, dpr in models.items()}
    for which, text in texts.items():
        all_maps, tokens_by_model = {}, {}
        for model, dpr in models.items():
            maps, tokens = attention(dpr, text, which)
            all_maps[model], tokens_by_model[model] = maps, tokens
            slug = model.split(" (")[0].lower().replace(" ", "_").replace(":", "")
            plot_layers(maps, tokens, model, which, slug)
            if which == "query":
                plot_heads(maps, tokens, model, which, slug)
        plot_compare_last(all_maps, which, tokens_by_model)
        plot_received(all_maps, which, tokens_by_model, pooling_by_model)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "example.txt").write_text(
        f"{qid}\nquery: {query}\npassage (truncated): {texts.get('passage', '')}\n"
        + "".join(f"model {label}: {spec}\n" for label, spec in specs.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
