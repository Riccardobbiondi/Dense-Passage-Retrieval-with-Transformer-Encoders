"""
Text heatmap of the attention of the DPR encoders: the query (and passage) is written out as text, and the background
behind every word is coloured by how much attention the pooled representation gives it.

    python text_heatmap.py                                    # FiQA example + default models (as plot_attention.py)
    python text_heatmap.py --dataset squad \
        --model "Ours run3=checkpoints2/dpr/squad/run3_bs128_scale1/best.pt" \
        --model "DPR BERT=checkpoints/dpr/squad/bert_cls/best.pt" \
        --hit-run outputs/runs_ckpt2/squad/validation/dpr_run3_bs128_scale1_top10_all.jsonl
    python text_heatmap.py --query "How do I deduct home office expenses?" --layer -1

Word score (per text, per model):
  - CLS pooling (BERT): the [CLS] row, i.e. how much [CLS] (the vector used as embedding) attends to each token
  - mean pooling (our encoder): attention received, i.e. column mean over all tokens
averaged over heads and over the chosen layers (default: all), word pieces summed into whole words, [CLS]/[SEP]
dropped, then scaled so that the strongest word of each text has the darkest colour.

Writes an HTML page and a PNG per text to outputs/figures/text_heatmap[/<dataset>]/.
"""

import argparse
import html
import os
import re
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
import torch

import plot_attention as pa

ROOT_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT_DIR / "outputs" / "figures" / "text_heatmap"

# Sequential single-hue ramp (blue, light -> dark); 0 = no background
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("attn", RAMP)
TEXT_DARK, TEXT_LIGHT, TEXT_2 = "#191919", "#ffffff", "#666666"
SPECIAL = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}


# ----------------------------------------------------------------------------- scores
def token_scores(maps, pooling, layers):
    """maps: list of [heads, T, T] -> tensor [T]"""
    chosen = [maps[l] for l in layers]
    if pooling == "cls":
        rows = [m.mean(0)[0] for m in chosen]           # [CLS] -> tokens
    else:
        rows = [m.mean(0).mean(0) for m in chosen]      # attention received, mean over attending tokens
    return torch.stack(rows).mean(0)


def merge_words(tokens, scores, drop_punct=False):
    """WordPiece tokens -> [(word, score)], '##' pieces summed into the previous word, special tokens dropped."""
    words = []
    for tok, s in zip(tokens, scores.tolist()):
        if tok in SPECIAL:
            continue
        if tok.startswith("##") and words:
            words[-1][0] += tok[2:]
            words[-1][1] += s
        else:
            words.append([tok, s])
    if drop_punct:
        words = [w for w in words if re.search(r"\w", w[0])]
    top = max((s for _, s in words), default=1.0) or 1.0
    return [(w, s / top) for w, s in words]


def text_color(v):
    return TEXT_LIGHT if v > 0.55 else TEXT_DARK


# ----------------------------------------------------------------------------- outputs
def write_html(path, title, subtitle, blocks):
    """blocks: [(model, which, [(word, value)])]"""
    css = """
    body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#fff;color:#191919;margin:24px;max-width:980px}
    h1{font-size:18px;margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:18px}
    .blk{margin:14px 0 18px} .lbl{font-size:12px;color:#666;margin-bottom:6px}
    .txt{line-height:2.1;font-size:16px}
    .w{padding:2px 4px;border-radius:4px;margin-right:2px;white-space:nowrap}
    .legend{display:flex;align-items:center;gap:8px;font-size:12px;color:#666;margin-top:10px}
    .bar{width:220px;height:10px;border-radius:4px;background:linear-gradient(90deg,%s)}
    """ % ",".join(RAMP)
    parts = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style>",
             f"<h1>{html.escape(title)}</h1><div class='sub'>{html.escape(subtitle)}</div>"]
    for model, which, words in blocks:
        spans = "".join(
            f"<span class='w' title='{v:.2f}' style='background:{to_hex(CMAP(v))};color:{text_color(v)}'>"
            f"{html.escape(w)}</span> " for w, v in words)
        parts.append(f"<div class='blk'><div class='lbl'>{html.escape(model)} · {which}</div>"
                     f"<div class='txt'>{spans}</div></div>")
    parts.append("<div class='legend'>low<div class='bar'></div>high (relative to the strongest word of each text)</div>")
    path.write_text("\n".join(parts), encoding="utf-8")
    print("wrote", path)


def write_png(path, title, blocks, width_in=10.0, fontsize=12):
    """Words laid out left to right with wrapping, each on a coloured rounded box."""
    fig = plt.figure(figsize=(width_in, 2))
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    W = width_in * dpi
    margin, gap, line_h = 12, 6, fontsize * 2.4
    items, y = [], 0.0
    y += line_h * 0.9
    items.append(("title", title, margin, y))
    for model, which, words in blocks:
        y += line_h * 0.95
        items.append(("label", f"{model} · {which}", margin, y))
        y += line_h
        x = margin
        for w, v in words:
            t = fig.text(0, 0, w, fontsize=fontsize)
            wpx = t.get_window_extent(renderer).width
            t.remove()
            if x + wpx > W - margin and x > margin:
                x, y = margin, y + line_h
            items.append(("word", (w, v), x, y))
            x += wpx + gap + 8
        y += line_h * 0.4
    legend_y = y + line_h * 0.6
    H = legend_y + line_h * 1.6
    fig.set_size_inches(width_in, H / dpi)
    for kind, val, x, yy in items:
        fx, fy = x / W, 1 - yy / H
        if kind == "title":
            fig.text(fx, fy, val, fontsize=fontsize + 1, color=TEXT_DARK, weight="bold", va="center")
        elif kind == "label":
            fig.text(fx, fy, val, fontsize=fontsize - 2, color=TEXT_2, va="center")
        else:
            w, v = val
            fig.text(fx, fy, w, fontsize=fontsize, color=text_color(v), va="center",
                     bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.3", fc=to_hex(CMAP(v)), ec="none"))
    # legend
    bar_h = 0.22 * line_h
    ax = fig.add_axes([margin / W, 1 - (legend_y + bar_h) / H, 0.25, bar_h / H])
    ax.imshow([list(range(256))], cmap=CMAP, aspect="auto")
    ax.set_xticks([0, 255], ["low", "high"], fontsize=fontsize - 3, color=TEXT_2)
    ax.tick_params(length=0)
    ax.set_yticks([])
    fig.text((margin + 0.25 * W + 10) / W, 1 - (legend_y + bar_h / 2) / H,
             "attention, relative to the strongest word of each text", fontsize=fontsize - 3, color=TEXT_2,
             va="center")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path)


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="fiqa")
    parser.add_argument("--model", action="append", default=[], metavar="LABEL=CHECKPOINT|zero-shot:NAME")
    parser.add_argument("--hit-run", action="append", default=[])
    parser.add_argument("--miss-run", action="append", default=[])
    parser.add_argument("--query")
    parser.add_argument("--passage")
    parser.add_argument("--passage-tokens", type=int, default=80)
    parser.add_argument("--layer", type=int, action="append", default=[],
                        help="layer index (0-based, -1 = last); repeat to average several; default: all layers")
    parser.add_argument("--drop-punct", action="store_true", help="hide punctuation (often an attention sink)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    out = Path(args.out) if args.out else (OUT_DIR if args.dataset == "fiqa" and not args.model
                                           else OUT_DIR / args.dataset)
    out.mkdir(parents=True, exist_ok=True)

    if args.query:
        qid, query, passage = "custom", args.query, args.passage
    else:
        qid, query, passage = pa.pick_example(args.dataset, args.hit_run, args.miss_run)
    specs = dict(m.split("=", 1) for m in args.model) if args.model else pa.default_models(args.dataset)
    models = {label: pa.load_model(spec, args.device) for label, spec in specs.items()}

    texts = {"query": query}
    if passage:
        tok = next(iter(models.values())).tokenizer
        ids = tok(passage, add_special_tokens=False, truncation=True, max_length=args.passage_tokens)["input_ids"]
        texts["passage"] = tok.decode(ids)

    layer_desc = "all layers" if not args.layer else "layer " + ", ".join(str(l) for l in args.layer)
    subtitle = (f"{qid}. Background = attention given to each word by the pooled representation "
                f"([CLS] row for CLS pooling, attention received for mean pooling), mean over heads and {layer_desc}; "
                "word pieces summed, [CLS]/[SEP] removed, scaled to the strongest word of each text.")
    for which, text in texts.items():
        blocks = []
        for label, dpr in models.items():
            maps, tokens = pa.attention(dpr, text, which)
            layers = [l % len(maps) for l in args.layer] if args.layer else list(range(len(maps)))
            scores = token_scores(maps, pa.pooling(dpr), layers)
            blocks.append((label, which, merge_words(tokens, scores, args.drop_punct)))
        title = f"Attention over the {which} ({args.dataset})" + (", punctuation hidden" if args.drop_punct else "")
        suffix = "_nopunct" if args.drop_punct else ""
        write_html(out / f"text_heatmap_{which}{suffix}.html", title, subtitle, blocks)
        write_png(out / f"text_heatmap_{which}{suffix}.png", title, blocks)


if __name__ == "__main__":
    main()
