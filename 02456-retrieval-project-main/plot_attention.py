"""
Plot attention matrix for query or passage encoder of a DPR model. The attention maps are saved to outputs/attention as pdf files.
To use, run the script with the path to a DPR checkpoint and the dataset name (fiqa or squad). The index argument specifies which query to visualize.
The encoder argument specifies whether to visualize the query or passage encoder, while the index argument specifies which query to visualize.  

Example: python plot_attention.py checkpoints/dpr/<dataset>/<name_run>/best.pt --dataset <dataset> --index idx
"""
import argparse
from src.data_utils.corpus import Corpus
from src.data_utils.corpus import get_queries
from src.retrievers.dpr import DPR
import hydra
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")            # no screen on the cluster: draw to files
import matplotlib.pyplot as plt
import seaborn
from pathlib import Path

SPLITS = {"fiqa": "test", "squad": "validation"}  # evaluation split of each dataset

def draw(data, x, y, ax, title):
    seaborn.heatmap(data, xticklabels=x, yticklabels=y, square=True,
                    vmin=0.0, vmax=1.0, cbar=False, ax=ax)
    ax.set_title(title)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")                                   # path to best.pt
    parser.add_argument("--dataset", choices=["fiqa", "squad"], default="squad")
    parser.add_argument("--index", type=int, default=0)                # which question of the split
    parser.add_argument("--encoder", choices=["query", "passage"], default="query")
    args = parser.parse_args()

    # data
    corpus = Corpus(dataset_name=args.dataset, base_dir="retrieval_data")
    query = get_queries(corpus, split=SPLITS[args.dataset])[args.index]
    passage = corpus.passages[query.relevant_document_ids[0]]

    # model
    dpr = DPR(checkpoint_path=args.checkpoint, device="cpu")
    if args.encoder == "query":
        encoder, text, max_len = dpr.query_encoder, query.text, dpr.max_query_len
    else:
        encoder, text, max_len = dpr.passage_encoder, passage, dpr.max_passage_len

    # forward pass + attention
    encoder.eval()
    batch = dpr.tokenize([text], max_len)
    with torch.no_grad():
        encoder(batch["input_ids"], batch["attention_mask"])
    maps = encoder.attention_maps()
    tokens = dpr.tokenizer.convert_ids_to_tokens(batch["input_ids"][0].tolist())

    print("text:", text)
    print("tokens:", tokens)
    print("layers:", len(maps), "| shape per layer:", tuple(maps[0].shape))
    n = min(len(tokens), 40)         # plot only the first 40 tokens, otherwise the figure is too large
    sent = tokens[:n]
    out = Path(f"outputs/attention/{args.checkpoint}"); out.mkdir(parents=True, exist_ok=True)

    for layer in range(1, 6, 2):    
        fig, axs = plt.subplots(1, 4, figsize=(20, 6))
        for h in range(4):        # DPR uses 4 heads in the query encoder and 8 heads in the passage encoder, but we only plot 4 heads for readability 
            attn = encoder.encoder.layers[layer].multiHead.attn[0, h].cpu().numpy()[:n, :n]
            draw(attn, sent, sent if h == 0 else [], ax=axs[h], title=f"Layer {layer + 1}, head {h + 1}")
        fig.tight_layout()
        path = out / f"{args.dataset}_{args.encoder}_q{args.index}_layer{layer + 1}.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("saved", path)

if __name__ == "__main__":
    main()
