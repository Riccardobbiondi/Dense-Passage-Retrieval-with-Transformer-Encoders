# Dense-Passage-Retrieval-with-Transformer-Encoders

Since Vaswani et al. (2017), this project investigates Transformer-based document retrieval using learned vector representations. Students implement classical retrieval methods (TF-IDF, BM25), develop core Transformer encoder components, study contrastive learning for Dense Passage Retrieval, and evaluate and compare methods on benchmark datasets

The code is in the `02456-retrieval-project-main/` folder. Install from the repository root, then run every command from
that folder.

## 1. Installation

Python 3.10 or newer is required (we used 3.13).

```bash
# 1. create an environment (conda or venv)
conda create -n dpr python=3.13
conda activate dpr

# 2. PyTorch: for a CUDA GPU pick the command for your CUDA version on https://pytorch.org, e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu126
#    (CPU only: skip this step, torch is installed in the next one)

# 3. everything else (from the repository root)
pip install -r requirements.txt

# 4. the code lives here: run all the commands below from this folder
cd 02456-retrieval-project-main
```

Versions we tested: torch 2.14, transformers 5.20, datasets 5.1, hydra-core 1.3, numpy 2.5, scipy 1.18,
matplotlib 3.11.

**Windows + Anaconda:** if Python aborts with `OMP: Error #15` (two OpenMP runtimes, from numpy and torch), set
`KMP_DUPLICATE_LIB_OK=TRUE` in the environment (the plotting scripts and the tests already set it).

### Data

Nothing has to be downloaded by hand. The first run fetches FiQA and SQuAD from the Hugging Face Hub into
`retrieval_data/`. Dataset revisions are pinned in `src/data_utils/download_retrieval_datasets.py`, so everyone
gets the same data. Evaluation split: FiQA `test`, SQuAD `validation`.

## 2. Project layout

Inside `02456-retrieval-project-main/`:

```
config/                  Hydra configs: dataset, model (encoder, bert, modernbert), retriever (tf_idf, bm25, dpr)
src/data_utils/          corpus, queries, dataset download
src/retrievers/          TF-IDF, BM25, DPR, ranking and run files
src/retrievers/models/   Transformer encoder from scratch, pretrained encoder wrapper
src/training/            DPR training data, loss, trainer
src/evaluation/          metrics, run_metrics (tables from run files), check_baseline, vector_index

training_pipeline.py     train DPR
run_benchmark.py         run every method on the full corpus, save run files, print the results table
export_baseline.py       TF-IDF and BM25 run files only
main.py                  TF-IDF recall example (Hydra)

reporting/
  make_tables.py               LaTeX tables for the report
  analyze_lexical_vs_dense.py  per-query BM25 vs DPR analysis
  plot_training_runs.py        training curves and sweep results
  plot_attention.py            attention maps
  text_heatmap.py              attention over the words of a query/passage

results/                 results table of the main runs (markdown + CSV)
test/                    unit tests and smoke tests
```

Generated files go to `retrieval_data/`, `checkpoints/` and `outputs/`. These folders are not tracked by git.

## 3. Running the project

### 3.1 Lexical baselines

```bash
python run_benchmark.py fiqa squad --methods tfidf bm25
```

This writes one run file per method to `outputs/runs/<dataset>/<split>/` and prints P@k, R@k and MRR@10.

### 3.2 Training DPR

Training uses Hydra, so any config value can be overridden on the command line (`key=value`).

```bash
# our encoder from scratch (config/dpr_experiment.yaml: 6 layers, 4 heads, d=128, mean pooling)
python training_pipeline.py                       # FiQA
python training_pipeline.py dataset=squad

# pretrained BERT, fine-tuned (config/dpr_pretrained_experiment.yaml)
python training_pipeline.py --config-name dpr_pretrained_experiment
python training_pipeline.py --config-name dpr_pretrained_experiment dataset=squad

# examples of overrides
python training_pipeline.py model.pooling_type=cls retriever.batch_size=128 retriever.epochs=30
python training_pipeline.py --config-name dpr_pretrained_experiment retriever.batch_size=16   # 6 GB GPU
```

Checkpoints go to `checkpoints/dpr/<dataset>/<model>_<pooling>/`:

- `best.pt` is the epoch with the lowest validation loss;
- `last.pt` is the last epoch;
- `history.json` holds the loss and accuracy of every epoch.

Quick check that training works (CPU, a few steps):

```bash
python training_pipeline.py device=cpu retriever.max_train_pairs=200 retriever.max_steps=20
```

### 3.3 Benchmark (all methods, full corpus)

```bash
python run_benchmark.py fiqa --methods tfidf bm25 \
    --dpr default=checkpoints/dpr/fiqa/default_mean/best.pt \
    --dpr bert=checkpoints/dpr/fiqa/bert_cls/best.pt \
    --zero-shot bert=bert-base-uncased:cls
```

- `--dpr LABEL=CHECKPOINT` adds a trained DPR model. Repeat it to add more.
- `--zero-shot LABEL=MODEL[:POOLING]` adds a pretrained model without fine-tuning.
- `--encode-batch-size N` lowers the number of passages encoded per forward pass. Use it on GPU out-of-memory;
  the results do not change.

Encoded passages are cached in `outputs/indexes/`, so a second run with the same checkpoint does not re-encode the
corpus.

### 3.4 Tables

```bash
# markdown + CSV, from the run files already on disk
python -m src.evaluation.run_metrics outputs/runs --md results/results.md --csv results/results.csv

# LaTeX, for the report
python reporting/make_tables.py outputs/runs --out report/sections/results_tables.tex
```

### 3.5 BM25 vs DPR analysis

The first run file is the reference:

```bash
python reporting/analyze_lexical_vs_dense.py outputs/runs/fiqa/test/bm25_top10_all.jsonl \
    outputs/runs/fiqa/test/dpr_default_top10_all.jsonl outputs/runs/fiqa/test/dpr_bert_top10_all.jsonl
```

It writes `outputs/analysis/<dataset>_analysis.md` and `<dataset>_per_query.csv`. The analysis contains:

- the paired difference in MRR, with bootstrap confidence interval and Wilcoxon test;
- the hit contingency table and the oracle MRR;
- MRR by query/passage word overlap and by query length;
- examples.

### 3.6 Figures

```bash
# training curves and results of a set of training runs (e.g. a hyper-parameter sweep)
python reporting/plot_training_runs.py --ckpt-dir checkpoints/dpr --runs-dir outputs/runs --out outputs/figures/training

# attention maps (default: FiQA example, fine-tuned BERT vs zero-shot BERT vs our encoder)
python reporting/plot_attention.py
python reporting/plot_attention.py --query "How do I deduct home office expenses?"
python reporting/plot_attention.py --dataset squad --model "ours=checkpoints/dpr/squad/default_mean/best.pt" \
    --model "bert=checkpoints/dpr/squad/bert_cls/best.pt"

# the same attention shown as coloured words (HTML + PNG)
python reporting/text_heatmap.py --drop-punct
```

Figures go to `outputs/figures/`.

## 4. Tests

```bash
python -m pytest test       # metrics, run files, benchmark harness, vector index, encoder
python test/test_dpr.py     # DPR training/retrieval smoke test on CPU (downloads FiQA the first time)
```
