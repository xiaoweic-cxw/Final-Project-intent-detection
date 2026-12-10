# Is a Bigger Model Worth It? Banking Intent Detection on BANKING77

DATASCI 507 final project (Fall 2026), Xiaowei Chen.

This project compares four approaches to classifying short online-banking
messages into 77 intents (BANKING77) and asks whether the extra cost of a
larger model buys enough accuracy:

| Model | Test accuracy | Inference (s / 1,000 msgs) | Hardware |
|---|---|---|---|
| TF-IDF + logistic regression | 0.891 | 0.007 | Laptop CPU (M1) |
| LSTM trained from scratch (PyTorch) | 0.804 | 0.089 | Laptop CPU (M1) |
| Fine-tuned DistilBERT | **0.929** | 1.36 | Colab T4 GPU |
| Qwen2.5-3B, zero-shot / few-shot (770-msg subset) | 0.530 / 0.643 | 170 / 1,067 | Colab T4 GPU |

The report also covers learning curves (10 / 30 / up to 100 examples per
intent), paired McNemar tests, an error analysis of what DistilBERT fixes,
robustness tests (shuffled words, typos), and a dollar-based break-even
analysis.

---

## Repository layout

```
data/        train / val / test splits, intent names, learning-curve subsets
results/     saved per-message predictions and every table used in the report
figures/     figures used in the report
*.ipynb      one notebook per step (see "How to reproduce")
```

| Notebook | Where it runs | What it does |
|---|---|---|
| `prepare_data.ipynb` | local CPU | Downloads BANKING77, makes the 90/10 stratified train/val split (seed 42), trains TF-IDF + LR, saves test predictions |
| `eda_tfidf_baseline.ipynb` | local CPU | Dataset statistics and Fig. 1; TF-IDF error analysis on the validation set |
| `lstm.ipynb` | local CPU | Tokenizer, vocabulary and LSTM in PyTorch; saves test predictions |
| `distilbert_final.ipynb` | Colab T4 | Fine-tunes DistilBERT (learning rate chosen on validation); saves test predictions |
| `llm_zero_shot.ipynb` | Colab T4 | Qwen2.5-3B zero-shot on a stratified 770-message test subset |
| `llm_few_shot.ipynb` | Colab T4 | Same model and subset, one example per intent in the prompt |
| `learning_curve.ipynb` | local CPU | Draws the k = 10/30/100 subsets; TF-IDF and LSTM learning curves; Fig. 4 |
| `learning_curve_distilbert.ipynb` | Colab T4 | DistilBERT learning curve on the same subsets |
| `robustness_tests.ipynb` | Colab T4 | Word-shuffle and typo tests (3 seeds) for TF-IDF, unigram TF-IDF and DistilBERT |
| `analysis.ipynb` | local CPU | All statistics in the report: bootstrap CIs, McNemar tests, accuracy–cost frontier (Fig. 2), break-even (Fig. 3), error analysis, Tables I and III |

Other files: `distilbert_colab.ipynb` is an early trial run kept for
history (the reported DistilBERT results come from `distilbert_final.ipynb`);
`tfidf_toy_example.ipynb` is a three-sentence demo of what `TfidfVectorizer`
learns and is not part of the pipeline.

---

## Setup

Local notebooks were run with Python 3.11 (conda). Install:

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn torch datasets
```

The Colab notebooks additionally use `transformers` and `accelerate`, which
are preinstalled on Colab. Select a **T4 GPU** runtime.

The dataset is downloaded automatically from the Hugging Face Hub
(`PolyAI/banking77`) by `prepare_data.ipynb`; no manual download is needed.

---

## How to reproduce

Run the notebooks in this order. Local notebooks read from and write to
`data/`, `results/` and `figures/` directly. Colab notebooks read files
from the Colab working directory: upload the listed inputs first, and move
the downloaded outputs into `results/` (or `data/`) afterwards.

| Step | Notebook | Inputs | Outputs |
|---|---|---|---|
| 1 | `prepare_data.ipynb` | — (downloads BANKING77) | `data/train.csv`, `val.csv`, `test.csv`, `intent_names.csv`; `results/tfidf_test_preds.csv` |
| 2 | `eda_tfidf_baseline.ipynb` | `data/*.csv` | `b77_fig1_eda.png`; `results/tfidf_validation_errors.csv` |
| 3 | `lstm.ipynb` | `data/*.csv` | `results/lstm_test_preds.csv` |
| 4 | `distilbert_final.ipynb` (Colab) | `train.csv`, `val.csv`, `test.csv` | `distilbert_test_preds.csv` → `results/` |
| 5 | `llm_zero_shot.ipynb` (Colab) | `test.csv`, `intent_names.csv` | `llm_test_preds.csv` → `results/` |
| 6 | `llm_few_shot.ipynb` (Colab) | `train.csv`, `test.csv`, `intent_names.csv`, `llm_test_preds.csv` | `llm_fewshot_test_preds.csv` → `results/` |
| 7 | `learning_curve.ipynb`, **first cell only** | `data/train.csv` | `data/learning_curve_idx.csv` |
| 8 | `learning_curve_distilbert.ipynb` (Colab) | `train.csv`, `val.csv`, `test.csv`, `learning_curve_idx.csv` | `learning_curve_distilbert.csv` → `results/` |
| 9 | `learning_curve.ipynb`, remaining cells | step 7 and 8 outputs, `results/llm_test_preds.csv` | `results/learning_curve_tfidf.csv`, `learning_curve_lstm.csv`; `figures/learning_curve.png` |
| 10 | `robustness_tests.ipynb` (Colab) | `train.csv`, `val.csv`, `test.csv`, `distilbert_test_preds.csv` | `robustness_results.csv`, `robustness_summary.csv`, `robustness_test_sets.csv` → `results/` |
| 11 | `analysis.ipynb` | everything in `results/` | `results/summary_table.csv`, `accuracy_by_cluster.csv`, `top_confused_pairs.csv`, `tfidf_errors_explained.csv`; `figures/accuracy_cost.png`, `break_even.png` |

**Only step 11 is needed to reproduce the report's tables and statistics.**
All saved predictions are in `results/`, so `analysis.ipynb` runs in a few
minutes on a laptop without retraining any model:

```bash
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

---

## Notes on reproducibility

- **Splits and seeds.** The validation split uses seed 42; learning-curve
  subsets use seeds 0–2. The test set (3,080 messages, 40 per intent) is the
  official BANKING77 test set and was used once per model; all tuning used
  the validation set.
- **LLM subset.** Both LLM settings use the same 770 test messages (10 per
  intent); they are compared with other models only on that subset.
- **DistilBERT.** Results come from single training runs; the learning curve
  at k = 100 has one seed. GPU training is not bit-for-bit reproducible.
  The robustness tests use a retrained DistilBERT (0.923 on the clean test
  set, 95.2% identical predictions to the original run).
- **Timing and prices.** Training and inference times in `analysis.ipynb`
  (cost table and break-even cell) are typed in from the notebook outputs;
  AWS on-demand prices (g4dn.xlarge $0.526/h, m5.large $0.096/h, US East,
  Nov 28, 2026) are typed in from the AWS pricing page. Times vary between
  runs.
- **Hand labels.** `results/error_sample_labels.csv` holds 40 errors that
  were labeled by hand; `analysis.ipynb` does not overwrite it.

---

## Report

The IEEE-format report is submitted separately as a PDF. Every number in it
is printed in a notebook output or saved in `results/`.
