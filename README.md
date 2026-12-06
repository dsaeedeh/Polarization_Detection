# Persian Polarization Detection

Code and results for detecting polarized language in Persian (Farsi) social media posts.
It covers two tasks on the Persian part of the
[POLAR dataset](https://github.com/Polar-SemEval/data-public):

- **Binary detection:** is a post polarized or not?
- **Categorization:** which types of polarization does a polarized post contain
  (Political, Racial/Ethnic, Religious, Gender/Sexual, Other)? A post can have several.

It compares four approaches: encoders with an untrained classification head, encoders
fine-tuned on Persian, cross-lingual transfer from English, Arabic and Turkish, and
zero-shot LLMs.

Paper: Saeedeh Davoudi and Nazli Goharian. 2026.
[Online Polarization Detection in Persian (Farsi) Social Media](https://aclanthology.org/2026.silkroadnlp-1.6/).
In *Proceedings of the First Workshop on NLP and LLMs for the Iranian Language Family*.

**Contents:** [Files](#files) · [Setup](#setup) · [Run](#run-step-by-step) ·
[Results](#results-seeds-42-43-and-44) ·
[Training and scoring](#how-models-are-trained-and-scored) · [Citation](#citation)

Every model is tested on the `test.csv` file of each of the 5 folds:
untrained-head encoders, fine-tuned encoders, cross-lingual models and LLMs.

## Files

| File | What it does |
|---|---|
| `config.py` | All settings: paths, models, hyperparameters |
| `data.py` | Reading folds and source data, saving predictions |
| `common.py` | Loading models, training with early stopping, predicting |
| `step0_prepare_sources.py` | Combines the two files of each source language |
| `step1_dataset_stats.py` | Dataset sizes, label shares, post-length figure, trivial baselines |
| `step2_untrained_heads.py` | Encoders with an untrained classification head |
| `step3_finetune.py` | Fine-tuning on Persian |
| `step4_crosslingual.py` | Training on English / Arabic / Turkish / Turkish+Arabic |
| `step5_llm_zero_shot.py` | Zero-shot Gemini-2.5-flash-lite and GPT-5-nano |
| `step6_results_and_figures.py` | Scores, result tables and figures |
| `step7_svm_lexical_cues.py` | Linear SVM over words: a non-neural baseline and the strongest word cues |
| `prompts/` | The two LLM prompts |
| `data/subtask1`, `data/subtask2` | Persian folds (binary / categorization) |
| `results/figures/`, `results/stats/` | Figures and statistics from the three-seed run, shown in this README |
| `data/sources` | English, Arabic, Turkish data (`<lang>_subtask1.csv`, `<lang>_subtask2.csv`) |

Each fold has `train.csv` (training), `val.csv` (early stopping) and `test.csv` (testing).

## Setup

```bash
pip install -r requirements.txt
```

A GPU is needed for steps 2-4 (for example one NVIDIA RTX 3090, 24 GB). 

## Run, step by step

```bash
python step0_prepare_sources.py       # -> data/sources/eng.csv, arb.csv, tur.csv
python step1_dataset_stats.py         # -> results/stats/
python step2_untrained_heads.py       # -> results/preds/seed42/pretrained/
python step3_finetune.py              # -> results/preds/seed42/finetuned/
python step4_crosslingual.py          # -> results/preds/seed42/crosslingual/
export GEMINI_API_KEY=...  OPENAI_API_KEY=...
python step5_llm_zero_shot.py         # -> results/preds/llm/
python step6_results_and_figures.py   # -> results/scores.csv, results/figures/
python step7_svm_lexical_cues.py      # -> results/svm/ (CPU only, a few seconds)
```

Steps 2-5 save the predictions for every test post, so they can be stopped and
restarted: finished models are skipped. To run only part of a step, use filters:

```bash
python step3_finetune.py --task binary --model labse roberta-fa
python step4_crosslingual.py --task categorization --model rembert
```

Step 6 scores whatever predictions exist, so it can be run at any time.

### More seeds (steps 2, 3 and 4)

The seed changes the random start of the classification layer (in step 2 this is
the only random part), the order of the training posts and dropout. The Persian train/val/test files and the 90/10 split of the
source data (always seed 42) stay the same. Seed 42 is the default.
`./run_all.sh` runs steps 2, 3 and 4 with the seeds in `SEEDS` at the top of the script
(default `42 43 44`). Each seed's predictions go to
their own folder, `results/preds/seed<N>/` (for example `results/preds/seed43/finetuned/`). LLM predictions have no seed and go to
`results/preds/llm/`. To run seeds by hand:

```bash
python step2_untrained_heads.py --seed 43
python step2_untrained_heads.py --seed 44
python step3_finetune.py --seed 43
python step3_finetune.py --seed 44
python step4_crosslingual.py --seed 43
python step4_crosslingual.py --seed 44
python step6_results_and_figures.py
```

Step 6 then prints, for each task, a table with the score of every seed (each the
mean over the 5 test folds), their mean and their standard deviation; for untrained heads and fine-tuning
also the monolingual and multilingual family averages. The tables are saved as
`results/<setting>_seeds_<task>.csv` (setting: pretrained, finetuned, crosslingual).
The main tables (`results/scores.csv`) and figures use all seeds: each score is the mean
over seeds of the 5-fold means, and `std` is the spread over seeds. The confusion
matrices pool the predictions of all seeds. `results/scores_per_seed.csv` has every seed.

Step 6 also reports precision (P) and recall (R) for every class (binary: non-polarized
and polarized; categorization: the five categories) and their macro and weighted averages,
averaged in the same way. All models: `results/precision_recall_<task>.csv` (mean and std
over seeds) and `results/precision_recall_per_seed_<task>.csv`. The printed table shows
the best model of each approach, the best model per cross-lingual source and the LLMs.

## Results (seeds 42, 43 and 44)
Results are from runs on two NVIDIA GeForce RTX 3090 GPUs (24 GB each), each run on a single GPU, with
`SEEDS="42 43 44"` in `run_all.sh`. All values are weighted F1 (%). For each seed, the
score is the mean over the 5 test folds. "Mean ± std" is the mean and the standard
deviation over the three seeds. The Persian folds and the 90/10 split of the source data
are the same for every seed (always seed 42).

Small differences are possible on other GPUs or library versions.

**Relation to the paper.** The paper reports one run of each model. This repository
reports the mean over three seeds. Individual scores therefore differ from the paper by a
few points, and the ranking of models with close scores can change.

### Dataset

Share of polarized posts, and share of each category among the polarized posts (%).
Persian is tested with 5-fold cross-validation (about 659 test posts per fold for binary
detection and 488 for categorization). The other languages are used only for training.

| Language | Posts | Polarized | Political | Racial/Ethnic | Religious | Gender/Sexual | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persian | 3,295 | 74.1 | 59.3 | 3.3 | 13.0 | 8.1 | 32.7 |
| English | 2,676 | 37.4 | 99.4 | 26.3 | 10.6 | 6.7 | 12.1 |
| Arabic | 3,380 | 44.7 | 51.6 | 38.6 | 18.7 | 24.4 | 37.4 |
| Turkish | 2,364 | 48.9 | 91.5 | 34.6 | 31.2 | 9.8 | 9.9 |
| Turkish+Arabic | 5,744 | 46.4 | 68.9 | 36.9 | 24.1 | 18.1 | 25.5 |

Post length in words (left) and characters (right), for non-polarized and polarized posts
(triangle: mean; line: median):

![Post length by language and class](results/stats/post_length.png)

### Trivial baselines

| Task | Baseline | Weighted F1 |
|---|---|---:|
| Binary detection | Every post polarized | 63.0 |
| Binary detection | Every post non-polarized | 10.7 |
| Categorization | Every post gets all five categories | 55.6 |
| Categorization | Every post gets Political only | 37.9 |

### Fine-tuned on Persian (step 3)

**Binary detection**

| Model | Family | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---:|---:|---:|---:|
| DistilBERT-fa | mono | 84.0 | 83.9 | 84.3 | 84.1 ± 0.2 |
| InfoXLM | multi | 84.1 | 83.1 | 83.7 | 83.6 ± 0.4 |
| ParsBERT | mono | 83.7 | 82.2 | 83.3 | 83.1 ± 0.6 |
| LaBSE | multi | 84.1 | 83.1 | 81.9 | 83.0 ± 0.9 |
| mDeBERTa | multi | 83.4 | 83.5 | 82.1 | 83.0 ± 0.6 |
| XLM-R | multi | 82.4 | 83.0 | 82.1 | 82.5 ± 0.4 |
| RoBERTa-fa | mono | 82.2 | 81.3 | 83.3 | 82.3 ± 0.8 |
| mBERT | multi | 81.1 | 82.4 | 82.9 | 82.1 ± 0.7 |
| RemBERT | multi | 80.2 | 82.2 | 83.6 | 82.0 ± 1.4 |
| ALBERT-fa | mono | 82.2 | 82.0 | 81.7 | 82.0 ± 0.2 |
| *Monolingual average* | | 83.0 | 82.3 | 83.2 | *82.8* |
| *Multilingual average* | | 82.5 | 82.9 | 82.7 | *82.7* |

**Categorization**

| Model | Family | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---:|---:|---:|---:|
| LaBSE | multi | 78.2 | 79.0 | 78.6 | 78.6 ± 0.3 |
| DistilBERT-fa | mono | 77.5 | 78.0 | 78.4 | 78.0 ± 0.4 |
| InfoXLM | multi | 78.4 | 78.1 | 77.0 | 77.9 ± 0.6 |
| ParsBERT | mono | 77.3 | 78.0 | 77.9 | 77.7 ± 0.3 |
| RoBERTa-fa | mono | 77.0 | 76.4 | 77.6 | 77.0 ± 0.5 |
| XLM-R | multi | 76.4 | 76.2 | 76.9 | 76.5 ± 0.3 |
| ALBERT-fa | mono | 76.4 | 75.3 | 75.6 | 75.8 ± 0.5 |
| mDeBERTa | multi | 75.1 | 73.7 | 76.5 | 75.1 ± 1.1 |
| mBERT | multi | 75.0 | 74.9 | 75.3 | 75.1 ± 0.2 |
| RemBERT | multi | 76.7 | 77.6 | 68.2 | 74.1 ± 4.2 |
| *Monolingual average* | | 77.0 | 76.9 | 77.4 | *77.1* |
| *Multilingual average* | | 76.6 | 76.6 | 75.4 | *76.2* |

Untrained-head and fine-tuned encoders (mean over seeds). Gray: untrained head;
orange: multilingual fine-tuned; red: monolingual fine-tuned:

![Weighted F1 of untrained-head and fine-tuned encoders](results/figures/all_models.png)

### Untrained classification head (step 2)

The classification layer is random, so these scores change strongly with the seed.
They show what the encoders give before any training and do not rank the encoders.

**Binary detection**

| Model | Family | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---:|---:|---:|---:|
| LaBSE | multi | 60.8 | 56.2 | 51.1 | 56.0 ± 3.9 |
| DistilBERT-fa | mono | 66.4 | 62.8 | 13.8 | 47.6 ± 24.0 |
| mBERT | multi | 52.1 | 63.6 | 24.1 | 46.6 ± 16.6 |
| ALBERT-fa | mono | 10.7 | 63.0 | 65.3 | 46.3 ± 25.2 |
| XLM-R | multi | 10.7 | 63.3 | 63.0 | 45.7 ± 24.7 |
| RemBERT | multi | 62.9 | 10.9 | 63.0 | 45.6 ± 24.6 |
| ParsBERT | mono | 63.7 | 12.1 | 31.5 | 35.8 ± 21.3 |
| RoBERTa-fa | mono | 10.7 | 64.1 | 22.7 | 32.5 ± 22.9 |
| InfoXLM | multi | 25.2 | 15.2 | 11.0 | 17.1 ± 6.0 |
| mDeBERTa | multi | 10.7 | 10.7 | 10.7 | 10.7 ± 0.0 |

**Categorization**

| Model | Family | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---:|---:|---:|---:|
| XLM-R | multi | 54.4 | 55.2 | 55.6 | 55.1 ± 0.5 |
| InfoXLM | multi | 51.0 | 52.5 | 47.7 | 50.4 ± 2.0 |
| mDeBERTa | multi | 39.0 | 54.4 | 40.5 | 44.6 ± 6.9 |
| RoBERTa-fa | mono | 52.4 | 40.8 | 40.4 | 44.5 ± 5.6 |
| DistilBERT-fa | mono | 20.7 | 49.4 | 55.0 | 41.7 ± 15.0 |
| LaBSE | multi | 40.2 | 41.5 | 42.8 | 41.5 ± 1.1 |
| ParsBERT | mono | 17.7 | 53.0 | 33.4 | 34.7 ± 14.4 |
| mBERT | multi | 54.7 | 17.6 | 31.0 | 34.4 ± 15.3 |
| RemBERT | multi | 41.0 | 39.7 | 12.4 | 31.0 ± 13.2 |
| ALBERT-fa | mono | 55.4 | 3.9 | 23.7 | 27.7 ± 21.2 |

### Cross-lingual transfer (step 4)

Each model is trained on the source language only and tested on the Persian test folds.
Bold: the best model for each source.

**Binary detection** (mean ± std over seeds)

| Model | English | Arabic | Turkish | Turkish+Arabic |
|---|---:|---:|---:|---:|
| mBERT | 67.4 ± 1.0 | 55.1 ± 7.8 | 35.9 ± 7.2 | 50.5 ± 5.9 |
| XLM-R | 67.1 ± 2.3 | 51.4 ± 6.2 | **53.4 ± 2.3** | 60.1 ± 7.3 |
| InfoXLM | **70.3 ± 0.9** | **64.2 ± 4.4** | 50.7 ± 5.0 | 57.5 ± 1.4 |
| RemBERT | 28.2 ± 24.6 | 29.5 ± 10.5 | 38.4 ± 13.6 | 59.2 ± 5.0 |
| mDeBERTa | 69.0 ± 1.3 | 51.2 ± 2.4 | 50.7 ± 1.9 | **60.5 ± 2.1** |
| LaBSE | 61.7 ± 1.1 | 39.4 ± 8.7 | 44.2 ± 2.5 | 53.1 ± 3.4 |

**Categorization** (mean ± std over seeds)

| Model | English | Arabic | Turkish | Turkish+Arabic |
|---|---:|---:|---:|---:|
| mBERT | 38.6 ± 0.1 | 60.8 ± 1.5 | 53.5 ± 1.1 | 62.2 ± 0.5 |
| XLM-R | 42.0 ± 2.8 | 67.4 ± 1.1 | **62.0 ± 4.1** | 67.1 ± 1.2 |
| InfoXLM | **44.3 ± 1.0** | 67.4 ± 0.2 | 61.9 ± 2.3 | 68.7 ± 0.2 |
| RemBERT | 40.8 ± 3.3 | **68.9 ± 0.0** | 55.7 ± 12.9 | **69.1 ± 1.1** |
| mDeBERTa | 38.4 ± 0.1 | 62.0 ± 1.5 | 54.8 ± 8.1 | 64.8 ± 4.8 |
| LaBSE | 41.0 ± 0.4 | 64.8 ± 1.6 | 59.3 ± 5.7 | 67.3 ± 0.9 |

![Cross-lingual transfer: weighted F1 by encoder and source language](results/figures/crosslingual.png)

Category confusion matrices of the best cross-lingual model for each source language
(highest categorization weighted F1, mean over seeds): InfoXLM (English), RemBERT (Arabic),
XLM-R (Turkish) and RemBERT (Turkish+Arabic). Predictions of the 5 test folds and the 3
seeds are pooled. Cell (i, j) is the share of Persian test posts with true category i that
were given category j. The diagonal is the recall of each category. Rows can sum to more
than 1, because a post can get several categories:

![Category confusion matrices of cross-lingual models](results/figures/confusion_matrices.png)

### Best model per approach

| Approach | Binary detection | Categorization |
|---|---|---|
| Untrained head | LaBSE, 56.0 ± 3.9 | XLM-R, 55.1 ± 0.5 |
| Fine-tuned on Persian | DistilBERT-fa, 84.1 ± 0.2 | LaBSE, 78.6 ± 0.3 |
| Cross-lingual | InfoXLM (English), 70.3 ± 0.9 | RemBERT (Turkish+Arabic), 69.1 ± 1.1 |

![Best model per approach](results/figures/best_per_approach.png)

### Zero-shot LLMs (step 5)
LLM predictions: Gemini-2.5-flash-lite 71.9 (binary) and 62.1 (categorization),
GPT-5-nano 71.0 (binary) and 70.3 (categorization).


### Linear SVM and word cues (step 7)

A linear SVM over TF-IDF word and word-pair features (no tuning, balanced class weights),
trained on `train.csv` and tested on `test.csv` of each fold. Spelling variants are unified
first (Arabic forms of Persian letters, zero-width non-joiner, short-vowel marks).

| Task | Weighted F1 (mean ± std over folds) |
|---|---:|
| Binary detection | 84.2 ± 1.6 |
| Categorization | 74.9 ± 2.0 |

The strongest cues (`results/svm/cues_binary.csv`) are mostly topic words. For polarized
posts: Trump, Esteghlal (football club), hijab, Messi, rent-seeking, Tajrish,
referendum, women's rights. For non-polarized posts: emigration, Persepolis (football club),
censorship, Tasian (TV series), and everyday first-person verbs. Many topics come with an
almost fixed label: for example, all 74 posts that mention Messi are polarized, and 246 of
the 265 posts that mention emigration are non-polarized.

### Other outputs

Step 6 also writes, for every model, precision and recall per class
(`results/precision_recall_<task>.csv`), every seed separately
(`results/scores_per_seed.csv`, `results/<setting>_seeds_<task>.csv`), and the figures in
`results/figures/`. The figures in this README are read from `results/figures/` and
`results/stats/` of the three-seed run.

## How models are trained and scored

- Max length 128, batch size 32, learning rate 2e-5, weight decay 0.01, fp16, seed 42.
- Up to 50 epochs. Early stopping when the validation loss has not improved for
  5 epochs; the best checkpoint is restored.
- Binary detection: cross-entropy with class weights `N / (2 N_c)`.
  Categorization: binary cross-entropy over 5 outputs, a category is assigned when
  its probability is above 0.5.
- Fine-tuning: for each fold, train on `train.csv`, early-stop on `val.csv`,
  test on `test.csv`.
- Cross-lingual: one model per encoder and source. 90% of the source posts for
  training, 10% for early stopping (stratified by label and, for Turkish+Arabic, by
  language). Categorization uses polarized source posts only. Binary training uses
  500 warm-up steps. Each model is then tested on the 5 Persian `test.csv` files.
- Metric: weighted F1 (scikit-learn). Encoders: mean over the 5 test folds.
  LLMs: the predictions for the 5 test folds are pooled and scored together.

## Citation

```bibtex
@inproceedings{davoudi-goharian-2026-online,
    title = "Online Polarization Detection in {P}ersian ({F}arsi) Social Media",
    author = "Davoudi, Saeedeh  and
      Goharian, Nazli",
    editor = "Merchant, Rayyan  and
      Megerdoomian, Karine  and
      Asgari, Ehsaneddin",
    booktitle = "The Proceedings of the First Workshop on {NLP} and {LLM}s for the {I}ranian Language Family",
    month = mar,
    year = "2026",
    address = "Rabat, Morocco",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.silkroadnlp-1.6/",
    doi = "10.18653/v1/2026.silkroadnlp-1.6",
    pages = "50--59",
    ISBN = "979-8-89176-371-5",
    abstract = "Polarization detection in low-resource and mid-resource languages remains a significant challenge for social understanding. This paper presents the first comprehensive benchmark to evaluate transformer-based models for detection of polarized language in Persian (also called Farsi) social media. The aim is to evaluate 1) how and if finetuning the pre-trained models have substantial impact; 2) how Persian specific monolingual models compare to multilingual for this task; 3) how and if transfer learning from models trained on other languages such as culturally-distant English, and culturally-close[er] Turkish, and Arabic can be of interest for this task; and 4) how competitive Large Language Models (LLMs) are in a zero-shot setting. Our evaluation of ten transformer-based models and two LLMs on a publicly available Farsi polarization dataset shows promising findings,highlighting both the strengths and limitations of each approach."
}
```
