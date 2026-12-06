"""Data helpers (pandas only): reading folds and sources, splitting, saving predictions, CLI."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from config import *


def read(task, fold, split):
    """Persian data for one fold. split = 'train', 'val' or 'test'."""
    return pd.read_csv(f"{DATA}/{TASK_DIR[task]}/cv_folds/fold_{fold}/{split}.csv")


def labels(df, task):
    """Binary: one 0/1 label per post. Categorization: five 0/1 labels per post."""
    return df["polarization"].values if task == "binary" else df[CATS].values


def read_source(src, task):
    """Source-language training data. 'tur+arb' combines both files."""
    parts = []
    for lang in src.split("+"):
        df = pd.read_csv(f"{SOURCES_DIR}/{lang}.csv")
        df["lang"] = lang
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    if task == "categorization":          # categorization uses polarized posts only
        df = df[df["polarization"] == 1]
    return df


def split_90_10(df, task):
    """Hold out 10% for early stopping, stratified by label (set) and language.
    Always seed 42, so every training seed uses the same split."""
    key = pd.Series([str(r) for r in labels(df, task)], index=df.index)
    if "lang" in df:
        key = key + df["lang"]
    try:
        return train_test_split(df, test_size=0.1, random_state=SEED, stratify=key)
    except ValueError:                    # some label combinations are too rare
        return train_test_split(df, test_size=0.1, random_state=SEED)


# ---------- predictions ----------
def pred_path(setting, task, name, fold, seed=None):
    """results/preds/seed<N>/<setting>/... for encoders, results/preds/llm/... for LLMs (no seed)."""
    seed_dir = f"seed{seed}/" if seed is not None else ""
    return f"{RESULTS}/preds/{seed_dir}{setting}/{task}/{name}/fold{fold}.csv"


def save_preds(path, df, pred, task):
    """One row per test post: id, true label(s), predicted label(s)."""
    out = pd.DataFrame({"id": df["id"].values})
    if task == "binary":
        out["true"], out["pred"] = df["polarization"].values, np.asarray(pred)
    else:
        pred = np.asarray(pred)
        for i, c in enumerate(CATS):
            out["true_" + c], out["pred_" + c] = df[c].values, pred[:, i]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)


def cli(default_models):
    """Optional filters, e.g.  --task binary  --model labse xlm-r-base"""
    p = argparse.ArgumentParser()
    p.add_argument("--task", nargs="*", default=TASKS)
    p.add_argument("--model", nargs="*", default=list(default_models))
    p.add_argument("--seed", type=int, default=SEED, help="steps 2, 3 and 4")
    return p.parse_args()
