"""Step 1: dataset statistics, label shares, post-length figure, trivial baselines."""
import os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from config import *
from data import read

OUT = f"{RESULTS}/stats"
os.makedirs(OUT, exist_ok=True)

# Category labels of every polarized Persian post (the 5 categorization test folds cover all of them)
cat_labels = pd.concat(read("categorization", k, "test") for k in FOLDS).set_index("id")[CATS]


def add_categories(df):
    """Attach the five category columns to binary-task rows (0 for non-polarized posts)."""
    return df.join(cat_labels, on="id").fillna(0)


def counts(df):
    return {"Posts": len(df), "Non-pol.": int((df.polarization == 0).sum()),
            "Polarized": int(df.polarization.sum()), **df[CATS].sum().astype(int).to_dict()}


# ---- Dataset size: Persian (average over the 5 folds) and source languages ----
rows = []
for split in ["train", "val", "test"]:
    per_fold = pd.DataFrame([counts(add_categories(read("binary", k, split))) for k in FOLDS])
    rows.append({"Language": "Persian", "Split": split, **per_fold.mean().round(1).to_dict()})
sources = {lang: pd.read_csv(f"{SOURCES_DIR}/{lang}.csv") for lang in ["eng", "tur", "arb"]}
for lang, df in sources.items():
    rows.append({"Language": SOURCE_NAMES[lang], "Split": "train", **counts(df)})
sizes = pd.DataFrame(rows)
sizes.to_csv(f"{OUT}/dataset_sizes.csv", index=False)
print("Dataset sizes (Persian rows are averages over the five folds)\n", sizes.to_string(index=False), "\n")

# ---- Label shares: share of polarized posts, and share of polarized posts in each category ----
persian = add_categories(pd.concat(read("binary", k, "test") for k in FOLDS))   # all Persian posts
langs = {"English": sources["eng"], "Turkish": sources["tur"], "Arabic": sources["arb"],
         "Turkish+Arabic": pd.concat([sources["tur"], sources["arb"]]), "Persian": persian}
rows = []
for name, df in langs.items():
    pol = df[df.polarization == 1]
    rows.append({"Language": name, "Posts": len(df), "Polarized %": 100 * df.polarization.mean(),
                 **{c + " %": 100 * pol[c].mean() for c in CATS}})
shares = pd.DataFrame(rows).round(1)
shares.to_csv(f"{OUT}/label_shares.csv", index=False)
print("Label shares\n", shares.to_string(index=False), "\n")

# ---- Figure: post length in words and characters, non-polarized vs polarized ----
rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, unit in zip(axes, ["words", "characters"]):
    boxes, ticks = [], []
    for name in ["Persian", "English", "Turkish", "Arabic"]:
        df = langs[name]
        text = df.text.astype(str)
        length = text.str.split().str.len() if unit == "words" else text.str.len()
        for cls, cls_name in [(0, "non-pol."), (1, "pol.")]:
            x = length[df.polarization == cls]
            boxes.append(x)
            ticks.append(f"{name}\n{cls_name}")
            rows.append({"Language": name, "Class": cls_name, "Unit": unit,
                         "Mean": round(x.mean(), 1), "Median": x.median()})
    ax.boxplot(boxes, showfliers=False, showmeans=True)
    ax.set_xticks(range(1, len(ticks) + 1), ticks, fontsize=8)
    ax.set_ylabel(f"Length ({unit})")
plt.tight_layout()
plt.savefig(f"{OUT}/post_length.png", dpi=200)
lengths = pd.DataFrame(rows)
lengths.to_csv(f"{OUT}/post_lengths.csv", index=False)
print("Post length\n", lengths.to_string(index=False), "\n")

# ---- Trivial baselines on the test folds (weighted F1, mean over folds) ----
base = {"Binary: all polarized": [], "Binary: all non-polarized": [],
        "Categorization: all five categories": [], "Categorization: Political only": []}
for k in FOLDS:
    y = read("binary", k, "test").polarization.values
    base["Binary: all polarized"].append(f1_score(y, np.ones_like(y), average="weighted"))
    base["Binary: all non-polarized"].append(f1_score(y, np.zeros_like(y), average="weighted"))
    Y = read("categorization", k, "test")[CATS].values
    political = np.zeros_like(Y)
    political[:, 0] = 1
    base["Categorization: all five categories"].append(f1_score(Y, np.ones_like(Y), average="weighted", zero_division=0))
    base["Categorization: Political only"].append(f1_score(Y, political, average="weighted", zero_division=0))
baselines = pd.DataFrame({"Baseline": list(base), "Weighted F1 %": [100 * np.mean(v) for v in base.values()]}).round(1)
baselines.to_csv(f"{OUT}/trivial_baselines.csv", index=False)
print("Trivial baselines\n", baselines.to_string(index=False))
