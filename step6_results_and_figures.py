"""Step 6: scores, result tables and figures from the saved test-set predictions.

Encoders: weighted F1 (and precision/recall) on each fold's test set, averaged over the 5 folds
and then over seeds.
LLMs: predictions of the 5 test folds pooled and scored together.
Works with partial results: it scores whatever predictions exist.
"""
import glob, os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_recall_fscore_support
from config import *

OUT = f"{RESULTS}/figures"
os.makedirs(OUT, exist_ok=True)
TRUE = ["true_" + c for c in CATS]
PRED = ["pred_" + c for c in CATS]


def weighted_f1(df, task):
    if task == "binary":
        return f1_score(df.true, df.pred, average="weighted")
    return f1_score(df[TRUE].values, df[PRED].values, average="weighted", zero_division=0)


CLASSES = {"binary": ["Non-polarized", "Polarized"],
           "categorization": ["Political", "Racial/Ethnic", "Religious", "Gender/Sexual", "Other"]}


def precision_recall(df, task):
    """Precision (P) and recall (R) per class, plus macro and weighted averages, in %."""
    if task == "binary":
        y, p, labels = df.true, df.pred, [0, 1]
    else:
        y, p, labels = df[TRUE].values, df[PRED].values, None
    out = {}
    P, R, _, _ = precision_recall_fscore_support(y, p, labels=labels, average=None, zero_division=0)
    for c, pc, rc in zip(CLASSES[task], P, R):
        out[f"{c} P"], out[f"{c} R"] = 100 * pc, 100 * rc
    for avg in ["macro", "weighted"]:
        pc, rc, _, _ = precision_recall_fscore_support(y, p, labels=labels, average=avg, zero_division=0)
        out[f"{avg} P"], out[f"{avg} R"] = 100 * pc, 100 * rc
    return out


def load(folder):
    return [pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/fold*.csv"))]


# ---- score every model: results/preds/seed<N>/<setting>/<task>/<name>/ or results/preds/llm/<task>/<name>/ ----
rows, pr_rows = [], []
for folder in sorted(glob.glob(f"{RESULTS}/preds/seed*/*/*/*") + glob.glob(f"{RESULTS}/preds/llm/*/*")):
    parts = os.path.relpath(folder, f"{RESULTS}/preds").split(os.sep)
    seed = None if parts[0] == "llm" else int(parts[0].removeprefix("seed"))
    setting, task, name = parts[-3:]
    folds = load(folder)
    units = [pd.concat(folds)] if setting == "llm" else folds    # LLMs: the 5 folds pooled
    scores = [weighted_f1(f, task) for f in units]
    model, _, source = name.partition("__")
    key = {"seed": seed, "setting": setting, "task": task, "model": model, "source": source}
    rows.append({**key, "folds": len(folds), "f1": 100 * np.mean(scores), "std": 100 * np.std(scores)})
    pr_rows.append({**key, **pd.DataFrame([precision_recall(f, task) for f in units]).mean().to_dict()})
if not rows:
    raise SystemExit("No predictions yet: run steps 2-5 first.")
S = pd.DataFrame(rows)                     # one row per seed (f1, std: over the 5 folds)
S.round(1).to_csv(f"{RESULTS}/scores_per_seed.csv", index=False)

# Main tables and figures: mean over seeds of the 5-fold means; std = spread over seeds.
A = (S.groupby(["setting", "task", "model", "source"], as_index=False)
     .agg(f1=("f1", "mean"), std=("f1", lambda x: x.std(ddof=0)), seeds=("f1", "size")))
A.round(1).to_csv(f"{RESULTS}/scores.csv", index=False)
PR = pd.DataFrame(pr_rows)                 # one row per seed: P and R averaged over the 5 folds


def get(setting, task):
    return A[(A.setting == setting) & (A.task == task)]          # unrounded; round only when printing


for task in TASKS:
    print(f"\n======== {task.upper()} (weighted F1 %, mean over seeds; std over seeds) ========")
    for setting in ["pretrained", "finetuned", "llm"]:
        d = get(setting, task).sort_values("f1", ascending=False)
        if len(d):
            print(f"\n{setting}:\n", d[["model", "f1", "std", "seeds"]].round(1).to_string(index=False))
    ft = get("finetuned", task)
    if len(ft):   # family averages of the fine-tuned models
        print("\nFine-tuned family averages: monolingual "
              f"{ft[ft.model.isin(MONO)].f1.mean():.1f}, multilingual {ft[ft.model.isin(MULTI)].f1.mean():.1f}")
    xl = get("crosslingual", task)
    if len(xl):   # model x source table
        print("\nCross-lingual (rows: model, columns: source):\n",
              xl.pivot(index="model", columns="source", values="f1").round(1).to_string())

# ---- Several seeds (steps 2, 3 and 4): each seed separately, then mean and std over seeds ----
for setting, index in [("pretrained", ["model"]), ("finetuned", ["model"]), ("crosslingual", ["model", "source"])]:
    d = S[S.setting == setting].copy()
    d["seed"] = d.seed.astype(int)
    if d.seed.nunique() < 2:
        continue
    for task in TASKS:
        table = d[d.task == task].pivot(index=index, columns="seed", values="f1")
        table.columns = [f"seed {s}" for s in table.columns]
        seeds = list(table.columns)
        table["mean"] = table[seeds].mean(axis=1)
        table["std"] = table[seeds].std(axis=1, ddof=0)    # spread of the seed scores
        table = table.sort_values("mean", ascending=False)
        table.round(1).to_csv(f"{RESULTS}/{setting}_seeds_{task}.csv")
        print(f"\n======== {setting.upper()}, {task.upper()}: weighted F1 % per seed (5-fold mean) ========\n",
              table.round(1).to_string())
        if setting != "crosslingual":
            fam = table[seeds + ["mean"]].groupby(table.index.isin(MONO)).mean()
            print("\nFamily averages:\n", fam.rename(index={True: "monolingual", False: "multilingual"}).round(1).to_string())


# ---- Precision and recall: every model in a CSV, selected models printed ----
KEYS = ["setting", "task", "model", "source"]
for task in TASKS:
    cols = [f"{c} {m}" for c in CLASSES[task] + ["macro", "weighted"] for m in "PR"]
    d = PR[PR.task == task]
    if d.empty:
        continue
    d[["seed"] + KEYS + cols].round(1).to_csv(f"{RESULTS}/precision_recall_per_seed_{task}.csv", index=False)
    mean = d.groupby(KEYS)[cols].mean()                            # mean over seeds
    std = d.groupby(KEYS)[cols].std(ddof=0).add_suffix(" std")     # spread over seeds
    mean.join(std).round(1).reset_index().to_csv(f"{RESULTS}/precision_recall_{task}.csv", index=False)
    # Selected models: best of each approach (by weighted F1), best per cross-lingual source, all LLMs
    picks = []
    for setting in ["pretrained", "finetuned"]:
        g = get(setting, task)
        if len(g):
            picks.append(g.loc[g.f1.idxmax()])
    for src in SOURCES:
        g = get("crosslingual", task)
        g = g[g.source == src]
        if len(g):
            picks.append(g.loc[g.f1.idxmax()])
    picks += [r for _, r in get("llm", task).iterrows()]
    table = {}
    for r in picks:
        m = mean.loc[(r.setting, task, r.model, r.source)]
        label = f"{r.setting}: {DISPLAY[r.model]}" + (f" ({SOURCE_NAMES[r.source]})" if r.source else "")
        table[label] = {c: f"{m[c + ' P']:.1f} / {m[c + ' R']:.1f}" for c in CLASSES[task] + ["macro", "weighted"]}
    print(f"\n======== {task.upper()}: precision / recall % (mean over seeds) ========\n",
          pd.DataFrame(table).T.to_string())


# ---- Figure: untrained-head, fine-tuned and zero-shot models (error bars: std over seeds) ----
def ft_label(m):
    return DISPLAY[m] + ("-ft" if DISPLAY[m].endswith("-fa") else "-fa")


GROUPS = {"gray": "Pretrained (untrained head)", "tab:orange": "Fine-tuned multilingual",
          "tab:red": "Fine-tuned monolingual", "tab:green": "Zero-shot LLM"}
fig, axes = plt.subplots(1, 2, figsize=(16, 9))
for ax, task in zip(axes, TASKS):
    bars = []   # (label, score, std, color)
    bars += [(DISPLAY[r.model], r.f1, r.std, "gray") for r in get("pretrained", task).itertuples()]
    bars += [(ft_label(r.model), r.f1, r.std, "tab:red" if r.model in MONO else "tab:orange")
             for r in get("finetuned", task).itertuples()]
    bars += [(DISPLAY[r.model], r.f1, 0, "tab:green") for r in get("llm", task).itertuples()]
    bars.sort(key=lambda b: b[1], reverse=True)          # best at the top
    if bars:
        names, vals, stds, colors = zip(*bars)
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, xerr=stds, color=colors, edgecolor="black", capsize=3)
        ax.set_yticks(y, names)
        for yi, v, s in zip(y, vals, stds):
            ax.text(v + s + 1, yi, f"{v:.1f}", va="center", fontsize=9)
    ax.set_title("Binary detection" if task == "binary" else "Categorization")
    ax.set_xlabel("Weighted F1 (%)")
    ax.set_xlim(0, 100)
shown = [c for c in GROUPS if c != "tab:green" or len(S[S.setting == "llm"])]   # LLM entry only if LLMs were run
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in shown], labels=[GROUPS[c] for c in shown],
           loc="upper center", ncol=len(shown))
plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig(f"{OUT}/all_models.png", dpi=200)

# ---- Figure: cross-lingual transfer (error bars: std over seeds) ----
colors = {"arb": "tab:blue", "eng": "tab:orange", "tur": "tab:green", "tur+arb": "tab:red"}
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, task in zip(axes, TASKS):
    xl = get("crosslingual", task)
    models = list(MULTI)
    for i, src in enumerate(["arb", "eng", "tur", "tur+arb"]):
        rows = [xl[(xl.model == m) & (xl.source == src)] for m in models]
        vals = [r.f1.iloc[0] if len(r) else np.nan for r in rows]
        stds = [r["std"].iloc[0] if len(r) else 0 for r in rows]
        ax.bar(np.arange(len(models)) + (i - 1.5) * 0.2, vals, 0.2, yerr=stds, capsize=2,
               color=colors[src], label=SOURCE_NAMES[src])
    ax.set_xticks(range(len(models)), [DISPLAY[m] for m in models])
    ax.set_title("Binary detection" if task == "binary" else "Categorization")
    ax.set_ylabel("Weighted F1 (%)")
    ax.set_ylim(0, 100)
axes[1].legend(title="Source language")
plt.tight_layout()
plt.savefig(f"{OUT}/crosslingual.png", dpi=200)

# ---- Figure: category confusion matrices of the best cross-lingual model per source ----
# Cell (i, j) = share of posts with true category i that were assigned category j.
# Rows can sum to more than 1 because a post can get several categories; the diagonal is recall.
fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
im = None
xl = get("crosslingual", "categorization")
best = {src: xl[xl.source == src].sort_values("f1").model.iloc[-1] for src in SOURCES if (xl.source == src).any()}
for ax, (src, model) in zip(axes.flat, best.items()):   # best = highest weighted F1, mean over seeds
    folds = [f for d in sorted(glob.glob(f"{RESULTS}/preds/seed*/crosslingual/categorization/{model}__{src}"))
             for f in load(d)]
    if not folds:
        ax.axis("off")
        continue
    df = pd.concat(folds)                      # pooled over the 5 test folds and all seeds
    T, P = df[TRUE].values, df[PRED].values
    M = (T.T @ P) / T.sum(0)[:, None]
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(5), CLASSES["categorization"], rotation=30)
    ax.set_yticks(range(5), CLASSES["categorization"])
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title(f"{SOURCE_NAMES[src]} → Persian ({DISPLAY[model]})")
if im is not None:
    fig.colorbar(im, ax=axes, shrink=0.6)
plt.savefig(f"{OUT}/confusion_matrices.png", dpi=200)

# ---- Figure: best model of each approach (error bars: std over seeds) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, task in zip(axes, TASKS):
    labels, vals, stds = [], [], []
    for setting, title in [("pretrained", "Pretrained"), ("finetuned", "Fine-tuned"), ("crosslingual", "Cross-lingual")]:
        d = get(setting, task)
        if len(d):
            b = d.loc[d.f1.idxmax()]
            name = DISPLAY[b.model] + (f" ({SOURCE_NAMES[b.source]})" if b.source else "")
            labels.append(f"{title}\n{name}")
            vals.append(b.f1)
            stds.append(b["std"])
    ax.bar(labels, vals, yerr=stds, capsize=4, color=["gray", "tab:orange", "tab:blue"][:len(vals)], edgecolor="black")
    for i, (v, s) in enumerate(zip(vals, stds)):
        ax.text(i, v + s + 1.5, f"{v:.1f}", ha="center")
    ax.set_title("Binary detection" if task == "binary" else "Categorization")
    ax.set_ylabel("Weighted F1 (%)")
    ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig(f"{OUT}/best_per_approach.png", dpi=200)
print(f"\nSaved {RESULTS}/scores.csv and figures in {OUT}/")