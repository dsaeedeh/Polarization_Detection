"""Step 7: linear SVM on word n-grams (a simple non-neural baseline) and the Persian words
that most strongly indicate polarized and non-polarized posts.

For each fold: train on train.csv, test on test.csv (same folds as the other models).
Output: results/svm/scores.csv and results/svm/cues_binary.csv
Usage: python step7_svm_lexical_cues.py
"""
import os, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from config import *
from data import labels, read

OUT = f"{RESULTS}/svm"
os.makedirs(OUT, exist_ok=True)


def normalize(text):
    """Unify Persian spelling variants so that the same word gets one feature."""
    text = str(text).replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")   # Arabic -> Persian letters
    text = text.replace("‌", "")                     # zero-width non-joiner: می‌شود -> میشود
    text = re.sub("[ً-ْـ]", "", text)      # short-vowel marks and tatweel
    text = re.sub(r"https?://\S+|@\w+", " ", text)        # links and user names
    return text.replace("#", " ").replace("_", " ")       # hashtags become normal words


def model(task):
    svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=10000)
    return svm if task == "binary" else OneVsRestClassifier(svm)


rows, weights = [], []
for task in TASKS:
    for k in FOLDS:
        train, test = read(task, k, "train"), read(task, k, "test")
        vec = TfidfVectorizer(preprocessor=normalize, token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
                              ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = model(task).fit(vec.fit_transform(train["text"]), labels(train, task))
        pred = clf.predict(vec.transform(test["text"]))
        rows.append({"task": task, "fold": k, "f1": 100 * f1_score(labels(test, task), pred,
                                                                    average="weighted", zero_division=0)})
        if task == "binary":   # positive weight = polarized, negative = non-polarized
            weights.append(pd.Series(clf.coef_[0], index=vec.get_feature_names_out(), name=k))

S = pd.DataFrame(rows)
S.round(1).to_csv(f"{OUT}/scores.csv", index=False)
print("Weighted F1 % (mean ± std over the 5 test folds):")
for task, d in S.groupby("task", sort=False):
    print(f"  {task:15s} {d.f1.mean():.1f} ± {d.f1.std(ddof=0):.1f}   folds: {d.f1.round(1).tolist()}")

# Cues: words (and word pairs) in the vocabulary of all 5 folds, ranked by their mean SVM weight.
W = pd.concat(weights, axis=1).dropna()
posts = pd.concat(read("binary", k, "test") for k in FOLDS)       # every post once
text = posts["text"].map(normalize)
cues = pd.DataFrame({"weight": W.mean(axis=1), "weight_std": W.std(axis=1, ddof=0)})
top = pd.concat([cues.nlargest(20, "weight"), cues.nsmallest(20, "weight")])
for name in top.index:   # in how many polarized / non-polarized posts the word occurs
    has = text.str.contains(rf"(?<!\w){re.escape(name)}(?!\w)", regex=True)
    top.loc[name, "polarized_posts"] = int((has & (posts["polarization"] == 1)).sum())
    top.loc[name, "non_polarized_posts"] = int((has & (posts["polarization"] == 0)).sum())
top.round(3).to_csv(f"{OUT}/cues_binary.csv", encoding="utf-8-sig")
print("\nStrongest cues (positive: polarized, negative: non-polarized):\n", top.round(3).to_string())
