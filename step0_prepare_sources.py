"""Step 0: combine each source language's two files into one table.

data/sources/<lang>_subtask1.csv (id, text, polarization)
+ data/sources/<lang>_subtask2.csv (id, text, 5 category columns)
-> data/sources/<lang>.csv (id, text, polarization, 5 category columns)
"""
import pandas as pd
from config import SOURCES_DIR, CATS

for lang in ["eng", "arb", "tur"]:
    s1 = pd.read_csv(f"{SOURCES_DIR}/{lang}_subtask1.csv")
    s2 = pd.read_csv(f"{SOURCES_DIR}/{lang}_subtask2.csv")
    df = s1.merge(s2[["id"] + CATS], on="id", validate="one_to_one")
    # every polarized post has a category and no non-polarized post has one
    assert ((df[CATS].sum(axis=1) > 0) == (df.polarization == 1)).all(), lang
    df.to_csv(f"{SOURCES_DIR}/{lang}.csv", index=False)
    print(lang, len(df), "posts,", df.polarization.sum(), "polarized")
