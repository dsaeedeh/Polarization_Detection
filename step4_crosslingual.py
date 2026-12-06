"""Step 4: cross-lingual transfer (no Persian training data).

Each multilingual encoder is trained once per source (English, Arabic, Turkish,
Turkish+Arabic): 90% of the source posts for training, 10% for early stopping.
The model is then tested on the Persian test.csv of every fold.
Usage: python step4_crosslingual.py [--task binary] [--model labse] [--seed 1]
Predictions are saved under results/preds/seed<N>/crosslingual/. The 90/10 source split always uses seed 42.
"""
import os
from common import *

args = cli(MULTI)
for task in args.task:
    for src in SOURCES:
        source = read_source(src, task)
        for name in args.model:
            paths = [pred_path("crosslingual", task, f"{name}__{src}", k, args.seed) for k in FOLDS]
            if all(os.path.exists(p) for p in paths):
                continue
            print(f"== cross-lingual | {task} | {name} | source {src} | {len(source)} posts | seed {args.seed}")
            train_df, val_df = split_90_10(source, task)
            warmup = XL_BINARY_WARMUP if task == "binary" else 0
            tok, trainer = train(name, task, train_df, val_df, warmup=warmup, seed=args.seed)
            for k, path in zip(FOLDS, paths):
                test = read(task, k, "test")
                save_preds(path, test, predict(trainer, tok, test, task), task)
            free(trainer)
