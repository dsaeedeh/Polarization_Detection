"""Step 3: fine-tune every encoder on Persian.

For each fold: train on train.csv, early-stop on val.csv, test on test.csv.
Usage: python step3_finetune.py [--task binary] [--model labse] [--seed 1]
Predictions are saved under results/preds/seed<N>/finetuned/.
"""
import os
from common import *

args = cli(MODELS)
for task in args.task:
    for name in args.model:
        for k in FOLDS:
            path = pred_path("finetuned", task, name, k, args.seed)
            if os.path.exists(path):                 # already done (lets you resume)
                continue
            print(f"== fine-tune | {task} | {name} | fold {k} | seed {args.seed}")
            train_df, val_df, test_df = (read(task, k, s) for s in ["train", "val", "test"])
            tok, trainer = train(name, task, train_df, val_df, seed=args.seed)
            save_preds(path, test_df, predict(trainer, tok, test_df, task), task)
            free(trainer)
