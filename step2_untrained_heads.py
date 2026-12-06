"""Step 2: encoders with an untrained (random) classification head ("pretrained" in the figures).

No training: each encoder gets a new random classification layer and is applied to
the test set of each fold. Usage: python step2_untrained_heads.py [--task binary] [--model labse] [--seed 1]
Predictions are saved under results/preds/seed<N>/pretrained/.
"""
import os
from transformers import Trainer
from common import *

args = cli(MODELS)
for task in args.task:
    for name in args.model:
        paths = [pred_path("pretrained", task, name, k, args.seed) for k in FOLDS]
        if all(os.path.exists(p) for p in paths):
            continue
        print(f"== untrained head | {task} | {name} | seed {args.seed}")
        tok, model = load_model(name, task, args.seed)   # the seed sets the random head
        trainer = Trainer(model=model, args=make_args(args.seed))
        for k, path in zip(FOLDS, paths):
            test = read(task, k, "test")
            save_preds(path, test, predict(trainer, tok, test, task), task)
        free(trainer, model)
