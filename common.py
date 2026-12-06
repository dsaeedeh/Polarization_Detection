"""Model helpers: loading encoders, training with early stopping, predicting."""
import gc, os, shutil, tempfile
# One GPU, as in the thesis: with several GPUs the Trainer puts 32 posts on each GPU, so the batch is no longer 32.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np, torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer,
                          TrainingArguments, EarlyStoppingCallback, set_seed)
from config import *
from data import *

import transformers
# Transformers 5 restores the best checkpoint of older models (e.g. ParsBERT) without their LayerNorm weights.
assert int(transformers.__version__.split(".")[0]) < 5, "Please install transformers<5:  pip install 'transformers>=4.46,<5'"

CHECKPOINTS = os.path.join(RESULTS, "_tmp_checkpoints")


class TextData(Dataset):
    def __init__(self, texts, y, tok):
        self.enc = tok([str(t) for t in texts], truncation=True,
                       padding="max_length", max_length=MAX_LEN)
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        dtype = torch.long if self.y.ndim == 1 else torch.float
        item["labels"] = torch.tensor(self.y[i], dtype=dtype)
        return item


# ---------- models ----------
def load_model(name, task, seed=SEED):
    """Encoder + new, randomly initialized classification layer."""
    set_seed(seed)
    path = MODELS.get(name, name)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=2 if task == "binary" else 5,
        problem_type="single_label_classification" if task == "binary"
        else "multi_label_classification")
    return tok, model


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (binary task)."""
    def __init__(self, class_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.class_weights is None:    # categorization: default BCE loss
            return super().compute_loss(model, inputs, return_outputs, **kwargs)
        y = inputs.pop("labels")
        out = model(**inputs)
        w = self.class_weights.to(out.logits.device)
        loss = torch.nn.functional.cross_entropy(out.logits.float(), y, weight=w)
        return (loss, out) if return_outputs else loss


def make_args(seed=SEED, output_dir=CHECKPOINTS, **extra):
    return TrainingArguments(output_dir=output_dir, per_device_train_batch_size=BATCH,
                             per_device_eval_batch_size=BATCH, fp16=torch.cuda.is_available(),
                             seed=seed, report_to="none", **extra)


def train(name, task, train_df, val_df, warmup=0, seed=SEED):
    """Train with early stopping on val_df; returns the best model."""
    tok, model = load_model(name, task, seed)
    y = labels(train_df, task)
    weights = None
    if task == "binary":                  # w_c = N / (2 N_c)
        weights = torch.tensor(len(y) / (2 * np.bincount(y, minlength=2)), dtype=torch.float)
    # A new, empty folder for this one training run (model, task, seed, fold), so no run can
    # read another run's checkpoints, even with several jobs running in parallel.
    os.makedirs(CHECKPOINTS, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix=f"{name}_{task}_seed{seed}_", dir=CHECKPOINTS)
    args = make_args(seed, run_dir, num_train_epochs=EPOCHS, learning_rate=LR, weight_decay=WEIGHT_DECAY,
                     warmup_steps=warmup, eval_strategy="epoch", save_strategy="epoch",
                     logging_strategy="epoch", load_best_model_at_end=True,
                     metric_for_best_model="loss", greater_is_better=False,
                     save_total_limit=1, save_only_model=True)
    trainer = WeightedTrainer(class_weights=weights, model=model, args=args,
                              train_dataset=TextData(train_df["text"], y, tok),
                              eval_dataset=TextData(val_df["text"], labels(val_df, task), tok),
                              callbacks=[EarlyStoppingCallback(PATIENCE)])
    trainer.train()
    best = trainer.state.best_model_checkpoint
    assert best and os.path.dirname(best) == run_dir, f"best checkpoint {best} is not from this run"
    shutil.rmtree(run_dir, ignore_errors=True)
    return tok, trainer


def predict(trainer, tok, df, task):
    """Binary: class with the larger score. Categorization: sigmoid > 0.5 (logit > 0)."""
    logits = trainer.predict(TextData(df["text"], labels(df, task), tok)).predictions
    return logits.argmax(1) if task == "binary" else (logits > 0).astype(int)


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
