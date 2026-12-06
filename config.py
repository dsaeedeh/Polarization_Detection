"""All settings in one place."""

DATA = "data"                     # Persian folds: data/subtask1/..., data/subtask2/...
SOURCES_DIR = "data/sources"      # eng.csv, arb.csv, tur.csv (step 0)
RESULTS = "results"

FOLDS = [1, 2, 3, 4, 5]
TASKS = ["binary", "categorization"]
TASK_DIR = {"binary": "subtask1", "categorization": "subtask2"}
CATS = ["political", "racial/ethnic", "religious", "gender/sexual", "other"]

# Training configuration (same for fine-tuning and cross-lingual training)
MAX_LEN = 128
BATCH = 32
LR = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 50          # maximum; early stopping usually ends training much earlier
PATIENCE = 5         # epochs without improvement in validation loss
SEED = 42
XL_BINARY_WARMUP = 500   # warm-up steps, cross-lingual binary training only

# Encoders: short name -> Hugging Face checkpoint
MONO = {
    "parsbert": "HooshvareLab/bert-fa-base-uncased",
    "albert-fa": "HooshvareLab/albert-fa-zwnj-base-v2",
    "roberta-fa": "HooshvareLab/roberta-fa-zwnj-base",
    "distilbert-fa": "HooshvareLab/distilbert-fa-zwnj-base",
}
MULTI = {
    "mbert": "bert-base-multilingual-cased",
    "xlm-r-base": "xlm-roberta-base",
    "infoxlm-base": "microsoft/infoxlm-base",
    "rembert": "google/rembert",
    "mdeberta": "microsoft/mdeberta-v3-base",
    "labse": "sentence-transformers/LaBSE",
}
MODELS = {**MONO, **MULTI}

# Cross-lingual sources ("tur+arb" = Turkish and Arabic combined)
SOURCES = ["eng", "arb", "tur", "tur+arb"]
SOURCE_NAMES = {"eng": "English", "arb": "Arabic", "tur": "Turkish", "tur+arb": "Turkish+Arabic"}

# Models shown in the cross-lingual confusion matrices
CONFUSION_MODELS = {"eng": "infoxlm-base", "arb": "infoxlm-base",
                    "tur": "labse", "tur+arb": "rembert"}

# Zero-shot LLMs (need GEMINI_API_KEY and OPENAI_API_KEY)
LLMS = ["gemini-2.5-flash-lite", "gpt-5-nano"]

# Names used in the figures
DISPLAY = {"parsbert": "ParsBERT", "albert-fa": "ALBERT-fa", "roberta-fa": "RoBERTa-fa",
           "distilbert-fa": "DistilBERT-fa", "mbert": "mBERT", "xlm-r-base": "XLM-R",
           "infoxlm-base": "InfoXLM", "rembert": "RemBERT", "mdeberta": "mDeBERTa",
           "labse": "LaBSE", "gemini-2.5-flash-lite": "Gemini-2.5-flash-lite",
           "gpt-5-nano": "GPT-5-nano"}
