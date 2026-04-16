"""
preprocess_goemotions.py
========================
Step 2 – Explore & preprocess GoEmotions for BERT-based multi-label training.

Covers
------
1. Load the combined CSVs and create train / dev / test splits.
2. Label-distribution analysis + rare-emotion decision.
3. Multi-hot vector construction (27 binary labels).
4. BERT tokenisation (max_length=128, [CLS]/[SEP] added automatically).
5. PyTorch Dataset + DataLoader objects ready for training.
6. Class-imbalance handling via per-label positive weights (BCEWithLogitsLoss).

Requirements
------------
    pip install pandas scikit-learn transformers torch
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizerFast

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = Path(".")          # folder with goemotions_1/2/3.csv
OUTPUT_DIR      = Path(".")
MAX_LENGTH      = 128                # BERT max is 512; 128 covers >99 % of posts
BERT_MODEL      = "bert-base-uncased"
BATCH_SIZE      = 32
RARE_THRESHOLD  = 500                # emotions with fewer examples → flag as rare
SEED            = 42
# ─────────────────────────────────────────────────────────────────────────────

EMOTION_COLS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]
NUM_LABELS = len(EMOTION_COLS)   # 28

# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 – Load & split
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1 – Loading CSVs")
print("=" * 60)

dfs = []
for i in range(1, 4):
    path = DATA_DIR / f"goemotions_{i}.csv"
    df_i = pd.read_csv(path)
    print(f"  goemotions_{i}.csv : {len(df_i):,} rows")
    dfs.append(df_i)

df_all = pd.concat(dfs, ignore_index=True)

# Drop rows where text is null or the example is flagged as very unclear
df_all = df_all.dropna(subset=["text"])
df_all = df_all[df_all["example_very_unclear"] == 0].reset_index(drop=True)
print(f"\nAfter dropping nulls / unclear examples: {len(df_all):,} rows")

# ── Train / Dev / Test split (80 / 10 / 10) ──────────────────────────────────
#    (skip if your CSVs already contain a 'split' column)
df_train, df_temp = train_test_split(df_all, test_size=0.20, random_state=SEED)
df_dev,   df_test = train_test_split(df_temp, test_size=0.50, random_state=SEED)
df_train = df_train.reset_index(drop=True)
df_dev   = df_dev.reset_index(drop=True)
df_test  = df_test.reset_index(drop=True)

print(f"\nSplit sizes → train: {len(df_train):,}  |  dev: {len(df_dev):,}  |  test: {len(df_test):,}")
splits = {"train": df_train, "dev": df_dev, "test": df_test}


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 – Label distribution + rare-emotion analysis
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2 – Label Distribution Analysis")
print("=" * 60)

label_counts = df_train[EMOTION_COLS].sum().sort_values(ascending=False).astype(int)
print("\nEmotion counts in TRAIN split:")
print(label_counts.to_string())

rare_emotions = label_counts[label_counts < RARE_THRESHOLD].index.tolist()
common_emotions = label_counts[label_counts >= RARE_THRESHOLD].index.tolist()

print(f"\n── Rare emotions (< {RARE_THRESHOLD} examples) ──")
for emo in rare_emotions:
    print(f"  {emo:<20} {label_counts[emo]:>5}")

print(f"\n── Decision ──")
print(f"  Keeping ALL {NUM_LABELS} emotions (including rare ones).")
print(f"  Class imbalance is handled via per-label pos_weight in Step 6.")
print(f"  To DROP rare emotions instead, set ACTIVE_COLS below to common_emotions.")

# What to train on (change to common_emotions to drop rare labels)
ACTIVE_COLS  = EMOTION_COLS          # ← swap to `common_emotions` if desired
NUM_ACTIVE   = len(ACTIVE_COLS)
print(f"\nActive label columns ({NUM_ACTIVE}): {ACTIVE_COLS}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 – Multi-hot vectors
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3 – Multi-hot Vectors")
print("=" * 60)

for name, df in splits.items():
    df["multi_hot"] = df[ACTIVE_COLS].values.tolist()

sample = df_train.iloc[0]
print(f"\nSample text  : {str(sample['text'])[:80]}")
print(f"Active labels: {[ACTIVE_COLS[i] for i, v in enumerate(sample['multi_hot']) if v == 1]}")
print(f"Multi-hot    : {sample['multi_hot']}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 – BERT Tokenisation
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 4 – BERT Tokenisation")
print("=" * 60)

tokenizer = BertTokenizerFast.from_pretrained(BERT_MODEL)
print(f"Loaded tokeniser: {BERT_MODEL}")
print(f"Max token length : {MAX_LENGTH}  (includes [CLS] and [SEP])")

def tokenize_df(df: pd.DataFrame) -> dict:
    """Return a dict with input_ids, attention_mask, and float labels tensors."""
    encoding = tokenizer(
        df["text"].tolist(),
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",        # returns PyTorch tensors directly
        return_attention_mask=True,
    )
    labels = torch.tensor(df[ACTIVE_COLS].values, dtype=torch.float32)
    return {
        "input_ids":      encoding["input_ids"],        # (N, MAX_LENGTH)
        "attention_mask": encoding["attention_mask"],    # (N, MAX_LENGTH)
        "labels":         labels,                        # (N, NUM_ACTIVE)
    }

print("\nTokenising splits …")
tokenized = {name: tokenize_df(df) for name, df in splits.items()}

for name, t in tokenized.items():
    print(f"  {name:<6} → input_ids: {tuple(t['input_ids'].shape)}"
          f"  |  labels: {tuple(t['labels'].shape)}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 – PyTorch Dataset & DataLoader
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 5 – PyTorch Dataset & DataLoader")
print("=" * 60)

class GoEmotionsDataset(Dataset):
    """
    Simple map-style Dataset for BERT fine-tuning on GoEmotions.

    Each item is a dict with keys:
        input_ids      : LongTensor  [MAX_LENGTH]
        attention_mask : LongTensor  [MAX_LENGTH]
        labels         : FloatTensor [NUM_ACTIVE]  ← multi-hot
    """
    def __init__(self, tokenized_batch: dict):
        self.input_ids      = tokenized_batch["input_ids"]
        self.attention_mask = tokenized_batch["attention_mask"]
        self.labels         = tokenized_batch["labels"]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids":      self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels":         self.labels[idx],
        }


datasets    = {name: GoEmotionsDataset(t) for name, t in tokenized.items()}
dataloaders = {
    name: DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=(name == "train"),   # shuffle only training data
        num_workers=0,               # set > 0 for faster loading on Linux/Mac
        pin_memory=torch.cuda.is_available(),
    )
    for name, ds in datasets.items()
}

for name, dl in dataloaders.items():
    print(f"  {name:<6} DataLoader  → {len(dl):,} batches of up to {BATCH_SIZE}")

# Quick peek at one batch
batch = next(iter(dataloaders["train"]))
print(f"\nSample batch shapes:")
print(f"  input_ids      : {tuple(batch['input_ids'].shape)}")
print(f"  attention_mask : {tuple(batch['attention_mask'].shape)}")
print(f"  labels         : {tuple(batch['labels'].shape)}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6 – Class-imbalance handling (pos_weight for BCEWithLogitsLoss)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 6 – Class-Imbalance Weights")
print("=" * 60)

train_labels = tokenized["train"]["labels"]          # (N_train, NUM_ACTIVE)
pos_counts   = train_labels.sum(dim=0)               # positives per label
neg_counts   = len(train_labels) - pos_counts        # negatives per label

# pos_weight[i] = neg_count[i] / pos_count[i]
# Higher weight → model penalised more for missing rare positives
pos_weight = neg_counts / pos_counts.clamp(min=1)   # avoid div-by-zero

print("\nPer-label pos_weight (neg/pos ratio):")
for emo, w in sorted(zip(ACTIVE_COLS, pos_weight.tolist()),
                     key=lambda x: -x[1]):
    bar = "█" * min(int(w / 2), 40)
    print(f"  {emo:<22} {w:6.1f}  {bar}")

print("""
─── Usage in training ────────────────────────────────────────
from torch.nn import BCEWithLogitsLoss

criterion = BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

# Inside your training loop:
outputs = model(input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'])
logits = outputs.logits           # shape: (batch, NUM_ACTIVE)
loss   = criterion(logits, batch['labels'].to(device))
loss.backward()
──────────────────────────────────────────────────────────────
""")


# ═════════════════════════════════════════════════════════════════════════════
# SAVE artefacts for next step
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Saving artefacts …")
print("=" * 60)

# Save pos_weight as JSON for reproducibility
pw_path = OUTPUT_DIR / "pos_weight.json"
with open(pw_path, "w") as f:
    json.dump(dict(zip(ACTIVE_COLS, pos_weight.tolist())), f, indent=2)
print(f"  pos_weight.json  → {pw_path}")

# Save tokenised tensors as .pt files (fast reload in training script)
for name, t in tokenized.items():
    out = OUTPUT_DIR / f"tokenized_{name}.pt"
    torch.save(t, out)
    print(f"  tokenized_{name}.pt → {out}  ({out.stat().st_size / 1e6:.1f} MB)")

print("\n✓ Preprocessing complete. Artefacts ready for Step 3 (model training).")
print(f"  Active labels : {NUM_ACTIVE}")
print(f"  MAX_LENGTH    : {MAX_LENGTH}")
print(f"  BERT model    : {BERT_MODEL}")

# ── How to reload in your training script ────────────────────────────────────
print("""
─── Reload in training script ────────────────────────────────
import torch
from torch.utils.data import DataLoader
from preprocess_goemotions import GoEmotionsDataset

train_data = torch.load("tokenized_train.pt")
train_ds   = GoEmotionsDataset(train_data)
train_dl   = DataLoader(train_ds, batch_size=32, shuffle=True)

pos_weight = torch.tensor(list(json.load(open("pos_weight.json")).values()))
──────────────────────────────────────────────────────────────
""")
