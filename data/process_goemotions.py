import pandas as pd
import json
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path(".")          # folder containing your 3 CSV files
OUTPUT_DIR = Path(".")          # change if you want a different destination
# ─────────────────────────────────────────────────────────────────────────────

# 1. Emotion label columns (27 emotions + neutral = 28 total)
EMOTION_COLS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]
NUM_LABELS = len(EMOTION_COLS)
print(f"Emotion labels ({NUM_LABELS}): {EMOTION_COLS}\n")

# Metadata columns to keep alongside text and labels
META_COLS = ["id", "author", "subreddit", "link_id", "parent_id",
             "created_utc", "rater_id", "example_very_unclear"]


# 2. Load and combine the three CSV files
dfs = []
for i in range(1, 4):
    path = DATA_DIR / f"goemotions_{i}.csv"
    df = pd.read_csv(path)
    print(f"  goemotions_{i}.csv : {len(df):,} rows")
    dfs.append(df)

df_all = pd.concat(dfs, ignore_index=True)
print(f"\nTotal rows (combined): {len(df_all):,}")
print(f"Columns: {list(df_all.columns)}\n")


# 3. Add convenience columns
#    - multi_hot  : list of 0/1 values for each emotion (in EMOTION_COLS order)
#    - labels     : list of active emotion names
df_all["multi_hot"] = df_all[EMOTION_COLS].values.tolist()
df_all["labels"]    = df_all[EMOTION_COLS].apply(
    lambda row: [emo for emo, val in zip(EMOTION_COLS, row) if val == 1],
    axis=1
)


# 4. Save — choose ONE (or both) of the formats below

# ── Option A: JSON ────────────────────────────────────────────────────────────
output_json = OUTPUT_DIR / "goemotions_ready.json"
records = df_all[["text"] + META_COLS + ["labels", "multi_hot"]].to_dict(orient="records")
with open(output_json, "w") as f:
    json.dump({"emotions": EMOTION_COLS, "data": records}, f,
              ensure_ascii=False, indent=2)
print(f"Saved JSON   → {output_json}  ({output_json.stat().st_size / 1e6:.1f} MB)")


# ── Option B: Parquet ─────────────────────────────────────────────────────────
try:
    import pyarrow  # noqa: F401
    out = OUTPUT_DIR / "goemotions_all.parquet"
    df_all.to_parquet(out, index=False)
    print(f"Saved Parquet → {out}  ({out.stat().st_size / 1e6:.1f} MB)")
except ImportError:
    print("pyarrow not installed — skipping Parquet (run: pip install pyarrow)")


# 5. Quick sanity check
sample = df_all.iloc[0]
print("\n── Sample record ──────────────────────────────────────────────")
print(f"  text      : {str(sample['text'])[:80]}")
print(f"  labels    : {sample['labels']}")
print(f"  multi_hot : {sample['multi_hot']}")
print(f"  (sum = {sum(sample['multi_hot'])}, matches {len(sample['labels'])} active emotion(s))")

# 6. Basic stats
print("\n── Dataset stats ──────────────────────────────────────────────")
print(f"  Total examples   : {len(df_all):,}")
print(f"  Unclear examples : {df_all['example_very_unclear'].sum():,}")
label_counts = df_all[EMOTION_COLS].sum().sort_values(ascending=False)
print(f"\n  Top 5 emotions:\n{label_counts.head()}")
print(f"\n  Bottom 5 emotions:\n{label_counts.tail()}")