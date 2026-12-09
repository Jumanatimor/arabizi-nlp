"""First look at the Arabizi dataset without Excel.

Usage (from inside the arabizi-nlp folder):
    python explore_data.py                              # uses data/raw/dataset.csv
    python explore_data.py path/to/dataset.csv

What it does:
  1. Loads the CSV with pandas and prints shape, columns, missing values, duplicates.
  2. Saves small sample CSVs you CAN open in Excel (UTF-8 with BOM so Arabic displays correctly).
  3. Checks how often Franco and Egyptian have the same number of words
     (important for the word-aligned pipeline).
  4. Saves PNG charts to outputs/figures/.
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/dataset.csv")
SAMPLES_DIR = Path("data/samples")
FIG_DIR = Path("outputs/figures")
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 1. Load ----------
try:
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nFirst 10 rows:")
print(df.head(10).to_string())
print("\nMissing values per column:")
print(df.isna().sum())

df = df.dropna(subset=["Franco", "Egyptian"]).copy()
df["Franco"] = df["Franco"].astype(str)
df["Egyptian"] = df["Egyptian"].astype(str)

print("\nDuplicate full rows (Franco + Egyptian):", df.duplicated(["Franco", "Egyptian"]).sum())
print("Duplicate Franco inputs:", df.duplicated("Franco").sum())
conflicts = df.groupby("Franco")["Egyptian"].nunique()
print("Franco inputs with more than one different Arabic output:", (conflicts > 1).sum())

# ---------- 2. Excel-friendly samples ----------
df.head(1000).to_csv(SAMPLES_DIR / "first_1000.csv", index=False, encoding="utf-8-sig")
df.sample(1000, random_state=42).to_csv(SAMPLES_DIR / "random_1000.csv", index=False, encoding="utf-8-sig")
print(f"\nSaved Excel-friendly samples to {SAMPLES_DIR.resolve()}")

# ---------- 3. Lengths and word alignment ----------
df["franco_chars"] = df["Franco"].str.len()
df["egy_chars"] = df["Egyptian"].str.len()
df["franco_words"] = df["Franco"].str.split().str.len()
df["egy_words"] = df["Egyptian"].str.split().str.len()
df["word_diff"] = df["egy_words"] - df["franco_words"]

print("\nLength statistics:")
print(df[["franco_chars", "egy_chars", "franco_words", "egy_words"]].describe().round(1).to_string())
match_rate = (df["word_diff"] == 0).mean() * 100
print(f"\nPairs with the SAME word count: {match_rate:.1f}%")
print("Word-count difference (Arabic - Franco), top values:")
print(df["word_diff"].value_counts().head(8).to_string())

# ---------- 4. Character inventory ----------
franco_chars = Counter("".join(df["Franco"].head(100000)))
egy_chars = Counter("".join(df["Egyptian"].head(100000)))
print("\nDigits in Franco (first 100k rows):",
      {c: n for c, n in sorted(franco_chars.items()) if c.isdigit()})
print("Distinct Franco characters:", len(franco_chars))
print("Distinct Arabic-side characters:", len(egy_chars))

# ---------- 5. Charts ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(df["franco_chars"].clip(upper=300), bins=60, color="#4C72B0")
ax[0].set_title("Franco length (characters)")
ax[1].hist(df["egy_chars"].clip(upper=300), bins=60, color="#55A868")
ax[1].set_title("Egyptian length (characters)")
plt.tight_layout()
plt.savefig(FIG_DIR / "char_length_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4))
df["word_diff"].clip(-5, 5).value_counts().sort_index().plot(kind="bar", color="#C44E52")
plt.title("Arabic word count minus Franco word count")
plt.xlabel("difference (clipped to -5..5)")
plt.ylabel("number of pairs")
plt.tight_layout()
plt.savefig(FIG_DIR / "word_count_difference.png", dpi=150)
plt.close()

top_franco = Counter(w for s in df["Franco"].head(200000) for w in s.lower().split()).most_common(30)
plt.figure(figsize=(9, 5))
plt.bar([w for w, _ in top_franco], [n for _, n in top_franco], color="#8172B2")
plt.xticks(rotation=70)
plt.title("30 most frequent Franco words (first 200k rows)")
plt.tight_layout()
plt.savefig(FIG_DIR / "top_franco_words.png", dpi=150)
plt.close()

print(f"\nSaved charts to {FIG_DIR.resolve()}")