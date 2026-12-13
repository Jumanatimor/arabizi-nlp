# Preprocessing report

This file records every preprocessing decision, why we made it, and its effect. All parts are final:
Part A (data cleaning) is approved by the team; Part B (source normalization) was decided by baseline ablations on the
fixed dev split; Part C describes the split and the final normalized files and vocabularies; Part D gives the
full-train baseline results that later models must beat.

## Part A: Data cleaning (`src/build_clean.py`)
Input: `data/dataset.csv`, 542,947 rows (articles). Output: `data/processed/clean_lines.csv`, one row per line pair,
with the cleaned text (`Franco`, `Egyptian`) **and** the untouched line (`Franco_raw`, `Egyptian_raw`) so that any
system can also be trained or scored on the raw version. Every dropped row or line is logged with a reason in
`dropped_rows.csv` / `dropped_lines.csv`, and a sample of 3,000 word-pair removals is in `word_fixes_sample.csv`.

| # | Decision | Justification | Effect |
|---|---|---|---|
| A1 | Drop rows whose Franco is >30% Arabic letters | TA note 2; these rows are Arabic typed in the Franco column (the copy task is not transliteration). The Arabic-share histogram is bimodal: 17,781 of the 18,378 rows are >90% Arabic | −18,378 rows (3.4%) |
| A2 | Drop empty rows, exact duplicate pairs, and Franco == Egyptian | integrity | −12, −14, −1 rows |
| A3 | Split cells into **non-empty lines** and pair line *i* with line *i* | rows are articles. Blank lines explain most raw line-count mismatches (69.2% → 88.5% equal) | 5,135,362 candidate line pairs |
| A4 | Rows with unequal line counts (60,739): **similarity alignment** in all splits (consonant-skeleton Dice, 1-1/1-2/2-1/1-3/3-1 links). Keep links with similarity ≥ 0.6 and length ratio 0.5–1.3 | 11.5% of rows. Position pairing would mismatch every line after the first split | 266,236 low-confidence lines dropped |
| A5 | Remove emoji from both sides | TA note 4. 1.1% of rows | 10,536 lines changed, 9 lines left empty and dropped |
| A6 | Arabic words in Franco / English words in the target: **remove the word together with its partner** (exact match, then fuzzy with ≤1 skeleton-letter difference) | TA notes 2 and 3; the test set has none. Removing word pairs keeps the rest of the line (dropping rows would lose 35% of the data) | 498,773 lines fixed (892k exact and 152k fuzzy word pairs removed). 50,453 lines dropped where no partner was found |
| A7 | Target digits 0-9 (and Persian ۰-۹) → Arabic-Indic ٠-٩ | TA note 5: test targets use ٠-٩. 66.6% of rows contain Western digits in the target | 1,032,948 lines changed |
| A8 | Target letters (hamza forms, ة/ه, ى/ي, tashkeel, tatweel) are **not** normalized | CER is computed on the target as given. These variants are systematic in the data | — |

**Result: 524,542 rows and 5,084,900 line pairs** (524,942 of them from alignment). 2,122 rows end up with no line left.
Spot checks of A6: `elfeيروسات,` ↔ `الفيروسات،`, `(ECG)` ↔ `(ECG)`, `2lkseندر` ↔ `وألكسندر` (correct partners).

### Remaining special cases (`results/eda/noise_clusters.csv`, 5% line sample)
| cluster | % lines | % target chars | decision |
|---|---|---|---|
| MSA / vowel-less romanization (`qalt 'edarat alghza2`) | 3.55 | 5.12 | keep (a real input style) |
| letter elongation (`yaaah`, `mmmkn`) | 2.35 | 3.90 | handled by source normalization (ablation) |
| very long line (>1,000 chars) | 0.77 | 4.91 | split at sentence boundaries for training |
| very short line (≤2 words) | 1.26 | 0.09 | keep |
| low skeleton similarity (<0.3), target not a transliteration | 0.41 | 0.11 | candidate train-only filter (to test) |
| length ratio outside 0.5–1.3 | 0.24 | 0.25 | candidate train-only filter (to test) |
| code / formula symbols | 0.20 | 0.17 | keep |
| mostly numbers | 0.18 | 0.02 | keep (digits copied, then converted) |
| laughter | 0.09 | 0.09 | keep |
| URL / e-mail | 0.09 | 0.11 | keep (copied) |

## Part B: Source normalization (`src/normalize.py`, `configs/normalize.json`)

**Protocol.** Each step is switched on or off relative to a reference config. The B1 (word dictionary) and B2 (dictionary + bigram context)
baselines are rebuilt for every run on a **fixed 20% of the train articles** (976,252 line pairs, `int(ID) % 5 == 0`)
and scored on the **full dev set** (97,394 lines, line-level corpus CER against the cleaned, un-normalized target).
Δ = run − reference, so negative means the step helps. Raw numbers are in `results/ablation_normalize.csv` (round 1) and
`results/ablation_normalize_round2.csv` (round 2). The target is never normalized.

### Round 1: reference = hygiene defaults (no attachment)
| step changed | equal-token train lines | B1 CER | Δ B1 | B2 CER | Δ B2 |
|---|---|---|---|---|---|
| reference | 26.9% | 0.15225 | — | 0.16031 | — |
| all steps off (raw text) | 26.9% | 0.15232 | +0.00007 | 0.16038 | +0.00007 |
| NFKC off | 26.9% | 0.15224 | −0.00001 | 0.16029 | −0.00001 |
| zero-width removal off | 26.9% | 0.15225 | 0.00000 | 0.16031 | 0.00000 |
| emoji removal off | 26.9% | 0.15225 | 0.00000 | 0.16031 | 0.00000 |
| apostrophe unification off | 26.9% | 0.15232 | +0.00006 | 0.16037 | +0.00007 |
| Arabic-Indic → Western digits off | 26.9% | 0.15225 | 0.00000 | 0.16031 | 0.00000 |
| lowercase off ¹ | 26.9% | 0.15225 | 0.00000 | 0.16031 | 0.00000 |
| squash repeats off (ref = 2) | 26.9% | 0.15227 | +0.00002 | 0.16033 | +0.00002 |
| squash repeats to 1 | 26.9% | 0.15230 | +0.00005 | 0.16036 | +0.00005 |
| punctuation separated | 4.6% | 0.29335 | **+0.14109** | 0.29548 | **+0.13518** |
| Arabic tokens removed from Franco | 26.9% | 0.15226 | +0.00001 | 0.16032 | +0.00001 |
| whitespace collapse off | 26.9% | 0.15225 | 0.00000 | 0.16031 | 0.00000 |
| **attach article** (`el ta2a` → `elta2a`) | 35.0% | 0.12425 | **−0.02800** | 0.12680 | **−0.03351** |
| **attach clitics** (`w`, `b`, `l`, `f` + word) | 43.6% | 0.13195 | **−0.02030** | 0.14070 | **−0.01961** |
| **attach both** | 65.3% | 0.10195 | **−0.05030** | 0.10085 | **−0.05946** |

¹ The baseline tokenizer lowercases internally, so the ablation cannot show an effect for lowercasing; it is kept for the
character models (see the decision table below).

### Round 2: reference = hygiene defaults + attach article + attach clitics
In this round B1/B2 also use a skeleton-similarity word-pair filter (keep a Franco/Arabic word pair only if the
consonant skeletons have similarity ≥ 0.5) and stricter context entries (bigram seen ≥ 3 times with ≥ 50% share).
These are the `Transliterator` defaults used for the final baselines in Part D. They have not been tuned
separately (`src/tune_baseline.py` exists but has not been run).
| step changed | equal-token train lines | B1 CER | Δ B1 | B2 CER | Δ B2 |
|---|---|---|---|---|---|
| reference R2 | 65.3% | 0.10335 | — | 0.10256 | — |
| all steps off (raw text) | 26.9% | 0.15017 | +0.04682 | 0.15095 | +0.04839 |
| attach article off | 43.6% | 0.13277 | +0.02941 | 0.13515 | +0.03258 |
| attach clitics off | 35.0% | 0.12231 | +0.01896 | 0.12177 | +0.01921 |
| attach both off | 26.9% | 0.15010 | +0.04675 | 0.15088 | +0.04831 |
| apostrophe unification off | 65.3% | 0.10344 | +0.00008 | 0.10265 | +0.00008 |
| squash repeats off (ref = 2) | 65.3% | 0.10337 | +0.00001 | 0.10258 | +0.00001 |
| squash repeats to 1 | 65.3% | 0.10340 | +0.00005 | 0.10261 | +0.00005 |
| Arabic tokens removed from Franco | 65.3% | 0.10336 | +0.00001 | 0.10258 | +0.00001 |

### Decisions (final `configs/normalize.json`)
| step | setting | justification |
|---|---|---|
| NFKC | **on** | neutral (Δ ≤ 0.00001). Maps compatibility and full-width forms to one code point, which protects the char vocab from rare variants |
| zero-width / bidi removal | **on** | neutral. 98 Franco rows contain such invisible characters; they carry no information |
| emoji removal | **on** | TA note 4 (already applied in cleaning; repeated so raw test input is handled identically) |
| apostrophe unification (’ ‘ ` ´ ʼ ′ → ') | **on** | helps in both rounds (+0.00006 to +0.00008 CER when off). `3'`/`7'` are letters |
| Arabic-Indic → Western digits in Franco | **on** | neutral. 0.9% of rows; Franco digits 2/3/5/6/7/8/9 are letters and must have one form |
| lowercase | **on** | 76% of rows contain uppercase, which carries no information in Arabic script; it halves the Latin part of the source vocab |
| squash repeated letters | **off** | neutral (squash to 2: Δ −0.00001; to 1: +0.00005). The EDA shows the target keeps elongations (`yaaah` → `ياااه`, `hhhhh` → `هههههه`), so the neural models should see them. Digits are never touched |
| punctuation spacing | **keep attached** | separating it is very harmful (+0.14 CER). The target writes punctuation attached (`،` `؟`) |
| Arabic tokens inside Franco | **keep** | neutral. After cleaning they are rare, and the test set has none (TA) |
| **attach article** | **on** | −0.029 (R2). The target writes ال attached; the article written apart was the main word-misalignment reason in the EDA |
| **attach clitics** w/we/wa, b/be/bi, l/le/li, f/fa, bel/wel/lel/fel | **on** | −0.019 (R2). و ب ل ف are prefixes in Arabic. Together with the article, equal-token train lines rise from 26.9% to 65.3% and CER falls by 0.047 |
| whitespace collapse / strip, drop blank lines | **on** | neutral for line-level scoring. Needed so article input splits into the same lines as the target |

Final config:
```json
{"nfkc": true, "remove_zero_width": true, "remove_emoji": true, "unify_apostrophes": true,
 "eastern_digits": true, "lowercase": true, "squash_repeats": 0, "punct_spacing": "keep",
 "arabic_in_franco": "keep", "attach_article": true, "attach_clitics": true,
 "whitespace": true, "drop_blank_lines": true}
```
The same function and config are applied at inference (`baseline.predict`, and all later models).
Note: the ablation reference configs used `squash_repeats = 2`; the final config sets it to 0 (off). The two settings
differ by about 0.00001 CER (rounds 1 and 2), so the ablation conclusions still hold.

## Part C: Split and final files

### Split (`src/split.py`, seed 42, by article)
All lines of one article land in the same split, so near-duplicate lines of an article cannot leak.

| split | articles | lines | exact Franco lines also in train | of those, lines with 5+ words |
|---|---|---|---|---|
| train | 502,420 | 4,889,577 | — | — |
| dev | 10,000 | 97,394 | 889 (0.91%) | 216 (0.24%) |
| test_internal | 10,000 | 97,929 | 818 (0.84%) | 231 (0.26%) |

Details: `data/splits/split_report.json`.

### Normalized splits and vocabularies (`src/finalize_preprocessing.py --min_freq 3`)
`data/{train,dev,test_internal}_norm.csv` hold `ID, line_no, Franco_norm, Egyptian`, with the source normalized by the
final config and the target untouched (4,889,577 / 97,394 / 97,929 lines). The character vocabularies are built from
**train only**. Characters seen fewer than 3 times map to `<unk>`; the specials are `<pad>=0 <bos>=1 <eos>=2 <unk>=3`.

| | source (`vocab_src.json`) | target (`vocab_tgt.json`) |
|---|---|---|
| distinct characters in train | 2,992 | 3,700 |
| vocabulary size (incl. 4 specials) | 1,326 | 1,759 |
| train character coverage | 99.9998% | 99.9997% |
| dev `<unk>` rate | 5.4e-6 (114 chars) | 5.5e-6 (98 chars) |

Details: `data/vocab_report.json`. Running time is about 5 minutes.

## Part D: Baselines on the full training set (`src/baseline.py`)
Trained on all 4,889,577 train lines with the final normalization config, then scored on the full dev set against
the cleaned, un-normalized target. Line CER is the ranking metric; article CER scores whole dev articles
(lines joined with `\n`). Exact match (EM) is in %. OOV is the share of Franco word tokens not in the dictionary.
Seen and unseen CER are word-level, computed on lines where the prediction and reference have equal token counts.

| system | description | line CER | article CER | WER | EM % | CER seen words | CER unseen words |
|---|---|---|---|---|---|---|---|
| B0 | hand-written character rules only | 0.2237 | 0.2144 | 0.691 | 0.40 | — ² | 0.239 |
| B1 | word dictionary → B0 fallback | 0.0942 | 0.0844 | 0.209 | 13.23 | 0.058 | 0.348 |
| B2 | B1 + previous-word context | 0.0929 | 0.0832 | 0.204 | 14.39 | 0.057 | 0.348 |
| **B3** | B2 with a learned character model as fallback | **0.0895** | **0.0797** | **0.200** | **14.84** | 0.057 | **0.294** |

² B0 uses no dictionary, so every Franco word counts as unseen (OOV = 1.0). The log reports a "seen" CER of 0.050
for B0, but that only covers tokens without letters (numbers, punctuation), so it is not comparable with the other rows.

Training statistics: 3,192,468 train lines (65.3%) have equal token counts and give 72.1M word pairs. The
skeleton filter rejects 1.55M pair types (3.0M tokens). The dictionary has 3.82M entries, there are 456k ambiguous
Franco words, and there are 87k context entries. The dev OOV rate is 5.47%.

Observations:
* Training on all of train instead of 20% lowers B2's CER from 0.1026 to 0.0929.
* Context (B2) mostly helps seen words: their CER goes from 0.0584 to 0.0565.
* The remaining error is concentrated in **unseen words** (CER 0.29–0.35, against 0.057 for seen words). B3's whole gain
  over B2 comes from its better fallback for those words. This is where character-level neural models should help most.

B3 is the best baseline and is saved as `models/baseline_best.pkl`. It is used by `baseline.predict()`.
The predictions are in `results/predictions/B{0..3}.csv`, the rows in `results/leaderboard.csv` and the log in
`results/baseline_full.log`. The full run takes about 20 minutes: about 17 minutes of training and 30–50 s to score
each system.


## Part E: Data v2 (13 Dec 2026), aligner fix and training filter
Parts A-D describe data v1. The cleaning rules, split and vocabularies are the same in v2; only the pairing of lines in
articles with unequal line counts changed.

**Bug.** `align_lines` scored a link as `dice * max(di, dj)`, so a 2-1 or 1-2 merge earned double weight and beat correct
1-1 links. Headings were glued to the wrong paragraph. On dev v1, these re-aligned lines were 11% of the lines but 39%
of all `bilstm_v1` errors (CER 20.2%, against 5.1% on lines paired by position).
**Fix.** Score = `(dice - 0.5) * (di + dj) / 2 - 0.05 * (di + dj - 2)`, skip = 0. The constants were chosen on synthetic
data made from dev articles.

| check | v1 | v2 |
|---|---|---|
| correct links, 600 articles with 1-3 Franco lines deleted at random: precision / recall | 52.7% / 36.5% | 96.0% / 91.9% |
| Franco text kept in the 1,156 unequal dev articles | 69.4% | 95.7% |
| `bilstm_v1` CER on 150 of those articles, no retraining | 21.1% | 9.3% |
| line pairs (train / dev / test_internal) | 4,889,577 / 97,394 / 97,929 | 5,299,915 / 105,999 / 106,297 |

857 articles that had no usable line in v1 are skipped by `split.py`, so the committed ID files did not change.
Running the aligner on articles with equal line counts was tested and rejected: only 5 of 8,844 dev articles were shifted.

**Training filter** (`src/filter_train.py`). Some Arabic lines are a rewrite, not a transliteration. Pairs with consonant
skeleton similarity below 0.7 are removed from train only: 4.51% of lines, 5,060,878 left. Whether this improves the
models is **not yet tested** (A/B runs `ab_all` and `ab_filtered`).
On dev v1 lines paired by position, 4.0% were below 0.7 and held 20.5% of the errors of `bilstm_v1`
(CER 5.11% with them, 4.21% without).
