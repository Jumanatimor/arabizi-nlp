# EDA summary: Egyptian Arabizi → Egyptian Arabic

Source: `data/dataset.csv` (542,947 rows). All numbers come from `src/eda_scan.py` (full pass) and
`notebooks/01_eda.ipynb`. Word-level statistics use a deterministic 10% row sample (2.45M aligned word pairs).
Tables and figures are in this folder.

## 0. Unit of data
Each row is a **whole multi-line article**, not a sentence: median 1,993 Franco characters, 322 words, 8 non-empty
lines (p99: 42 lines). Line *i* of Franco transliterates line *i* of Egyptian. Models must therefore work on
**line pairs** (or shorter segments), and article-level predictions are made by joining line predictions with `\n`.

## 1. Integrity
| check | count |
|---|---|
| rows | 542,947 |
| empty Franco / empty Egyptian | 11 / 1 |
| duplicate IDs | 0 |
| duplicate (Franco, Egyptian) pairs (extra copies) | 14 |
| duplicate Franco strings with *different* targets | 2 |
| Franco identical to Egyptian | 121 (almost all are Arabic-in-Franco rows) |

Exact duplicates are negligible. The ambiguity in this task is at the **word** level, not the row level:
71.2% of aligned word tokens belong to a Franco word with more than one observed Arabic spelling. Always choosing the most
frequent spelling gives at most 87.1% word accuracy (oracle on the sample).

## 2. Lengths
| | p50 | p90 | p95 | p99 | p99.9 | max |
|---|---|---|---|---|---|---|
| row Franco chars | 1,993 | 4,332 | 4,658 | 5,015 | 5,326 | 6,805 |
| row Egyptian chars | 1,662 | 3,799 | 4,478 | 5,286 | 5,842 | 6,770 |
| **line** Franco chars (clean) | 177 | 444 | 569 | 935 | 1,891 | 5,325 |
| **line** Egyptian chars (clean) | 146 | 365 | 468 | 770 | 1,568 | 5,456 |
| line Franco words | 27 | 69 | 88 | 144 | 287 | 941 |

The target is shorter than the source: the median line ratio target/source in characters is **0.826** (p1 0.70, p99 1.07).
Digits and digraphs (`sh`, `kh`, `3`, `7`) collapse to one Arabic letter, and short vowels are not written.

## 3. Line and word alignment
* Raw line counts are equal in **69.2%** of rows. After dropping blank lines (Franco has blank lines in 52.8% of rows,
  Egyptian in 29.3%), they are equal in **88.5%**. The remaining 11.5% need similarity alignment.
* Within matched lines, only **30.3%** of line pairs have the same number of whitespace tokens, so a pure word-level
  dictionary covers a minority of the data. Reasons, over 27,200 sampled misaligned lines:
  the article written apart (`el ta2a` → `الطاقة`), 18.2k; clitics written apart (`w`, `b`, `l`, `fe` + word → one Arabic word), 17.9k;
  extra or split words in the target, 2.7k; hyphen joins (`el-kelb`), 2.6k; free-standing punctuation, 1.3k.

## 4. Character inventories (`charset_*.csv`, `flags.csv`)
| property | rows | % rows |
|---|---|---|
| Franco has uppercase | 413,422 | 76.1% |
| Franco has Western digits | 538,097 | 99.1% |
| Franco has ANY Arabic letter | 89,152 | 16.4% |
| Franco is **mostly Arabic** (>30% of letters) | 18,378 | 3.4% |
| Franco has accented Latin (é, ü) | 9,019 | 1.7% |
| emoji (Franco / Egyptian) | 5,985 / 6,083 | 1.1% |
| Egyptian has Latin letters | 179,175 | 33.0% (only 0.79% of tokens) |
| Egyptian has Western digits 0-9 | 361,627 | 66.6% |
| Egyptian has Arabic-Indic digits ٠-٩ | 64,224 | 11.8% |
| Egyptian has tashkeel | 452,173 | 83.3% (mostly tanween fathatan: 1.94M chars) |
| Egyptian has tatweel ـ | 74,614 | 13.7% |
| zero-width chars (F / E) | 98 / 195 | <0.04% |

Egyptian letter variants (character counts): ا 121.2M, أ 14.6M, إ 6.2M, آ 0.6M; ة 27.6M vs ه 19.9M; ى 5.3M vs ي 72.0M;
؟ 645k vs ? 4.8k; ، 11.0M vs , 139k. The target uses hamza forms and ة/ى consistently enough that they must be predicted:
**we do not normalize them**.
Franco apostrophe variants: `'` 7.24M, `’` 123k, `′` 1.5k, plus a few hundred others.

## 5. Arabizi conventions (`arabizi_conventions.csv`)
These come from presence association on aligned word pairs: P(Arabic letter in target | unit in source), minus the base rate.
| unit | main Arabic letter | notes |
|---|---|---|
| 2 | **ق 0.50** / أ 0.17 | word-initial `2`: ق 43%, أ 20%, ا 13%, إ 8%. Egyptian `2` is mostly the glottal-stop ق |
| 3 | ع 0.90 | |
| 5 | خ 0.84 | |
| 6 | ط 0.72 | |
| 7 | ح 0.84 | |
| 8 | ق 0.53 | rare as a letter (890 words); `8` is almost always a real number |
| 9 | ق 0.66 / ص 0.19 | rare as a letter (3.7k words) |
| 3' / 7' / 6' / 9' | ع(غ) / ح(خ) / ط(ظ) / ق(ض) | apostrophe marks the dotted letter, inconsistently |
| sh / kh / gh | ش 0.90 / خ 0.90 / غ 0.81 | |
| th | ث 0.69 (ت 0.34) | |
| dh | ه 0.69 / د 0.60 | mostly the `h` of `dah`, not ذ |
| ou, oo | و ~0.88 | |
| ee, ei, ai, ay | ي ~0.9 | |
| q / j / g / v / p / x | ق / ج / ج(غ) / ف / ب / كس | |

## 6. Spelling variation (`spelling_variants.csv`)
Vocabulary on the sample (edge punctuation stripped, Franco lowercased): **477,987 Franco** types vs **184,893 Egyptian** types.
**23,630 Egyptian words have more than 5 Franco spellings** (4,914 have more than 20). Examples:
* عايز: 3ayez, 3ayz, ayz
* عشان: 3ashan 47%, 3shan 35%, ashan, 3'shan
* دلوقتي: delwa2ty, dl2ty, delw2ty, dl2ety, dlw2ty
* ممكن: momken 64%, mmkn 10%, momkn, mmken

## 7. Repeated characters
0.18% of Franco tokens contain a character repeated 3+ times. Many of these are numbers (`1000`) or `...`, which must never be squashed.
For letter elongations in aligned pairs, the target **also elongates** 9.7% of the time and has a doubled letter 36.1% of the time:
`yaaah` → `ياااه`, `hhhhh` → `هههههه`, but `keteeer` → `كتير` and `mmmkn` → `ممكن`. Squashing is therefore lossy and is tested by ablation.
After cleaning, 2.35% of lines contain an elongated letter.

## 8. Mixed content
* **Numbers**: 2.65M number tokens in Franco. In aligned pairs, **94.6% stay as digits** in the target; the rest are mostly
  misalignment noise, e.g. `4` → `أربع`. The TA says test targets use Arabic-Indic digits, so target digits are converted (`١٢٣`).
* **English / acronyms / citations** in the target (`PDF`, `ISBN`, `and`, `of`) occur in 33% of rows but only 0.79% of tokens.
  The TA says the test has none, so these word pairs are removed.
* **URLs / e-mails**: about 40k rows, copied verbatim in the target.
* **Laughter**: about 4k rows. `hahaha`/`hhhhh` → `ههههه` (length roughly preserved).
* **Noise clusters after cleaning** (`noise_clusters.csv`, 5% line sample):
  * MSA/vowel-less romanization (`qalt 'edarat alghza2`): 3.6% of lines. A legitimate style, so it is kept.
  * Very long lines (>1,000 chars): 0.8% of lines but 4.9% of target characters.
  * Low skeleton similarity, where the target is not a transliteration: 0.4%.
  * Code or formula symbols: 0.2%.
  * Lines that are mostly numbers: 0.2%.
  * Laughter: 0.1%.

## 9. Conclusions → preprocessing decisions
* Work on **line pairs**. Drop blank lines, pair by position when counts match, and align by similarity otherwise.
* Drop rows whose Franco is really Arabic (3.4%), plus empty rows and duplicate pairs (TA note 2, and these are not transliteration).
* Remove Arabic-in-Franco and English-in-target **word pairs** (TA notes 2 and 3). Drop the line if no partner is found.
* Remove emoji on both sides (TA note 4). Convert target digits to Arabic-Indic (TA note 5). Franco keeps Western digits:
  2/3/5/6/7/8/9 are letters, and real numbers are copied and converted.
* Source normalization (lowercasing, apostrophes, whitespace, squashing) is decided by **ablation** with the baseline.
  The target keeps hamza, ة, ى, tashkeel and tatweel, because CER is computed on it.
* **Max sequence length**: lines are long (p95 = 569 Franco chars). A 512-char limit covers 93% of line pairs, 384 covers 86%,
  and 256 covers 67%. Recommendation: **split lines longer than 384 source characters at sentence boundaries**
  (`. ! ? ؟ ،`, applied identically at inference), then cap at **512 source / 512 target characters**.
