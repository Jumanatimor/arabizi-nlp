# Egyptian Arabizi → Egyptian Arabic transliteration (CMPS454)

Transliterate Franco-Arabic (Latin letters + digits such as 2, 3, 5, 7) into Egyptian Arabic script,
keeping the dialect. Ranked by **CER** (corpus-level; lower is better); WER and exact match are also reported.
Everything is learned from `data/dataset.csv` only: no external data, models or word lists.

## Data v2 (13 Dec 2026): read this first
The line aligner had a bug (merged lines counted double), which mispaired many lines in the 11% of articles whose two
sides have different line counts. It is fixed, and **all data files were rebuilt** (details: Part E of
`results/preprocessing_report.md`). The article split and the vocabularies are unchanged, so old models still load.

* **Scores on data v2 cannot be compared with the older scores in the Status table.** Re-score old models first.
* There are two training files: `train_norm.csv` (all pairs) and `train_filtered_norm.csv` (without pairs whose Arabic
  is not a transliteration). Choose with `--train_split train` or `--train_split train_filtered`.
* Training logs and `--eval_full` now also report `cer_clean`: CER on dev lines with similarity >= 0.7.
* If you trained before this change: **delete `data/processed/char_cache`** (it holds the old data) and use **new run
  names** (an old name resumes the old run).

### Train on Kaggle
Add the team's private dataset (`train_norm.csv`, `train_filtered_norm.csv`, `dev_norm.csv`), choose the GPU "T4 x2",
turn Internet on, then in a notebook cell:
```bash
!git clone -b fix-alignment https://github.com/Jumanatimor/arabizi-nlp.git
%cd arabizi-nlp
!pip install -q rapidfuzz
!for f in $(find /kaggle/input -name "*_norm.csv"); do ln -sf "$f" data/; done; ls -la data
```
A/B data test (same small BiLSTM, one GPU each):
```bash
!CUDA_VISIBLE_DEVICES=0 python -u src/train_bilstm.py --run ab_all --train_split train --max_steps 40000 > ab_all.out 2>&1 & \
 CUDA_VISIBLE_DEVICES=1 python -u src/train_bilstm.py --run ab_filtered --train_split train_filtered --max_steps 40000 > ab_filtered.out 2>&1 & wait
```
Transformer sizes (9M, 27M and 47M parameters; run with `--arch transformer --train_split train_filtered --dropout 0.1
--lr 0.0005 --warmup 4000 --max_steps 40000` and a different `--run` name each):

| Size | Settings |
|---|---|
| 9M | defaults |
| 27M | `--d_model 384 --heads 6 --enc_layers 6 --dec_layers 6 --ff 1536` |
| 47M | `--d_model 512 --heads 8 --enc_layers 6 --dec_layers 6 --ff 2048` |

**One model on both GPUs** (full training runs; works for both architectures). Use `--run_name`, because `torchrun`
rejects `--run`:
```bash
!torchrun --standalone --nproc_per_node=2 src/train_bilstm.py --run_name NAME --train_split train_filtered --epochs 3 --max_hours 10 ...
```
`--max_tokens` is per GPU, so every step sees twice the data and an epoch has half as many steps. Do not compare runs
with different numbers of GPUs by step count. `--max_hours` now counts the current session only.

Save `models/<run>/last.pt` before a session ends; with it in place, the same command resumes the run.

## Status (13 Dec 2026, data v1)
**Best system so far: `bilstm_v1`, dev CER 7.18%.** All scores below are on the full dev set (97,394 lines), greedy decoding.

| System | CER | WER | Exact match | Article CER | CER seen words | CER unseen words |
|---|---|---|---|---|---|---|
| B0 rules | 22.37% | 69.14% | 0.40% | 21.44% | 5.02% | 23.94% |
| B1 dictionary | 9.42% | 20.91% | 13.23% | 8.44% | 5.84% | 34.76% |
| B2 + context | 9.29% | 20.36% | 14.39% | 8.32% | 5.65% | 34.76% |
| B3 + learned char model | 8.95% | 19.99% | 14.84% | 7.97% | 5.65% | 29.40% |
| **BiLSTM `bilstm_v1`** (best checkpoint: step 175,000) | **7.18%** | **14.76%** | **23.74%** | **6.34%** | **3.25%** | **11.79%** |
| BiLSTM `s_wide` (40,000 steps only) | 7.42% | 15.41% | 22.25% | 6.55% | 3.43% | 12.38% |
| Transformer `transformer_v1` (best checkpoint: step 190,000) | 7.34% | 15.70% | 21.39% | 6.47% | 3.62% | 12.59% |

"Seen" means the word is in the B3 dictionary. B0 has no dictionary, so do not compare its seen/unseen columns with the others.

**BiLSTM sweep** (40,000 steps each, scored on the fixed 2,000-line dev sample, so compare these only with each other;
details in `results/sweep_bilstm.csv`):

| Run | Change from `s_base` (= `bilstm_v1` settings) | CER | WER |
|---|---|---|---|
| `s_base` | none | 7.91% | 16.40% |
| **`s_wide`** | emb 256, encoder 384, decoder 768 | **7.48%** | **15.24%** |
| `s_deep` | 3 layers | 7.58% | 15.70% |
| `s_drop1` | dropout 0.1 | 7.78% | 15.93% |
| `s_lr2` | learning rate 0.002 | 7.90% | 16.23% |

**Done:** EDA, cleaning, fixed split, source normalization, baselines B0-B3, `bilstm_v1`, the BiLSTM sweep, `transformer_v1`,
and full dev evaluation of the systems in the first table.

**Not done yet:**
1. **Tuned BiLSTM `bilstm_wide_d01`** (wide + dropout 0.1, full 3 epochs): stopped at step 4,000 of 200,463 because the
   laptop ran low on memory. There is no score yet. It needs about 11-12 h on an RTX 4050, then `--eval_full`
   (commands under "Remaining work").
2. **Beam search on the full dev set.** On the 2,000-line sample, beam 3 took `bilstm_v1` from 7.17% to 7.07% CER.
3. **`test_internal`**: no system has been scored on it. Use it once, for the final system.
4. `src/predict.py` and `src/train.py` are empty placeholders (the demo is `demo/app.py`).

## Live demo
```bash
python demo/app.py            # opens http://127.0.0.1:8000: type Franco, get Egyptian Arabic
python demo/app.py --cli      # terminal-only fallback
```
Needs only `torch` and the committed `models/*/weights.pt` (no dataset, no extra packages, works offline). The page lets
you switch model (BiLSTM / Transformer / wide BiLSTM), choose greedy or beam search, compare all models side by side,
and click ready-made examples.

## Quick start: use the trained models (no dataset or training needed)
```bash
git clone https://github.com/Jumanatimor/arabizi-nlp.git
cd arabizi-nlp
git checkout split-fix-bilstm
pip install -r requirements.txt
```
With an NVIDIA GPU, also install the CUDA build of torch (command under "Reproduce everything"). CPU works for short texts.

Run this Python from the repo root to transliterate text. Change `RUN` to try another model:
```python
import argparse, sys
import torch
sys.path.insert(0, "src")
from normalize import load_config, normalize_franco
from train_bilstm import build_model, load_vocabs, transliterate_lines

RUN = "bilstm_v1"                     # or "s_wide", "transformer_v1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(f"models/{RUN}/weights.pt", map_location=device, weights_only=True)
args = argparse.Namespace(**ck["args"])
vs, vt = load_vocabs()
model = build_model(args, vs, vt).to(device)
model.load_state_dict(ck["model"])

text = "ezayak 3amel eh\nana kwayes el7amdolellah"
lines = normalize_franco(text, load_config("configs/normalize.json")).split("\n")
print("\n".join(transliterate_lines(model, lines, vs, vt, device, args.max_len, beam=3)))
```

**Models in git** (`models/`):

| File | Contents |
|---|---|
| `<run>/weights.pt` for `bilstm_v1`, `s_wide`, `transformer_v1` | best checkpoint, weights only. Same scores as `best.pt`, but **cannot resume training** |
| `<run>/args.json` | training settings of every run |
| `baseline_best.pkl.gz` | B3 baseline; unzip it before use (below) |

The full checkpoints (`best.pt`, `last.pt`, with optimizer state) are too big for GitHub and stay on the training machine.

Unzip the baseline. `--eval_full` needs it for the seen/unseen word scores, and skips those scores if it is missing:
```bash
python -c "import gzip; open('models/baseline_best.pkl','wb').write(gzip.open('models/baseline_best.pkl.gz').read())"
```

## Data facts you need first
* `dataset.csv` has 542,947 rows, but **each row is a whole multi-line article** (median about 8 lines and 2,000 chars).
  Line *i* of Franco transliterates line *i* of Egyptian, so all models work on **line pairs**.
* See `results/eda/eda_summary.md` for the full EDA and `results/preprocessing_report.md` for every
  preprocessing decision with its justification and ablation numbers.

## Layout
```
data/
  dataset.csv                      raw data (not in git)
  processed/clean_lines.csv        cleaned line pairs (+ raw copies)       <- src/build_clean.py
  splits/{train,dev,test_internal}_ids.txt   fixed article split (seed 42), COMMITTED: split.py reads these
  splits/fingerprints.json         MD5 of dataset.csv and every generated file  <- src/check_split.py
  train.csv dev.csv test_internal.csv        line level: Franco, Egyptian (+ Franco_raw, Egyptian_raw)
  dev_articles.csv test_internal_articles.csv   article level (for article CER)
  {train,dev,test_internal}_norm.csv  normalized source + untouched target <- src/finalize_preprocessing.py
  vocab_src.json vocab_tgt.json       shared char vocabularies (<pad>=0 <bos>=1 <eos>=2 <unk>=3)
configs/normalize.json             chosen source normalization (used at train AND inference time)
src/
  charsets.py        Unicode classes / regexes shared by everything
  eda_scan.py        one streaming pass over dataset.csv -> results/eda/eda_stats.pkl
  build_clean.py     TA rules + junk-row removal + line pairing/alignment
  align_fast.py      cached copy of preprocessing/align.py::align_lines (identical output, ~20x faster)
  analyze_clean.py   noise clusters left after cleaning
  split.py           builds train/dev/test_internal from the committed ID files (--reshuffle to redraw)
  check_split.py     compare your data files with the team fingerprints
  normalize.py       config-driven source normalization (+ analysis-only target helpers)
  metrics.py         CER / WER / exact match (+ bootstrap CI)
  baseline.py        B0 rules, B1 dictionary, B2 + context, B3 + learned char model; predict()
  ablate_normalize.py  normalization ablations with B1/B2
  filter_train.py    training file without pairs that are not transliterations
  char_data.py       char vocab encoding, long-line segmentation, train cache, length-bucketed batches
  train_bilstm.py    train / resume / --eval_full / --eval_sample, for the BiLSTM and (--arch transformer) the Transformer
  transformer_model.py  char Transformer encoder-decoder
  sweep_bilstm.py    BiLSTM hyperparameter sweep (40,000 steps per run, resumable)
  export_weights.py  best.pt -> small weights.pt that can be committed
  finalize_preprocessing.py  normalized splits + vocabularies
  leaderboard.py     append results to results/leaderboard.csv, save dev predictions
  preprocessing/     teammate's align.py and word_pairs.py (used by build_clean.py) and the original clean.py
notebooks/01_eda.ipynb   (generated by notebooks/build_eda_notebook.py)
results/
  eda/               figures, tables, eda_summary.md
  leaderboard.csv    every evaluated system
  sweep_bilstm.csv   BiLSTM sweep results
  runs/              training logs and evaluation output per run
  predictions/       dev predictions per system (.csv.gz in git)
  preprocessing_report.md
models/              trained models (see Quick start)
tests/               pytest: metrics, align_fast
```

## Reproduce everything (from the repo root, Python 3.10+)
Put `dataset.csv` in `data/` first (3.2 GB, not in git). The generated data needs about 9 GB more.
```bash
pip install -r requirements.txt
# NVIDIA GPU: replace the CPU-only torch wheel
pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu132
python src/eda_scan.py                       # ~4 min, 12 workers
python notebooks/build_eda_notebook.py && python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python src/build_clean.py                    # ~9 min -> data/processed/clean_lines.csv
python src/analyze_clean.py --every 20
python src/split.py                          # ~12 min -> train/dev/test_internal (uses committed IDs)
python src/check_split.py                    # must print [ok] for every file
python src/ablate_normalize.py --round 1     # ablations (20% of train, full dev)
python src/ablate_normalize.py --round 2
python src/finalize_preprocessing.py         # normalized splits (keeps the vocab)
python src/filter_train.py                   # train_filtered_norm.csv: train without bad pairs
python src/baseline.py --systems B0 B1 B2 B3 --save_best
python src/char_data.py --max_len 512        # a few min, train cache for the neural models
python src/train_bilstm.py --run bilstm_v1 --epochs 3   # ~7.5 h on an RTX 4050; resumable
python src/train_bilstm.py --run bilstm_v1 --eval_full  # ~15 min
python src/sweep_bilstm.py                   # ~12.5 h, 5 runs
python src/train_bilstm.py --run s_wide --eval_full
python src/train_bilstm.py --run transformer_v1 --arch transformer --dropout 0.1 --lr 0.0005 --warmup 4000 --epochs 3   # ~9 h
python src/train_bilstm.py --run transformer_v1 --eval_full
python src/export_weights.py bilstm_v1 s_wide transformer_v1
python -m pytest tests -q
```
To score the committed models instead of training them, build the data (up to `finalize_preprocessing.py`), then add
`--ckpt weights.pt`:
```bash
python src/train_bilstm.py --run bilstm_v1 --eval_sample --ckpt weights.pt   # 2,000 lines, seconds on a GPU, nothing logged
python src/train_bilstm.py --run bilstm_v1 --eval_full --ckpt weights.pt     # full dev, adds a leaderboard row
```

### Remaining work
```bash
# 1. tuned BiLSTM (~11-12 h). Re-run the same command to resume from models/bilstm_wide_d01/last.pt after a stop;
#    that file is not in git, so on another machine it starts from step 0.
python -u src/train_bilstm.py --run bilstm_wide_d01 --emb 256 --enc_hidden 384 --dec_hidden 768 --dropout 0.1 --epochs 3
python src/train_bilstm.py --run bilstm_wide_d01 --eval_full
# 2. beam search with the best model on the full dev set
python src/train_bilstm.py --run bilstm_v1 --eval_full --ckpt weights.pt --beam 3 --system_name BiLSTM_bilstm_v1_beam3
# 3. export a newly trained model, then add its weights.pt to git
python src/export_weights.py bilstm_wide_d01
```
Training saves every 1,000 steps. Close other apps first: the last run was stopped by low RAM on a 16 GB laptop.

Set `PYTHONIOENCODING=utf-8` on Windows so Arabic prints correctly. All CSVs are UTF-8;
prediction files are UTF-8 with BOM so Excel shows Arabic.

## Rules for every future experiment
1. Train only on `data/train.csv` (or `train_norm.csv`). Tune on `dev`. Touch `test_internal` once per finished system.
2. Normalize the source with `normalize.normalize_franco(text, load_config("configs/normalize.json"))`,
   both in training and at inference. **Never normalize the target.**
3. Score with `metrics.evaluate(preds, refs)` against the `Egyptian` column (cleaned per the team decisions,
   not normalized). Log with `leaderboard.log_result(...)`.
4. Use `data/vocab_src.json` / `data/vocab_tgt.json` for all character models.
5. Inference input is Franco text only. `baseline.predict(text)` shows the expected interface:
   normalize → split into lines → transliterate each line → join with `\n`.
