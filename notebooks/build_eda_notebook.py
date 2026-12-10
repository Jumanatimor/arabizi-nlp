"""Generates notebooks/01_eda.ipynb (so the notebook stays diff-friendly in git).
Run:  python notebooks/build_eda_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
"""
import os
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# 01 – Exploratory data analysis: Egyptian Arabizi → Arabic

**Unit of data.** Each row of `dataset.csv` is a whole multi-line *article* (median ≈13 lines, ≈2,000 chars),
not a sentence. Statistics are therefore given at three levels: **row (article)**, **line** (non-empty
lines of rows whose Franco/Egyptian line counts match), and **word** (whitespace tokens of line pairs
with equal token counts, on a deterministic 10 % row sample).

All numbers come from one streaming pass, `src/eda_scan.py`, cached in `results/eda/eda_stats.pkl`.""")

code("""import os, sys, pickle, subprocess, re
from collections import Counter, defaultdict
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Image

ROOT = os.environ.get("PROJECT_ROOT") or (os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd())
sys.path.insert(0, os.path.join(ROOT, "src"))
STATS = os.environ.get("EDA_STATS", os.path.join(ROOT, "results", "eda", "eda_stats.pkl"))
FIG = os.environ.get("EDA_FIG", os.path.join(ROOT, "results", "eda")); os.makedirs(FIG, exist_ok=True)
if not os.path.exists(STATS):
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "eda_scan.py"),
                    "--input", os.path.join(ROOT, "data", "dataset.csv"), "--out", STATS], check=True)
S = pickle.load(open(STATS, "rb"))
N = S["n"]; R = S["row"]; L = S["line"]
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)
pct = lambda x: f"{100*x/N:.2f}%"
def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), dpi=130); plt.close(); display(Image(os.path.join(FIG, name)))
print(f"rows: {N:,}   lines (matched rows): {len(L['f_chars']):,}   sampled word pairs: {S['n_wordpairs']:,}")""")

md("## 1. Integrity")
code("""ids = pd.Series(S["ids"])
hf, he, hfe = pd.Series(S["hash_f"]), pd.Series(S["hash_e"]), pd.Series(S["hash_fe"])
dup_f = hf.duplicated(keep=False)
grp = pd.DataFrame({"hf": hf, "hfe": hfe})[dup_f].groupby("hf")["hfe"].nunique()
integ = pd.DataFrame({"value": {
    "rows": N,
    "empty/blank Franco": S["flags"]["empty_franco"],
    "empty/blank Egyptian": S["flags"]["empty_egyptian"],
    "duplicate IDs": int(ids.duplicated().sum()),
    "duplicate (Franco, Egyptian) rows (extra copies)": int(hfe.duplicated().sum()),
    "duplicate Franco rows (extra copies)": int(hf.duplicated().sum()),
    "duplicate Egyptian rows (extra copies)": int(he.duplicated().sum()),
    "Franco strings mapping to >1 different target": int((grp > 1).sum()),
    "Franco == Egyptian (identical cells)": S["flags"]["franco_equals_egyptian"],
}})
display(integ)
integ.to_csv(os.path.join(FIG, "integrity.csv"), encoding="utf-8-sig")""")

md("""## 2. Lengths
Row (article) lengths, line lengths (non-empty lines, rows whose line counts match) and the target/source ratio.""")
code("""P = [50, 90, 95, 99, 99.9, 100]
def ptab(d, keys):
    return pd.DataFrame({k: np.percentile(d[k], P) for k in keys}, index=[f"p{p}" for p in P]).round(1).T
row_tab = ptab(R, ["f_chars", "e_chars", "f_words", "e_words", "f_lines", "e_lines"])
line_tab = ptab(L, ["f_chars", "e_chars", "f_words", "e_words"])
ratio_row = R["e_chars"] / np.maximum(1, R["f_chars"]); ratio_line = L["e_chars"] / np.maximum(1, L["f_chars"])
rt = pd.DataFrame({"row ratio tgt/src": np.percentile(ratio_row, [1, 5, 50, 95, 99]),
                   "line ratio tgt/src": np.percentile(ratio_line, [1, 5, 50, 95, 99])}, index=["p1","p5","p50","p95","p99"]).round(3).T
print("ROW (article) level"); display(row_tab)
print("LINE level"); display(line_tab)
display(rt)
row_tab.to_csv(os.path.join(FIG, "lengths_row.csv")); line_tab.to_csv(os.path.join(FIG, "lengths_line.csv")); rt.to_csv(os.path.join(FIG, "length_ratio.csv"))
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for a, (d, k, t, clip) in zip(ax.ravel(), [(R, "f_chars", "Row Franco chars", 8000), (R, "e_chars", "Row Egyptian chars", 8000),
                                           (R, "f_lines", "Row non-empty lines", 80),
                                           (L, "f_chars", "Line Franco chars", 1000), (L, "e_chars", "Line Egyptian chars", 1000),
                                           (L, "f_words", "Line Franco words", 200)]):
    a.hist(np.clip(d[k], 0, clip), bins=80, color="#4C72B0"); a.set_title(f"{t} (clipped at {clip})"); a.set_yscale("log")
savefig("lengths_hist.png")
plt.figure(figsize=(6, 3.5)); plt.hist(np.clip(ratio_line, 0, 2.5), bins=100, color="#55A868")
plt.title("Line length ratio Egyptian/Franco (chars)"); plt.xlabel("ratio"); savefig("length_ratio_hist.png")""")

md("""## 3. Line and word alignment
First the **line** level (can lines be paired by index?), then **word** level (can a word dictionary work?).""")
code("""fl, el, flr, elr = R["f_lines"], R["e_lines"], R["f_lines_raw"], R["e_lines_raw"]
print(f"rows with equal RAW line counts       : {np.mean(flr==elr)*100:.2f}%")
print(f"rows with equal NON-EMPTY line counts : {np.mean(fl==el)*100:.2f}%   <- blank lines explain most raw mismatches")
print(f"rows where Franco has blank lines     : {pct(S['flags']['franco_has_blank_lines'])},  Egyptian: {pct(S['flags']['egyptian_has_blank_lines'])}")
d = (el - fl); vc = pd.Series(np.clip(d, -5, 5)).value_counts().sort_index()
print("Egyptian minus Franco non-empty lines (clipped):"); display(vc.to_frame("rows").T)
same_w = np.mean(L["f_words"] == L["e_words"])
print(f"\\nLINE pairs with the same number of whitespace tokens: {same_w*100:.2f}%")
wd = pd.Series(np.clip(L["e_words"] - L["f_words"], -6, 6)).value_counts().sort_index() / len(L["f_words"]) * 100
plt.figure(figsize=(7, 3.5)); wd.plot(kind="bar", color="#C44E52"); plt.ylabel("% of line pairs")
plt.title("Egyptian tokens − Franco tokens per line (clipped ±6)"); savefig("word_count_diff.png")""")
code("""# 10 misaligned line pairs, with an automatic reason
def why(f, e):
    ft, et = f.split(), e.split(); r = []
    if re.search(r"\\b(el|il|al)[- ]\\w", f.lower()) and any(t.startswith(("ال", "وال", "بال", "لل", "فال")) for t in et): r.append("article el- split/attached")
    if re.search(r"(^|\\s)(w|we|wa|b|be|bi|l|le|f|fe|fi|ka)[- ]\\w", f.lower()): r.append("clitic w-/b-/l-/f- written apart")
    if "-" in f and "-" not in e: r.append("hyphen joins/splits")
    if re.search(r"\\s[^\\w\\s]+\\s", f) or re.search(r"\\s[^\\w\\s]+\\s", e): r.append("free-standing punctuation")
    if len(et) > len(ft): r.append("target has more words (split / added word)")
    if len(et) < len(ft) and not r: r.append("source has more words (merge / dropped word)")
    return "; ".join(r) or "paraphrase / other"
mis = pd.DataFrame(S["misaligned"][:10], columns=["Franco line", "Egyptian line"])
mis["n_f"] = mis["Franco line"].str.split().str.len(); mis["n_e"] = mis["Egyptian line"].str.split().str.len()
mis["reason"] = [why(f, e) for f, e in zip(mis["Franco line"], mis["Egyptian line"])]
display(mis)
reasons = Counter(r for f, e in S["misaligned"] for r in why(f, e).split("; "))
print("Reason counts over", len(S["misaligned"]), "sampled misaligned lines:"); display(pd.Series(reasons).sort_values(ascending=False).to_frame("lines"))""")

md("## 4. Character inventories")
code("""def inv(counter):
    df = pd.DataFrame(counter.most_common(), columns=["char", "count"])
    df["codepoint"] = df["char"].map(lambda c: f"U+{ord(c):04X}")
    import unicodedata as ud
    df["name"] = df["char"].map(lambda c: ud.name(c, "?"))
    df["cat"] = df["char"].map(ud.category)
    df["char"] = df["char"].map(lambda c: repr(c) if c.isspace() or ud.category(c).startswith("C") else c)
    return df
inv_f, inv_e = inv(S["chars_f"]), inv(S["chars_e"])
inv_f.to_csv(os.path.join(FIG, "charset_franco.csv"), index=False, encoding="utf-8-sig")
inv_e.to_csv(os.path.join(FIG, "charset_egyptian.csv"), index=False, encoding="utf-8-sig")
print(f"distinct chars: Franco {len(inv_f):,}   Egyptian {len(inv_e):,}")
print("Franco top 60:"); display(inv_f.head(60).T)
print("Egyptian top 60:"); display(inv_e.head(60).T)""")
code("""F, E = S["chars_f"], S["chars_e"]
def total(counter, pred): return sum(c for ch, c in counter.items() if pred(ch))
import unicodedata as ud
from charsets import RE_EMOJI, RE_ZERO_WIDTH, RE_TASHKEEL
flags = S["flags"]
rows = [
 ("Franco: rows with uppercase", flags["franco_has_upper"]),
 ("Franco: rows with Western digits", flags["franco_has_digit"]),
 ("Franco: rows with Arabic-Indic digits", flags["franco_has_eastern_digit"]),
 ("Franco: rows with ANY Arabic letter", flags["franco_has_arabic_letter"]),
 ("Franco: rows MOSTLY Arabic (>30% of letters)", flags["franco_mostly_arabic(>30%)"]),
 ("Franco: rows with accented Latin (é, ü…)", flags["franco_has_accented_latin"]),
 ("Franco: rows with emoji", flags["franco_has_emoji"]),
 ("Egyptian: rows with emoji", flags["egyptian_has_emoji"]),
 ("Egyptian: rows with Latin letters", flags["egyptian_has_latin"]),
 ("Egyptian: rows with Western digits 0-9", flags["egyptian_has_western_digit"]),
 ("Egyptian: rows with Arabic-Indic digits", flags["egyptian_has_eastern_digit"]),
 ("Egyptian: rows with tashkeel", flags["egyptian_has_tashkeel"]),
 ("Egyptian: rows with tatweel ـ", flags["egyptian_has_tatweel"]),
 ("rows with zero-width chars (F / E)", f'{flags["franco_has_zero_width"]} / {flags["egyptian_has_zero_width"]}'),
 ("rows with odd whitespace (F / E)", f'{flags["franco_has_odd_space"]} / {flags["egyptian_has_odd_space"]}'),
]
flag_tab = pd.DataFrame(rows, columns=["property", "rows"])
flag_tab["% rows"] = [pct(r) if isinstance(r, (int, np.integer)) else "" for r in flag_tab["rows"]]
display(flag_tab); flag_tab.to_csv(os.path.join(FIG, "flags.csv"), index=False, encoding="utf-8-sig")
T = S["tok"]
print(f"Franco tokens: {T['franco_tokens']:,};  Arabic-script tokens in Franco: {T['franco_arabic_tokens']:,} ({100*T['franco_arabic_tokens']/T['franco_tokens']:.2f}%), mixed-script (e.g. 'khلال'): {T['franco_mixed_script_tokens']:,}")
print(f"Egyptian tokens: {T['egyptian_tokens']:,};  Latin-script tokens in Egyptian: {T['egyptian_latin_tokens']:,} ({100*T['egyptian_latin_tokens']/T['egyptian_tokens']:.2f}%)")
print("Digits in Franco:", {d: F[d] for d in "0123456789"})
print("Digits in Egyptian (Western):", {d: E[d] for d in "0123456789"})
print("Digits in Egyptian (Arabic-Indic):", {d: E[d] for d in "٠١٢٣٤٥٦٧٨٩"})
pairs = {"ا":"ا", "أ":"أ", "إ":"إ", "آ":"آ", "ة":"ة", "ه":"ه", "ى":"ى", "ي":"ي", "؟":"؟", "?":"?", "،":"،", ",":",", "ـ":"ـ (tatweel)"}
print("Variant letters in Egyptian:", {v: E[k] for k, v in pairs.items()})
print("Tashkeel in Egyptian:", {ud.name(c).replace("ARABIC ", ""): E[c] for c in E if RE_TASHKEEL.match(c)})
print("Emoji chars (F/E):", sum(c for ch, c in F.items() if RE_EMOJI.match(ch)), "/", sum(c for ch, c in E.items() if RE_EMOJI.match(ch)))
print("Zero-width chars (F/E):", {f"U+{ord(ch):04X}": c for ch, c in F.items() if RE_ZERO_WIDTH.match(ch)}, {f"U+{ord(ch):04X}": c for ch, c in E.items() if RE_ZERO_WIDTH.match(ch)})
print("Apostrophe-like in Franco:", {ch: F[ch] for ch in "'’‘`´ʼ′" if F[ch]})
punct_f = {ch: c for ch, c in F.most_common() if ud.category(ch).startswith("P") or ud.category(ch).startswith("S")}
print("Franco punctuation/symbols (top 30):", dict(list(punct_f.items())[:30]))""")
code("""for k in ["franco_arabic_token", "franco_mixed_script_token", "egyptian_latin_token"]:
    print(k, "examples:", S["ex"].get(k, [])[:25])
print("\\nRows whose Franco is mostly Arabic (first 5):")
for rid, f, e in S["ex"].get("franco_mostly_arabic(>30%)", [])[:5]:
    print(f"  ID {rid}: F: {f[:110]!r}\\n          E: {e[:110]!r}")
sh = S["arabic_share_f"]
plt.figure(figsize=(7, 3.2)); plt.hist(sh[sh > 0], bins=50, color="#8172B2"); plt.yscale("log")
plt.title("Share of Arabic letters in Franco (rows with any Arabic)"); plt.xlabel("Arabic / (Arabic+Latin) letters"); savefig("arabic_share_franco.png")
print("rows by Arabic share in Franco:", {f"(>{t})": int((sh > t).sum()) for t in [0, 0.01, 0.05, 0.3, 0.9]})""")

md("""## 5. Arabizi conventions (letter association)
For every aligned word pair (sampled), we test which Arabic letters appear in the target word when a Franco
unit (digit or digraph) appears in the source word. `lift = P(letter in target | unit in source) / P(letter in target)`.
The top letters by `P(letter|unit) − P(letter)` are the unit's likely transliterations. No external tools.""")
code("""# Only real Arabizi words: Franco word has a Latin letter and no Arabic; target word is pure Arabic letters.
# (This excludes number tokens like '2013' -> '2013', which would hide what 8 / 9 mean as letters.)
AR = set(chr(c) for c in range(0x0621, 0x064B)) - {"\\u0640"}
UNITS = ["2","3","5","6","7","8","9","3'","7'","6'","9'","sh","ch","kh","gh","th","dh","ou","oo","ee","aa","ei","ai","ay","q","x","c","v","p","z","j","g"]
unit_n, unit_l, letter_df, n_all = Counter(), defaultdict(Counter), Counter(), 0
pos_n, pos_l = Counter(), defaultdict(Counter)          # digit 2 / 3 / 7 at word start vs inside
for (f, e), c in S["pairs"].items():
    if not re.search("[a-z]", f) or re.search("[\\u0600-\\u06FF]", f) or not re.fullmatch("[\\u0621-\\u064A\\u064B-\\u0652]+", e):
        continue
    letters = set(e) & AR; n_all += c; letter_df.update({l: c for l in letters})
    for u in UNITS:
        if u in f:
            unit_n[u] += c
            for l in letters: unit_l[u][l] += c
    for d in "2378":
        if d in f:
            k = f"{d} initial" if f.startswith(d) else f"{d} inside"
            pos_n[k] += c; pos_l[k][e[0] if f.startswith(d) else "-"] += c
base = {l: c / n_all for l, c in letter_df.items()}
rows = []
for u in UNITS:
    n = unit_n.get(u, 0)
    if not n: continue
    sc = sorted(((unit_l[u][l] / n - base[l], l, unit_l[u][l] / n) for l in unit_l[u]), reverse=True)[:4]
    rows.append({"unit": u, "word tokens": n, **{f"#{i+1}": f"{l} (P={p:.2f}, +{d:.2f})" for i, (d, l, p) in enumerate(sc)}})
conv = pd.DataFrame(rows); display(conv); conv.to_csv(os.path.join(FIG, "arabizi_conventions.csv"), index=False, encoding="utf-8-sig")
print("First Arabic letter of the target when the Franco word STARTS with a digit:")
for k in ["2 initial", "3 initial", "7 initial", "8 initial"]:
    if pos_n[k]: print(f"  {k:10s} n={pos_n[k]:6,}:", ", ".join(f"{l} {c/pos_n[k]:.0%}" for l, c in pos_l[k].most_common(5)))""")

md("## 6. Spelling variation and vocabulary")
code("""pairs = S["pairs"]
by_e = defaultdict(Counter); by_f = defaultdict(Counter)
for (f, e), c in pairs.items():
    by_e[e][f] += c; by_f[f][e] += c
freq_e = Counter({e: sum(c.values()) for e, c in by_e.items()})
print(f"sampled aligned word pairs: {S['n_wordpairs']:,};  distinct pairs: {len(pairs):,}")
print(f"vocab (sample, edge punctuation stripped, Franco lowercased): Franco {len(by_f):,}  Egyptian {len(by_e):,}")
nvar = pd.Series({e: len(c) for e, c in by_e.items()})
print(f"Egyptian words with >5 Franco variants: {(nvar > 5).sum():,}   (>20: {(nvar > 20).sum():,})")
rows = []
for e, n in freq_e.most_common(25):
    top = by_e[e].most_common(8); tot = sum(by_e[e].values())
    rows.append({"egyptian": e, "count": n, "n_variants": len(by_e[e]), "top Franco spellings (share)": ", ".join(f"{f} ({c/tot:.0%})" for f, c in top)})
var_tab = pd.DataFrame(rows); display(var_tab); var_tab.to_csv(os.path.join(FIG, "spelling_variants.csv"), index=False, encoding="utf-8-sig")
for w in ["عايز", "عشان", "كده", "دلوقتي", "إزاي", "ازاي"]:
    if w in by_e: print(w, "->", by_e[w].most_common(12))""")
code("""# Ambiguity the other way: one Franco word -> several Egyptian words
amb = pd.Series({f: len(c) for f, c in by_f.items()}); ffreq = Counter({f: sum(c.values()) for f, c in by_f.items()})
tok_amb = sum(ffreq[f] for f in by_f if len(by_f[f]) > 1) / sum(ffreq.values())
top1 = sum(c.most_common(1)[0][1] for c in by_f.values()) / sum(ffreq.values())
print(f"tokens whose Franco word has >1 target spelling: {tok_amb:.1%};  oracle 'most frequent target' word accuracy: {top1:.1%}")
rows = [{"franco": f, "count": n, "targets": ", ".join(f"{e} ({c/n:.0%})" for e, c in by_f[f].most_common(5))} for f, n in ffreq.most_common(25)]
display(pd.DataFrame(rows))""")

md("## 7. Repeated characters")
code("""T = S["tok"]
print(f"Franco tokens with a char repeated 3+ times: {T['franco_repeat3_tokens']:,} ({100*T['franco_repeat3_tokens']/T['franco_tokens']:.3f}%)")
print(f"Egyptian tokens with an Arabic letter repeated 3+: {T['egyptian_repeat3_tokens']:,} ({100*T['egyptian_repeat3_tokens']/T['egyptian_tokens']:.3f}%)")
rp = S["repeat_pairs"]
letter_rep = {k: c for k, c in rp.items() if re.search(r"([a-z])\\1{2,}", k[0])}
digit_rep = sum(c for k, c in rp.items() if re.fullmatch(r"[\\d,.%]+", k[0]))
kept = sum(c for (f, e), c in letter_rep.items() if re.search(r"([\\u0621-\\u064A])\\1{2,}", e))
two = sum(c for (f, e), c in letter_rep.items() if re.search(r"([\\u0621-\\u064A])\\1", e))
tot = sum(letter_rep.values())
print(f"sampled aligned pairs with a repeated LETTER in Franco: {tot:,};  target also has 3+ repeat: {kept/tot:.1%};  target has a doubled letter: {two/tot:.1%}")
print(f"(repeats that are digits/numbers like 1000, 150,000: {digit_rep:,} — must never be squashed)")
display(pd.DataFrame(Counter(letter_rep).most_common(30), columns=["(franco, egyptian)", "count"]))""")

md("## 8. Mixed content: numbers, English, URLs, laughter")
code("""num = S["num_to_tgt"]; tot = sum(num.values())
def kind(e):
    if re.fullmatch(r"[\\d.,:/%()\\[\\]+-]+", e): return "same Western digits"
    if re.search("[٠-٩]", e): return "Arabic-Indic digits"
    if re.search("[\\u0621-\\u064A]", e): return "spelled in Arabic words"
    return "other"
kinds = Counter()
for (f, e), c in num.items(): kinds[kind(e)] += c
print(f"Franco number tokens (all rows): {S['tok']['franco_number_tokens']:,}; aligned sample: {tot:,}")
display(pd.Series(kinds).sort_values(ascending=False).to_frame("tokens").assign(share=lambda d: (d.tokens/tot).round(4)))
print("examples spelled in Arabic:", [(f, e, c) for (f, e), c in num.most_common() if kind(e) == "spelled in Arabic words"][:15])
print("examples Arabic-Indic:", [(f, e, c) for (f, e), c in num.most_common() if kind(e) == "Arabic-Indic digits"][:10])
fl_ = S["flags"]
print(f"\\nrows with URL (F/E): {fl_['franco_has_url']:,} / {fl_['egyptian_has_url']:,};  e-mail in Franco: {fl_['franco_has_email']:,}")
print("URL pairs:", S["url_to_tgt"].most_common(8))
print(f"rows with laughter (F/E): {fl_['franco_has_laugh']:,} / {fl_['egyptian_has_laugh']:,}")
print("laughter pairs:", S["laugh_to_tgt"].most_common(15))
lat = [(f, e, c) for (f, e), c in S["pairs"].most_common(3000) if re.search("[A-Za-z]", e)][:25]
print("\\nEnglish kept in target (top aligned pairs):", lat)""")

md("## 9. Conclusions\nSee `results/eda/eda_summary.md` for the written conclusions and preprocessing decisions.")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_eda.ipynb")
nbf.write(nb, out)
print("wrote", out)
