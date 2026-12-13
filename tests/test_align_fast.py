"""align_fast.align_lines must return exactly what preprocessing/align.align_lines returns."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "src", "preprocessing"))
import align  # noqa: E402
import align_fast  # noqa: E402

CASES = [
    (["n2l w t7weel el ta2a", "by7sl n2l el ta2a lma ta2a gsm", "el 2anbela el nwya"],
     ["نقل وتحويل الطاقة", "بيحصل نقل الطاقة", "لما طاقة جسم", "القنبلة النووية"]),
    (["3ayez aro7", "ana mesh fahem", "ezay keda", "x"],
     ["عايز أروح", "أنا مش فاهم ازاي كده"]),
    (["a"], ["ب", "ت", "ث"]),
    ([], ["ب"]),
]


def test_same_links():
    for fl, el in CASES:
        assert align_fast.align_lines(fl, el) == align.align_lines(fl, el)


def test_same_links_on_data():
    path = os.path.join(HERE, "..", "data", "dataset.csv")
    if not os.path.exists(path):
        return
    import pandas as pd
    df = next(pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False, chunksize=600))
    n = 0
    for f, e in zip(df.Franco, df.Egyptian):
        fl = [l.strip() for l in f.split("\n") if l.strip()]
        el = [l.strip() for l in e.split("\n") if l.strip()]
        if len(fl) != len(el) and len(fl) + len(el) < 60:
            assert align_fast.align_lines(fl, el) == align.align_lines(fl, el)
            n += 1
    assert n > 0


def test_missing_heading_does_not_shift_the_rest():
    """Regression: merges used to count double, so headings were glued to the wrong paragraph."""
    fl = ["kol maksarat kteer", "7awel le nezam ghza2y malyan bel maksarat", "daff tawabel le ta3amak",
          "el ab7ath bt2ol en el tawabel mofida", "balash tad5een"]
    el = ["كل مكسرات كتير", "حول لنظام غذائي مليان بالمكسرات", "ضيف توابل لطعامك",
          "الأبحاث بتقول إن التوابل مفيدة", "بلاش تدخين"]
    for k in range(len(fl)):                      # drop any one Franco line: the others must still pair 1-1
        want = [(f, e) for i, (f, e) in enumerate(zip(fl, el)) if i != k]
        got = [(f, e) for f, e, _ in align_fast.align_lines(fl[:k] + fl[k + 1:], el)]
        assert got == want
