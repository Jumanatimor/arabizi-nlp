"""Hand-checked unit tests for src/metrics.py.   Run:  python -m pytest tests -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import metrics  # noqa: E402
from metrics import _lev_python, cer, evaluate, exact_match, levenshtein, wer  # noqa: E402


@pytest.mark.parametrize("a,b,d", [
    ("", "", 0), ("abc", "", 3), ("", "abc", 3), ("kitten", "sitting", 3),
    ("عايز", "عاوز", 1),            # one substitution
    ("عايز", "عايزه", 1),           # one insertion
    ("الطاقة", "الطاقه", 1),         # ة vs ه counts as an error
    ("مصر", "رصم", 2),
])
def test_levenshtein_chars(a, b, d):
    assert levenshtein(a, b) == d
    assert _lev_python(a, b) == d   # fallback agrees


def test_levenshtein_tokens():
    assert levenshtein("انا عايز اروح".split(), "انا عاوز اروح".split()) == 1
    assert _lev_python(["a", "b", "c"], ["a", "c"]) == 1


def test_cer_is_corpus_level_not_mean():
    # item 1: 1 error / 4 chars, item 2: 0 errors / 16 chars
    preds = ["عاوز", "a" * 16]
    refs = ["عايز", "a" * 16]
    assert cer(preds, refs) == pytest.approx(1 / 20)          # corpus: 1/20 = 0.05
    assert cer(preds, refs) != pytest.approx((0.25 + 0) / 2)  # NOT mean of 0.25 and 0


def test_wer_and_em():
    preds = ["انا عاوز اروح", "ازيك"]
    refs = ["انا عايز اروح", "ازيك"]
    assert wer(preds, refs) == pytest.approx(1 / 4)
    assert exact_match(preds, refs) == pytest.approx(50.0)


def test_newline_counts_as_character():
    assert cer(["ab"], ["a\nb"]) == pytest.approx(1 / 3)


def test_evaluate_keys_and_ci():
    r = evaluate(["ab", "cd"], ["ab", "ce"], with_ci=True)
    assert r["cer"] == pytest.approx(1 / 4) and r["em"] == 50.0 and r["n"] == 2
    lo, hi = r["cer_ci95"]
    assert 0 <= lo <= r["cer"] <= hi <= 1


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        cer(["a"], ["a", "b"])


def test_fallback_matches_rapidfuzz(monkeypatch):
    monkeypatch.setattr(metrics, "_RFLev", None)
    assert metrics.cer(["عاوز"], ["عايز"]) == pytest.approx(0.25)
