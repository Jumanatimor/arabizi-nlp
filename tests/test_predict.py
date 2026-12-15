"""Row handling of src/predict.py (no model needed: the decoder is replaced by a fake one)."""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import predict  # noqa: E402


def fake(lines, runs, beam=3, ckpt="", device=None, mode="average", **kw):
    return [f"<{l}>" if l else "" for l in lines]


def test_rows_order_and_lines_are_kept(monkeypatch):
    monkeypatch.setattr(predict, "predict_lines", fake)
    texts = ["Ana", "", "awel satr\n\ntany satr", "  ", "null", "a\r\nb"]
    out = predict.predict_texts(texts, ["x"])
    assert out == ["<ana>", "", "<awel satr>\n<tany satr>", "", "<null>", "<a>\n<b>"]
    assert predict.predict_texts(["a\n\nb"], ["x"], keep_blank=True) == ["<a>\n\n<b>"]


def test_csv_round_trip(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    with open(src, "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh).writerows([["id", "franco"], ["7", "null"], ["3", 'a "b", c\nd'], ["5", ""]])
    ids, texts, refs = predict.read_input(str(src), "Franco", "ID", 0)
    assert ids == ["7", "3", "5"] and texts == ["null", 'a "b", c\nd', ""] and refs is None
    predict.write_output(str(dst), ids, texts, "ID", "Egyptian")
    with open(dst, encoding="utf-8", newline="") as fh:
        assert list(csv.reader(fh)) == [["ID", "Egyptian"], ["7", "null"], ["3", 'a "b", c\nd'], ["5", ""]]


def test_consensus():
    assert predict.consensus(["abcd", "abce", "abce"]) == "abce"
    assert predict.consensus(["abc", "xyz"]) == "abc"            # two models: the first one wins
    assert predict.consensus(["abc", "abd", "abe"]) == "abc"     # tie: the first one wins
