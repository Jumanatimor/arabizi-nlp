"""An ensemble of one model (or of copies of it) must decode exactly like the model itself."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ensemble import EnsembleModel  # noqa: E402
from train_bilstm import Seq2SeqBiLSTM  # noqa: E402
from transformer_model import Seq2SeqTransformer  # noqa: E402


def text(y):
    """Token ids up to <eos>."""
    out = []
    for row in y.tolist():
        out.append(row[:row.index(2)] if 2 in row else [t for t in row if t != 0])
    return out


def test_same_as_single_model():
    torch.manual_seed(0)
    models = [Seq2SeqBiLSTM(20, 15, 8, 8, 16, 2, 0.0), Seq2SeqTransformer(20, 15, 16, 2, 2, 2, 32, 0.0)]
    src, lens = torch.randint(4, 20, (5, 9)), torch.tensor([9, 7, 9, 4, 6])
    for i, n in enumerate(lens):
        src[i, n:] = 0
    for m in models:
        m.eval()
        for ens in (EnsembleModel([m]), EnsembleModel([m, m], [1, 3])):
            assert text(ens.greedy(src, lens, 12)) == text(m.greedy(src, lens, 12))
            assert text(ens.beam(src, lens, 12, k=3)) == text(m.beam(src, lens, 12, k=3))
    assert EnsembleModel(models).beam(src, lens, 12, k=3).size(0) == 5


def test_weights_geometric_mbr_run():
    torch.manual_seed(1)
    models = [Seq2SeqBiLSTM(20, 15, 8, 8, 16, 2, 0.0), Seq2SeqTransformer(20, 15, 16, 2, 2, 2, 32, 0.0)]
    src, lens = torch.randint(4, 20, (4, 7)), torch.tensor([7, 5, 7, 3])
    for i, n in enumerate(lens):
        src[i, n:] = 0
    for m in models:
        m.eval()
    one = models[0]
    # geometric average of one model = the model itself
    assert text(EnsembleModel([one], avg="geometric").beam(src, lens, 10, k=3)) == text(one.beam(src, lens, 10, k=3))
    for kw in ({"weights": [2, 1]}, {"avg": "geometric"}, {"mbr": True}):
        assert EnsembleModel(models, **kw).beam(src, lens, 10, k=4).size(0) == 4
