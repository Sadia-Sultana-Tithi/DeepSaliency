"""Sanity checks for the saliency metrics: perfect > random > inverted predictions.

Run with:  python -m pytest tests/
"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saliency import metrics as M  # noqa: E402


def _toy():
    rng = np.random.default_rng(0)
    dens = np.zeros((64, 64)); dens[20:40, 20:40] = 1
    dens = gaussian_filter(dens, 4)
    fix = np.zeros((64, 64), bool); fix[rng.integers(22, 38, 30), rng.integers(22, 38, 30)] = True
    other = np.zeros((64, 64), bool); other[rng.integers(0, 64, 60), rng.integers(0, 64, 60)] = True
    return dens, fix, other, rng.random((64, 64))


def test_ordering():
    dens, fix, other, rand = _toy()
    for name, f in [("AUC_Judd", M.AUC_Judd), ("AUC_Borji", M.AUC_Borji), ("NSS", M.NSS)]:
        assert f(dens, fix) > f(rand, fix) > f(-dens, fix), name
    assert M.sAUC(dens, fix, other) > M.sAUC(-dens, fix, other)
    assert M.CC(dens, dens) > 0.999 and abs(M.CC(rand, dens)) < 0.1
    assert M.KLD(dens, dens) < 1e-6 < M.KLD(rand, dens)
    assert M.SIM(dens, dens) > 0.999 > M.SIM(rand, dens)


def test_chance_levels():
    dens, fix, _, rand = _toy()
    assert 0.35 < M.AUC_Judd(rand, fix) < 0.65
    assert abs(M.InfoGain(dens, fix, dens)) < 1e-9          # no gain over itself
