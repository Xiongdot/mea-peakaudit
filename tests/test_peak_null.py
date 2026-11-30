"""Round 8, extension: how many peaks a peak detector reports where there is no wave (analysis/127)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pn():
    spec = importlib.util.spec_from_file_location("peak_null", ROOT / "analysis" / "127_r8_peak_null.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_smoothed_white_noise_has_the_rice_number_of_maxima(pn):
    rng = np.random.default_rng(0)
    sb = 4
    y = gaussian_filter1d(rng.normal(size=400_000), sb)
    per_bin = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])).size / y.size
    assert per_bin == pytest.approx(np.sqrt(1.5) / (2 * np.pi * sb), rel=0.03)
    assert y.std() == pytest.approx(1 / np.sqrt(2 * np.sqrt(np.pi) * sb), rel=0.02)


def test_drawn_counts_keep_the_mean_and_the_dispersion(pn):
    rng = np.random.default_rng(1)
    for phi in (0.5, 1.0, 2.5):
        x = pn.draw(rng, np.full(200_000, 3.0), phi)
        assert x.mean() == pytest.approx(3.0, rel=0.02) and x.var() / x.mean() == pytest.approx(phi, rel=0.05)
    assert pn.draw(rng, np.full(200_000, 0.2), 0.5).mean() == pytest.approx(0.2, rel=0.05)      # few trials: rounded at random, mean kept
    assert pn.draw(rng, np.zeros(50), 2.0).sum() == 0


def test_one_hump_has_a_single_mode_and_leaves_a_single_peak_alone(pn):
    two = np.concatenate([np.zeros(5), [2, 6, 9, 6, 2, 1, 1, 5, 8, 4, 1], np.zeros(5)]).astype(float)
    h = pn.one_hump(two)
    k = int(np.argmax(h))
    assert h.size == two.size and (np.diff(h[:k + 1]) >= 0).all() and (np.diff(h[k:]) <= 0).all()
    assert h.sum() == pytest.approx(two.sum(), rel=0.15)
    one = np.array([0, 1, 3, 7, 9, 6, 4, 2, 1, 0], float)
    assert np.allclose(pn.one_hump(one), one)


def test_a_plateau_without_any_wave_is_reported_as_several_peaks_and_fewer_with_a_wider_filter(pn):
    rng = np.random.default_rng(2)
    n = {}
    for sb in (2, 4, 8):
        x = np.zeros((200, 300))
        x[:, :150] = rng.poisson(4.0, (200, 150))                  # 1.5 s at 4 spikes per 10-ms bin, then silence
        n[sb] = pn.detect(x.ravel(), sb).size / 200
    assert 5.0 < n[2] < 8.0 and 1.5 < n[4] < 3.5 and n[8] < 1.5
    assert n[2] > n[4] > n[8]


def test_private_dispersion_ignores_a_wave_that_the_electrodes_share(pn):
    rng = np.random.default_rng(3)
    t = np.arange(40_000)
    use = np.ones(t.size, bool)
    flat = rng.poisson(1.0, (6, t.size)).astype(float)
    wave = rng.poisson(1.0 + 0.8 * np.sin(2 * np.pi * t / 40.0), (6, t.size)).astype(float)       # a shared wave every 400 ms
    for sb in (2, 4):
        assert pn.private_dispersion(flat, use, sb) == pytest.approx(1.0, abs=0.12)
        assert pn.private_dispersion(wave, use, sb) == pytest.approx(1.0, abs=0.15)
        own = sum(np.var(gaussian_filter1d(c, sb)) for c in wave) * 2 * np.sqrt(np.pi) * sb / wave.sum(0).mean()
        assert own > 1.5                                             # the variance of the electrodes themselves carries the wave
