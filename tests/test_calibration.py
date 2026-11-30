"""The calibration module, the observation control and the command-line entry."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from netresp import bench, calibrate, laterise as lr, peaknull as pn, waves as wv

ROOT = Path(__file__).resolve().parents[1]


def _well(seed, **par):
    rng = np.random.default_rng(seed)
    rec, _ = bench.synth_well(rng, **par)
    a, b = wv.halves(wv.active(rec))
    return rec, wv.binned(rec, a, 0.01), wv.binned(rec, b, 0.01), rng


def test_matching_never_pairs_an_event_with_itself_and_uses_every_event_once():
    rng = np.random.default_rng(0)
    ev = np.column_stack([np.arange(40) * 500, np.arange(40) * 500 + rng.integers(50, 200, 40)])
    p = pn.match_events(ev, rng.uniform(100, 1000, 40), rng)
    assert sorted(p.tolist()) == list(range(40)) and (p != np.arange(40)).all()
    assert (p[:20] < 20).all() and (p[20:] >= 20).all()            # inside chronological blocks
    assert pn.match_events(ev[:3], np.ones(3), rng) is None


def test_native_real_layout_reproduces_the_counts_on_the_continuous_record():
    _, ca, _, _ = _well(1, plateau_s=1.5)
    ev = pn.outer_events(ca.astype(float))
    na = pn.Native(ca, ev)
    det = pn.Detector()
    assert na.count(na.real, 2, det)[0] == pytest.approx(pn.observed(ca.sum(0), ev, 2, det).sum(), abs=2)
    assert na.count(na.real, 2, det)[1] == pytest.approx(pn.observed(ca.sum(0), ev, 2, det, late_from=pn.LATE).sum(), abs=2)


def test_random_deletion_adds_variance_that_scaling_does_not():
    rng = np.random.default_rng(2)
    x = np.full(200_000, 8)                                         # a perfectly regular count
    kept = rng.binomial(x, 0.5)
    assert kept.mean() == pytest.approx(4.0, rel=0.01) and kept.var() == pytest.approx(0.5 * 0.5 * 8, rel=0.03)
    assert (0.5 * x).var() == 0
    ev = np.array([[1000, 199_000]])
    det = pn.Detector()
    rows = pn.thinning(x, ev, 2, rng, det, qs=(0.5,), reps=2)
    assert rows[1]["deterministic"] == 0 and rows[1]["random"] > 100     # no peak on a flat line; many after deletion


def test_a_plateau_is_as_expected_and_true_waves_are_more_than_one_hump():
    det = pn.Detector()
    for par, want in (({"plateau_s": 1.5}, "as expected"), ({"inner": 4, "inner_gap_s": 0.4}, "more")):
        _, ca, cb, rng = _well(3, **par)
        row = [r for r in pn.calibrate_half(ca, cb, rng, (4,), det, 60)][0]
        assert row["status"] == "ok" and row["one hump: late"] == want
        assert (row["native: late"] == "more") == (want == "more")
        if want == "more":
            assert row["readout contrast"] - row["readout other event"] > 0.3   # the other half sees the waves of this event


def test_statement_needs_both_the_interval_and_the_margin():
    ref = np.random.default_rng(4).normal(100, 2, 500)
    assert pn.statement(125, ref) == "more" and pn.statement(80, ref) == "fewer"
    assert pn.statement(106, ref) == "as expected"                  # outside the interval, inside the 10 % margin
    assert pn.statement(3, np.full(50, 2.0)) == "not scorable"


          # no interval of 1 ms or more: the R code stops


def test_late_rise_sees_a_second_wave_on_the_other_half_and_none_on_a_plateau():
    for par, big in (({"inner": 1, "inner_gap_s": 0.4}, True), ({"plateau_s": 0.8}, False)):
        _, ca, cb, rng = _well(7, **par)
        ev = pn.outer_events(ca.astype(float))
        out = lr.late_rise(ca, cb, ev, rng, sims=30)
        assert out["events read"] >= 10
        assert (out["late rise / first peak"] - out["other event"] > 0.1) == big


def test_single_entry_writes_the_three_lines(tmp_path):
    rec, _, _, _ = _well(8, inner=4, inner_gap_s=0.4)
    rows = [(t, ch) for ch, tr in rec.trains.items() for t in tr]
    f = tmp_path / "spikes.csv"
    pd.DataFrame(rows, columns=["time_s", "channel"]).to_csv(f, index=False)
    assert calibrate.main([str(f), "--duration", str(rec.duration), "--out", str(tmp_path / "out"), "--draws", "30", "--sigmas-ms", "40"]) == 0
    text = (tmp_path / "out" / "summary.txt").read_text(encoding="utf-8")
    assert "1 starts" in text and "2 peaks" in text and "3 others" in text and "-> more" in text
    assert (tmp_path / "out" / "calibration.csv").exists()
