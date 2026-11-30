"""Round 10: the matched challenge, the one-hump baseline and the label of the read-out, the band of the thinned
reference in the unit of the observation, the two-clock read-out."""
import numpy as np
import pandas as pd

from netresp import calibrate, challenge as ch, laterise as lr, peaknull as pn, waves as wv


def test_challenge_versions_are_matched_in_starts_and_spikes():
    n, starts = {}, {}
    for sc in ("R", "A", "B", "C", "N"):
        rec, truth = ch.challenge_well(3, sc, "poisson", minutes=8.0, density=2.0, depth=0.4)
        n[sc], starts[sc] = sum(len(v) for v in rec.trains.values()), truth["starts"]
    assert starts["A"] == starts["B"] == starts["C"] == starts["R"] and starts["N"] > 1.2 * starts["R"]
    assert abs(n["B"] / n["A"] - 1) < 0.03 and abs(n["C"] / n["A"] - 1) < 0.03 and n["A"] > 2 * n["R"]
    a = ch.challenge_well(3, "A", "regular", minutes=8.0)[0]
    b = ch.challenge_well(3, "A", "bursty", minutes=8.0)[0]
    na, nb = sum(len(v) for v in a.trains.values()), sum(len(v) for v in b.trains.values())
    assert abs(na / n["A"] - 1) < 0.05 and abs(nb / n["A"] - 1) < 0.08          # the same expected number of spikes whatever the statistics


def test_spike_train_statistics_differ_as_intended():
    fano = {}
    for kind in ch.TRAINS:
        rng = np.random.default_rng(1)
        x = ch._train(rng, np.full(200_000, 100.0), 0.001, kind)            # 200 s at 100 spikes per s
        c = np.bincount(np.floor(x / 0.05).astype(int), minlength=4000)[:4000]
        fano[kind] = c.var() / c.mean()
    assert 0.9 < fano["poisson"] < 1.1 and fano["regular"] < 0.45 and fano["bursty"] > 1.7


def test_readout_label_tells_a_template_from_an_event_specific_rise():
    assert pn.readout_label(0.02, 100, 0.01, 0.0, 0.05) == "no shared rise"
    assert pn.readout_label(0.60, 100, 0.58, 0.02, 0.06) == "stable template"
    assert pn.readout_label(0.60, 100, 0.03, 0.02, 0.06) == "event-specific"
    assert pn.readout_label(0.60, 9, 0.03, 0.02, 0.06) == "not scorable"
    assert pn.readout_label(0.12, 100, 0.0, 0.05, 0.06) == "no shared rise"   # above the band, but by less than the margin


def test_other_half_recognises_fixed_and_jittered_waves_and_not_a_plateau():
    out = {}
    for sc in ("A", "B", "C"):
        rec, _ = ch.challenge_well(4, sc, "poisson", minutes=8.0, density=2.0, depth=0.4)
        rows = ch.readings(rec, wv.active(rec), 4, sigmas=(2.0,), sims=60, with_native=False, with_thinned=False)
        out[sc] = ch.decide(rows, None, 20)
    assert out["A"]["other half"] == "no" and out["B"]["other half"] == "yes" and out["C"]["other half"] == "yes"
    assert out["B"]["label"] == "stable template" and out["C"]["label"] == "event-specific"
    assert out["B"]["same minus other"] == "no"                              # the reading of round 9 misses a wave that comes at the same latency every time


def test_band_of_the_mean_of_twenty_thinnings_is_narrower_than_that_of_single_draws():
    rec, _ = ch.challenge_well(6, "A", "poisson", minutes=8.0, density=4.0)
    a, _ = wv.halves(wv.active(rec))
    c = wv.binned(rec, a, 0.01).astype(float)
    ev = pn.outer_events(c)
    single = pn.thinned_reference(c.sum(0), ev, 1.0, 2.0, np.random.default_rng(1), sims=100)
    unit = pn.thinned_band(c.sum(0), ev, 1.0, 2.0, np.random.default_rng(2))
    assert unit["E thin late hi (unit)"] - unit["E thin late lo (unit)"] < single["E thin late hi"] - single["E thin late lo"]
    assert abs(unit["E thin late (unit)"] / single["E thin late"] - 1) < 0.15


def test_two_clocks_reads_a_second_wave_from_the_main_peak_and_not_from_a_slow_onset():
    rng = np.random.default_rng(0)
    n, starts = 40_000, np.arange(500, 39_000, 500)
    a, b = np.zeros((6, n)), np.zeros((6, n))
    for s in starts:
        for c in (a, b):
            c[:, s + 40:s + 46] += rng.poisson(3.0, (6, 6))                  # main peak 400 ms after the start (slow onset before it)
            c[:, s:s + 40] += rng.poisson(0.15, (6, 40))
            c[:, s + 78:s + 84] += rng.poisson(1.5, (6, 6))                  # second wave 380 ms after the main peak
    ev = np.column_stack([starts - 5, starts + 110])
    out = lr.two_clocks(a, b, ev, rng)
    main, start = out["main peak"], out["start"]
    assert main["rise on B, all events"] > main["one hump hi"] and main["rise / first peak"] > 0.2
    assert start["rise on B, all events"] > 2.0                               # the start clock catches the main peak itself ...
    assert abs(start["rise on B, all events"] - start["rise on B, one hump"]) < 0.35 * start["rise on B, all events"]   # ... and the one-hump baseline says so


def test_statements_of_two_halves_are_both_shown_when_they_differ():
    assert calibrate.agreed(pd.Series(["more", "more"])) == "more"
    assert calibrate.agreed(pd.Series(["more", "as expected"])) == "halves disagree (more / as expected)"
