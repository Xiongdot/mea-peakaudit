"""Round 9, part 2: order of the electrodes at a wave, and the trough between two waves (src/netresp/secondwave.py)."""
import numpy as np

from netresp import bench, peaknull as pn, secondwave as sw, waves as wv


def test_order_is_found_when_electrodes_fire_in_a_fixed_sequence_and_not_otherwise():
    rng = np.random.default_rng(0)
    seq = np.arange(10) * 0.004                                     # 4 ms from one electrode to the next
    ordered = seq[None, :] + rng.normal(0, 0.003, (60, 10))
    rho, null, spread, k = sw._order(ordered, rng, perms=199)
    assert rho > 0.8 and rho > null and k == 10 and 5 < spread < 20
    random = rng.normal(0, 0.01, (60, 10))
    assert sw._order(random, rng, perms=199)[0] < 0.6
    sparse = np.full((60, 10), np.nan)
    assert np.isnan(sw._order(sparse, rng, perms=9)[0])


def test_second_wave_reads_the_sequence_from_spike_trains():
    rng = np.random.default_rng(1)
    n_el, starts = 10, np.arange(5.0, 395.0, 5.0)
    trains = []
    for j in range(n_el):
        t = [s + 0.003 * j + rng.normal(0, 0.002, 12) for s in starts]                  # main wave, electrode j fires 3 ms after j - 1
        t += [s + 0.40 + rng.normal(0, 0.02, 6) for s in starts]                         # late wave 400 ms later, no order
        trains.append(np.sort(np.concatenate(t)))
    c = np.array([np.bincount(np.floor(tr / 0.01).astype(int), minlength=40_000)[:40_000] for tr in trains])
    ev = np.column_stack([(starts * 100).astype(int) - 3, (starts * 100).astype(int) + 60])
    out = sw.second_wave(c, trains, ev, rng)
    assert out["events"] >= 70 and out["share with a late rise"] > 0.9
    assert out["order, main peak"] > 0.8 and out["order, main peak"] > out["order, main peak: shuffled 95 %"]
    assert out["order, late peak"] < 0.6
    assert out["mean late pattern vs mean main pattern"] > 0.9       # the same electrodes carry both waves


def test_trough_between_shared_waves_is_seen_by_the_other_electrodes_and_not_on_a_plateau():
    det = pn.Detector()
    got = {}
    for name, par in (("waves", {"inner": 4, "inner_gap_s": 0.4}), ("plateau", {"plateau_s": 1.5})):
        rng = np.random.default_rng(2)
        rec, _ = bench.synth_well(rng, **par)
        a, b = wv.halves(wv.active(rec))
        ca, cb = wv.binned(rec, a, 0.01), wv.binned(rec, b, 0.01)
        ev = pn.outer_events(ca.astype(float))
        got[name] = sw.trough_silence(pn.Native(ca, ev), pn.Native(cb, ev), 2, rng, det, sims=20)
    w, p = got["waves"], got["plateau"]
    assert w["troughs"] >= 10 and w["silent share at troughs"] - w["silent share at troughs, other event"] > 0.1
    assert p["troughs"] >= 10 and abs(p["silent share at troughs"] - p["silent share at troughs, other event"]) < 0.08


def test_native_self_check_is_near_one_on_synthetic_wells_and_leaves_the_other_numbers_alone():
    rec, _ = bench.synth_well(np.random.default_rng(3), plateau_s=1.5)
    a, b = wv.halves(wv.active(rec))
    ca, cb = wv.binned(rec, a, 0.01), wv.binned(rec, b, 0.01)
    plain = pn.calibrate_half(ca, cb, np.random.default_rng(5), sigmas=(2,), sims=40, with_thinned=False)
    checked = pn.calibrate_half(ca, cb, np.random.default_rng(5), sigmas=(2,), sims=40, with_thinned=False, self_check=np.random.default_rng(6))
    assert plain[0]["E native late"] == checked[0]["E native late"] and plain[0]["E late"] == checked[0]["E late"]
    ratio = checked[0]["native self-check O late"] / checked[0]["native self-check E late"]
    assert 0.85 < ratio < 1.15
