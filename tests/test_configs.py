"""The parameter files in configs/ and the defaults in the code must say the same thing."""
import inspect
from pathlib import Path

import yaml

from netresp import calibrate, peaknull as pn, waves as wv

ROOT = Path(__file__).resolve().parents[1]
FIXED = yaml.safe_load((ROOT / "configs" / "primary_20ms.yaml").read_text(encoding="utf-8"))["fixed"]


def _default(fn, name):
    return inspect.signature(fn).parameters[name].default


def test_event_definition_matches_the_code():
    p = wv.WaveParams()
    assert FIXED["bin_ms"] == round(1000 * p.bin_s) and FIXED["event_window_ms"] == round(1000 * p.bin_s * p.win_bins)
    assert FIXED["event_on_fraction"] == p.on_frac and FIXED["event_on_min_electrodes"] == p.on_min and FIXED["event_off_fraction"] == p.off_frac
    assert FIXED["active_min_rate_hz"] == p.min_rate_hz == _default(wv.active, "min_rate")
    assert FIXED["merge_gap_s"] == p.outer_gap_s == _default(pn.outer_events, "gap_bins") * p.bin_s
    assert FIXED["event_lead_bins"] == _default(pn.outer_events, "lead")


def test_detector_and_statement_rules_match_the_code():
    d = pn.Detector()
    assert (FIXED["peak_height"], FIXED["peak_prominence"]) == (d.height, d.prominence)
    assert FIXED["peak_min_distance_ms"] == round(1000 * d.distance * d.bin_s) and FIXED["late_from_ms"] == round(1000 * pn.LATE * d.bin_s)
    assert FIXED["reference_draws"] == _default(pn.calibrate_half, "sims")
    assert FIXED["count_margin"] == _default(pn.statement, "margin") == _default(pn.calibrate_half, "margin")
    assert FIXED["min_peaks_scorable"] == _default(pn.statement, "e_min")
    assert FIXED["readout_margin"] == _default(pn.readout_label, "margin") and FIXED["readout_min_pairs"] == _default(pn.readout_label, "min_pairs")
    assert FIXED["template_share"] == _default(pn.readout_label, "share")
    assert FIXED["thinned_keep"] == _default(pn.thinned_reference, "q") and FIXED["thinned_repeats"] == _default(pn.thinned_reference, "reps")


def test_merge_gap_file_names_the_gaps_used_by_the_tool_and_by_table_s6():
    gaps = yaml.safe_load((ROOT / "configs" / "merge_0p5_1_2s.yaml").read_text(encoding="utf-8"))["merge_gaps_s"]
    assert gaps == [0.5, 1.0, 2.0]
    assert "(0.5, 1.0, 2.0)" in inspect.getsource(calibrate.starts)
    assert "(.5, 1., 2.)" in (ROOT / "analysis" / "replay_merge_gap.py").read_text(encoding="utf-8")


def test_config_file_sets_the_defaults_of_the_command_line():
    for name, sigma in (("primary_20ms.yaml", "20"), ("sensitivity_40ms.yaml", "40")):
        s = calibrate.settings_from(ROOT / "configs" / name)
        assert s == {"per_half": 8, "draws": 200, "seed": 1, "min_events": 10, "sigmas_ms": sigma}


def test_command_line_runs_with_a_config_file_and_lets_options_override_it(tmp_path):
    import numpy as np
    import pandas as pd

    from netresp import bench
    rec, _ = bench.synth_well(np.random.default_rng(8), inner=4, inner_gap_s=0.4)
    f = tmp_path / "spikes.csv"
    pd.DataFrame([(t, ch) for ch, tr in rec.trains.items() for t in tr], columns=["time_s", "channel"]).to_csv(f, index=False)
    args = [str(f), "--duration", str(rec.duration), "--config", str(ROOT / "configs" / "sensitivity_40ms.yaml"), "--draws", "30"]
    assert calibrate.main(args + ["--out", str(tmp_path / "a")]) == 0
    assert set(pd.read_csv(tmp_path / "a" / "calibration.csv").sigma_ms) == {40}
    assert calibrate.main(args + ["--sigmas-ms", "20", "--out", str(tmp_path / "b")]) == 0
    assert set(pd.read_csv(tmp_path / "b" / "calibration.csv").sigma_ms) == {20}
