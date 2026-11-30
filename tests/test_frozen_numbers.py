"""Numerical regression: the numbers of the paper, recomputed from the frozen inputs, against docs/acceptance_targets.csv.

The targets are read from the file; no value of the paper is written into the code that computes."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduce_core", ROOT / "reproduce_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
TARGETS = pd.read_csv(ROOT / "docs" / "acceptance_targets.csv", dtype=str, keep_default_na=False)


def _check(found: dict, prefix: str):
    rows = TARGETS[TARGETS.key.str.startswith(prefix)]
    assert len(rows), prefix
    for r in rows.itertuples():
        assert r.key in found, r.key
        assert core._agree(found[r.key], r.paper_value, r.decimals), (r.key, found[r.key], r.paper_value)


@pytest.mark.parametrize("step, prefix", [("fig1", "fig1."), ("tableS6", "tableS6."), ("fig2", "fig2."), ("fig4", "fig4"), ("fig5", "fig5b."), ("table2", "table2."),
                                          ("table2", "tableS4."), ("tableS2", "tableS2.")])
def test_numbers_from_frozen_tables(step, prefix, tmp_path):
    _check(core.STEPS[step](tmp_path), prefix)


def test_fig3_refit_from_binned_counts_equals_the_frozen_export(tmp_path):
    found = core.fig3(tmp_path)
    assert found["fig3.refit_equals_frozen_export"] == "yes"
    _check(found, "fig3.")


def test_fig4_margins_and_pairs_are_rebuilt_exactly(tmp_path):
    found = core.fig4(tmp_path)
    assert found["fig4.margins_equal_frozen"] == "yes" and found["fig4.pairs_equal_frozen"] == "yes"
    assert found["fig4.background_version_width_combinations"] == 564


def test_table2_attribution_recomputed_from_binned_counts(tmp_path):
    found = core.table2(tmp_path, recompute=True)
    assert found["table2.recomputed_equals_frozen"] == "yes"


def test_peak_accounting_identity_holds_for_every_well_and_assignment():
    t = pd.read_csv(ROOT / "results" / "frozen" / "paper" / "window_counts.csv").query("band == 'all'")
    assert (t.peaks_total == t.windows - t.zero + t.extra + t.outside_total).all()


def test_tables_shared_by_several_figures_are_the_same_file():
    """The plotting inputs of the main figures that are also census tables exist once, under their analysis round."""
    paper = {f.name for f in (ROOT / "results" / "frozen" / "paper").iterdir()}
    for rnd in ("round9", "round10"):
        assert not paper & {f.name for f in (ROOT / "results" / "frozen" / rnd).iterdir()}


def test_binned_fixture_matches_the_census_row_of_the_same_well():
    """data/derived/fig3_a4_counts.npz is the well that the census table lists as 18|A4 (same seed, same counts)."""
    z = np.load(ROOT / "data" / "derived" / "fig3_a4_counts.npz")
    assert str(z["unit"]) == "18|A4" and z["a"].shape == z["b"].shape == (6, 89999) and float(z["bin_s"]) == 0.01
    k = pd.read_csv(ROOT / "results" / "frozen" / "round10" / "k_calibration_r10.csv")
    row = k[(k.unit == "18|A4") & (k.sigma_ms == 20)].sort_values("swap")
    t = pd.read_csv(ROOT / "results" / "frozen" / "round9" / "k_calibration.csv")
    assert len(row) == 2 and len(t[(t.unit == "18|A4") & (t.sigma_ms == 20)]) == 2
    np.testing.assert_allclose(row["O late"], np.load(ROOT / "results" / "frozen" / "paper" / "fig3_method.npz")["observed"])
