#!/usr/bin/env python
"""Recompute the key numbers of the paper from the frozen inputs of this repository.

    python reproduce_core.py fig3      refit the DIV18 A4 example from its binned counts (single-rise reference,
                                       held-out contrast, both electrode assignments) and compare with the frozen export
    python reproduce_core.py fig4      rebuild the held-out margins and calls from the frozen assignment scores, the
                                       summary of the recorded backgrounds (Fig. 4b) and the paired decisions (Fig. 4c)
    python reproduce_core.py fig1      same-well ratios of the hPSC wells (Results A)
    python reproduce_core.py tableS6   the same ratios for merge gaps of 0.5, 1 and 2 s
    python reproduce_core.py fig2      thinning control and the roughness of the raw counts
    python reproduce_core.py fig5      operating range on recorded backgrounds, 20 against 40 ms
    python reproduce_core.py table2    peaks of a published population-peak rule attributed to event windows: Table II and
                                       Supplementary Table S4 (--recompute runs the attribution again from binned counts)
    python reproduce_core.py tableS2   positive calls of every reading in the matched challenge (Supplementary Table S2)
    python reproduce_core.py check     all of the above, compared with docs/acceptance_targets.csv
    python reproduce_core.py compare   differences between results/work (recomputed) and results/frozen

Outputs go to ./reproduced (or --out). Nothing here reads raw recordings; REPRODUCE.md lists the commands that do.
The values of the paper are kept in docs/acceptance_targets.csv and are used only by `check`.
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FROZEN, DERIVED = ROOT / "results" / "frozen", ROOT / "data" / "derived"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures"))
PRIMARY = "round 9 (12 evenly spaced)"      # label, in the frozen table, of the twelve electrodes used for the paired wells


def _frac(mask) -> str:
    mask = np.asarray(mask, bool)
    return f"{int(mask.sum())}/{mask.size}"


# ------------------------------------------------------------------------------------------------ Fig. 1, Table S6
def fig1(out: Path) -> dict:
    t = pd.read_csv(FROZEN / "round10" / "v_paired_robust.csv")
    t["starts"] = t["starts post"] / t["starts pre"]
    t["peaks"] = t["O 20 ms post"] / t["O 20 ms pre"]
    t["expected"] = t["E 20 ms post"] / t["E 20 ms pre"]
    main = t[t.choice == PRIMARY][["group", "unit", "starts", "peaks", "expected"]]
    main.to_csv(out / "fig1_paired_wells.csv", index=False)
    alt = t[t.choice.str.startswith("random")]
    rev = alt.assign(reversal=(alt.starts < 1) & (alt.peaks > 1)).groupby(["group", "unit"]).reversal.agg(["sum", "size"])
    rev.to_csv(out / "fig1_alternative_electrode_choices.csv")
    med = main.groupby("group")[["starts", "peaks", "expected"]].median()
    print(main.round(3).to_string(index=False))
    print(med.round(3).to_string())
    g = main[main.group == "gabazine"]
    return {"fig1.gabazine.starts_median": med.loc["gabazine", "starts"], "fig1.gabazine.peaks_median": med.loc["gabazine", "peaks"],
            "fig1.gabazine.expected_median": med.loc["gabazine", "expected"], "fig1.gabazine.wells_reversed": _frac((g.starts < 1) & (g.peaks > 1)),
            "fig1.gabazine.alternative_choices_reversed": _frac(alt[alt.group == "gabazine"].eval("starts < 1 and peaks > 1"))}


def table_s6(out: Path) -> dict:
    t = pd.read_csv(FROZEN / "paper" / "paired_merge_gap.csv")
    t.to_csv(out / "tableS6_merge_gap.csv", index=False)
    print(t[["well", "merge_s", "starts_ratio", "peaks_ratio"]].round(3).to_string(index=False))
    num = {}
    for _, r in t.iterrows():
        tag = f"tableS6.{r.well}.{r.merge_s:g}s"
        num[tag + ".starts"], num[tag + ".peaks"] = r.starts_ratio, r.peaks_ratio
    for gap, d in t.groupby("merge_s"):
        num[f"tableS6.wells_reversed.{gap:g}s"] = _frac((d.starts_ratio < 1) & (d.peaks_ratio > 1))
    return num


# ------------------------------------------------------------------------------------------------ Fig. 2
def _within_strata(t: pd.DataFrame, predict_from: int) -> float:
    """Rank correlation, within plate and treatment, between the roughness of one half of the time and the change of the
    late peak count on random deletion in the other half."""
    keys = ["plate", "unit", "group"]
    d = t[t.time == predict_from][keys + ["rough"]].merge(t[t.time == 1 - predict_from][keys + ["fold", "O"]], on=keys)
    d = d[np.isfinite(d.rough) & np.isfinite(d.fold) & (d.O >= 5) & (d.fold > 0)]
    rk = d.groupby(["plate", "group"])[["rough", "fold"]].rank(pct=True)
    rk = rk - rk.groupby([d.plate, d.group]).transform("mean")
    return float(np.corrcoef(rk.rough, rk.fold)[0, 1])


def fig2(out: Path) -> dict:
    t = pd.read_csv(FROZEN / "round9" / "t_thinning_wells.csv").query("q == 0.5 and sigma_ms == 20")
    med = t.groupby("group")[["full", "scaled", "random"]].median()
    med.to_csv(out / "fig2_thinning_medians.csv")
    print(med.round(1).to_string())
    c = pd.read_csv(FROZEN / "round10" / "v_crosstime.csv")
    r = [_within_strata(c, 0), _within_strata(c, 1)]
    print(f"roughness of one half against the effect of deletion in the other half, within plate and treatment: {r[0]:.2f}, {r[1]:.2f}")
    k = t[t.group == "DIV17 control"]
    return {"fig2.div17_control.median_all_spikes": med.loc["DIV17 control", "full"], "fig2.div17_control.median_scaled_half": med.loc["DIV17 control", "scaled"],
            "fig2.div17_control.median_random_half": med.loc["DIV17 control", "random"], "fig2.random_above_scaled": _frac(t.random > t.scaled),
            "fig2.div17_control.random_above_all": _frac(k.random > k.full), "fig2.roughness_rank_r.first_to_second": r[0], "fig2.roughness_rank_r.second_to_first": r[1]}


# ------------------------------------------------------------------------------------------------ Fig. 3
def fig3(out: Path) -> dict:
    from netresp import peaknull as pn
    with np.load(DERIVED / "fig3_a4_counts.npz") as raw, np.load(FROZEN / "paper" / "fig3_method.npz") as target:
        seed = int(raw["seed"])
        rng = np.random.default_rng(seed)
        detector = pn.Detector()
        rows = []
        for swap, (locating, heldout) in enumerate(((raw["a"], raw["b"]), (raw["b"], raw["a"]))):
            rows_all = pn.calibrate_half(locating, heldout, rng, pn.SIGMAS, detector, 200,
                                         self_check=np.random.default_rng([seed, swap, 1]), extra_rng=np.random.default_rng([seed, swap, 2]))
            row = next(item for item in rows_all if item["sigma_ms"] == 20)
            row["assignment"] = "A to B" if swap == 0 else "B to A"
            rows.append(row)
            events = pn.outer_events(np.asarray(locating, float))
            if len(events) >= 10:
                # the census run drew these numbers before the roles were exchanged; drawn here to keep the same sequence
                pn.rule_steps(pn.Native(locating, events), 4, rng, detector, 50)
        table = pd.DataFrame(rows)
        frozen = {"O late": target["observed"], "E late": target["count_hists"].mean(axis=1), "E late lo": np.quantile(target["count_hists"], .025, axis=1),
                  "E late hi": np.quantile(target["count_hists"], .975, axis=1), "readout contrast": target["contrast"], "readout hump": target["nulls"].mean(axis=1),
                  "readout hump hi": np.quantile(target["nulls"], .975, axis=1), "readout pairs": target["pairs"]}
        worst = max(float(np.max(np.abs(table[c].to_numpy(float) - np.asarray(v, float)))) for c, v in frozen.items())
    table.to_csv(out / "fig3_a4_refit.csv", index=False)
    print(table[["assignment", "events", "O late", "E late", "E late lo", "E late hi", "one hump: late", "readout contrast", "readout hump", "readout hump hi", "readout pairs", "readout label"]].round(3).to_string(index=False))
    print(f"largest absolute difference from the frozen export of the figure: {worst:.3g}")
    num = {"fig3.refit_equals_frozen_export": "yes" if worst < 1e-7 else f"no (largest difference {worst:.3g})"}
    for tag, r in zip(("A_to_B", "B_to_A"), rows):
        num.update({f"fig3.{tag}.observed_late_peaks": r["O late"], f"fig3.{tag}.expected_late_peaks": r["E late"], f"fig3.{tag}.heldout_contrast": r["readout contrast"]})
    return num


# ------------------------------------------------------------------------------------------------ Fig. 4
def fig4(out: Path) -> dict:
    from figure4_decisions import recorded_margins, synthetic_transitions
    keys = ["background", "well", "version", "depth", "sigma_ms"]
    scores = pd.read_csv(FROZEN / "paper" / "fig4b_reference_by_assignment.csv")
    assert scores.groupby(keys)["half"].nunique().eq(2).all()
    scores["margin"] = (scores["readout contrast"] - np.maximum(scores["readout hump hi"], scores["readout hump"] + .10)).where(scores["scorable"])
    replay = scores.groupby(keys).agg(margin_check=("margin", "min"), scorable=("scorable", "all")).reset_index()
    replay["margin_check"] = replay["margin_check"].where(replay["scorable"])
    replay["call_check"] = np.where(~replay.scorable, "abstain", np.where(replay.margin_check.gt(0), "yes", "no"))
    target = pd.read_csv(FROZEN / "paper" / "heldout_margins.csv").merge(replay, on=keys, validate="one_to_one")
    same_calls = bool(len(target) == len(replay) and target.call.eq(target.call_check).all())
    same_margins = bool(np.allclose(target.margin, target.margin_check, atol=1e-10, equal_nan=True))
    results = pd.read_csv(FROZEN / "round10" / "d_challenge_real.csv")
    rows = recorded_margins().query("sigma_ms == 20").merge(results[keys + ["peaks per min", "one hump"]], on=keys, validate="one_to_one")
    summary = rows.groupby("depth").agg(versions=("call", "size"), peak_rate_positive=("peaks per min", lambda s: s.eq("yes").sum()),
                                        count_excess_positive=("one hump", lambda s: s.eq("yes").sum()), heldout_positive=("call", lambda s: s.eq("yes").sum()),
                                        heldout_abstention=("call", lambda s: s.eq("abstain").sum()))
    summary.to_csv(out / "fig4b_summary.csv")
    plateau, shallow, deep = synthetic_transitions()
    (out / "fig4c_transitions.json").write_text(json.dumps({"rows": ["peak rate correct", "peak rate wrong"], "columns": ["held-out correct", "held-out wrong", "held-out abstain"],
                                                            "plateau": plateau.tolist(), "shallow": shallow.tolist(), "deep": deep.tolist()}, indent=2) + "\n", encoding="utf-8")
    total = plateau + shallow + deep
    syn = pd.read_csv(FROZEN / "round10" / "d_challenge_synthetic.csv").query("sigma_ms == 20")
    syn = syn[syn.version.isin(["A", "B", "C"]) & syn.depth.isin([0, .2, .4])]
    pairs = pd.DataFrame({"spike_train_statistic": syn.background, "well": syn.well, "version": syn.version, "depth": syn.depth, "truth": syn.truth, "peaks per min": syn["peaks per min"],
                          "other half": syn["other half"], "peak_rate_result": np.where(syn["peaks per min"].eq(syn.truth), "Correct", "Wrong"),
                          "heldout_result": np.where(syn["other half"].eq("abstain"), "Abstain", np.where(syn["other half"].eq(syn.truth), "Correct", "Wrong"))})
    pairs.to_csv(out / "fig4c_synthetic_pairs.csv", index=False)
    frozen_pairs = pd.read_csv(FROZEN / "paper" / "fig4c_synthetic_pairs.csv")
    k = ["spike_train_statistic", "well", "version", "depth"]
    same_pairs = bool(pairs.sort_values(k).reset_index(drop=True).astype(str).equals(frozen_pairs.sort_values(k).reset_index(drop=True).astype(str)))
    print(summary.to_string())
    print("paired synthetic decisions (rows: peak rate correct / wrong; columns: held-out correct / wrong / abstain)")
    for name, m in (("plateau", plateau), ("shallow", shallow), ("deep", deep)):
        print(f"  {name:8s} {m.tolist()}")
    print(f"margins recomputed from the assignment scores equal the frozen table: {same_margins}; calls equal: {same_calls}; paired table equals the frozen one: {same_pairs}")
    deepr = summary.loc[0.4]
    return {"fig4.margins_equal_frozen": "yes" if (same_margins and same_calls) else "no", "fig4.pairs_equal_frozen": "yes" if same_pairs else "no", "fig4.background_version_width_combinations": len(target),
            "fig4b.deep.versions": int(deepr.versions), "fig4b.deep.count_excess_positive": f"{int(deepr.count_excess_positive)}/{int(deepr.versions)}",
            "fig4b.deep.heldout_positive": f"{int(deepr.heldout_positive)}/{int(deepr.versions)}", "fig4b.deep.heldout_abstention": f"{int(deepr.heldout_abstention)}/{int(deepr.versions)}",
            "fig4b.plateau.peak_rate_positive": f"{int(summary.loc[0.0].peak_rate_positive)}/{int(summary.loc[0.0].versions)}",
            "fig4b.plateau.heldout_positive": f"{int(summary.loc[0.0].heldout_positive)}/{int(summary.loc[0.0].versions)}",
            "fig4c.versions": int(total.sum()), "fig4c.peak_rate.correct": int(total[0].sum()), "fig4c.peak_rate.wrong": int(total[1].sum()),
            "fig4c.heldout.correct": int(total[:, 0].sum()), "fig4c.heldout.wrong": int(total[:, 1].sum()), "fig4c.heldout.abstain": int(total[:, 2].sum()),
            "fig4c.plateau_errors.corrected": int(plateau[1, 0]), "fig4c.plateau_errors.abstained": int(plateau[1, 2]), "fig4c.shallow_errors.abstained": int(shallow[1, 2])}


# ------------------------------------------------------------------------------------------------ Fig. 5
def fig5(out: Path) -> dict:
    r = pd.read_csv(FROZEN / "round10" / "d_challenge_real.csv")
    quiet = r[(r.sigma_ms == 20) & (r.version == "untouched") & (r["other half"] != "yes")][["background", "well"]]     # no held-out positive before anything is written
    d = r[r.version != "untouched"].merge(quiet, on=["background", "well"])
    rows = []
    for sg, x in d.groupby("sigma_ms"):
        hpsc = x[x.background.str.contains("hPSC")]
        rows.append({"sigma_ms": sg, "backgrounds": int(x[x.version == "A"].shape[0]), "plateau positive": _frac(x[x.version == "A"]["other half"] == "yes"),
                     "shallow waves positive, hPSC": _frac(hpsc[hpsc.depth == 0.2]["other half"] == "yes"), "shallow waves positive, all": _frac(x[x.depth == 0.2]["other half"] == "yes"),
                     "deep waves positive, all": _frac(x[x.depth == 0.4]["other half"] == "yes")})
    table = pd.DataFrame(rows).set_index("sigma_ms")
    table.to_csv(out / "fig5_operating_range.csv")
    print(table.to_string())
    return {"fig5b.hpsc_shallow_positive.20ms": table.loc[20, "shallow waves positive, hPSC"], "fig5b.hpsc_shallow_positive.40ms": table.loc[40, "shallow waves positive, hPSC"],
            "fig5b.plateau_positive.20ms": table.loc[20, "plateau positive"], "fig5b.plateau_positive.40ms": table.loc[40, "plateau positive"]}


# ------------------------------------------------------------------------------------------------ Table II
def table2(out: Path, recompute: bool = False) -> dict:
    frozen = pd.read_csv(FROZEN / "paper" / "window_counts.csv")
    num = {}
    if recompute:
        script = ROOT / "analysis" / "table2_peak_attribution" / "assignment.py"
        if str(script.parent) not in sys.path:
            sys.path.insert(0, str(script.parent))                 # the script imports its neighbour event_windows.py
        runpy.run_path(str(script), run_name="__main__")
        again = pd.read_csv(ROOT / "results" / "work" / "paper" / "window_counts.csv")
        num["table2.recomputed_equals_frozen"] = "yes" if again.equals(frozen) else "no"
        print("attribution recomputed from data/derived: equal to the frozen table:", num["table2.recomputed_equals_frozen"])
    t = frozen[frozen.pad_ms == 0]
    # Table II: per well the mean of the two electrode assignments, then the median over the wells of a condition
    per_well = t[t.band == "all"].groupby(["sd_ms", "condition", "well"])[["windows", "peaks_total", "extra"]].mean().groupby(level=[0, 1]).median()
    # Table S4 and the last line of Table II: windows of both assignments pooled, by duration band
    strata = t[t.band != "all"].groupby(["sd_ms", "band", "condition"])[["zero", "multi", "windows"]].sum()
    per_well.to_csv(out / "table2_medians_per_well.csv")
    strata.to_csv(out / "tableS4_windows_by_duration.csv")
    print("Table II, medians over wells of the mean of the two electrode assignments")
    print(per_well.to_string())
    print("Table S4, windows of both assignments pooled (zero = no peak, multi = two or more peaks)")
    print(strata.to_string())
    for sd in (100, 20):
        for cond in ("control", "BIC"):
            tag = f"table2.sd{sd}ms.{cond}"
            num[f"{tag}.multipeak_windows_1_to_2s"] = f"{int(strata.loc[(sd, '1to2', cond), 'multi'])}/{int(strata.loc[(sd, '1to2', cond), 'windows'])}"
            num[f"{tag}.median_peaks"] = per_well.loc[(sd, cond), "peaks_total"]
            num[f"{tag}.median_peaks_after_the_first"] = per_well.loc[(sd, cond), "extra"]
            num[f"table2.{cond}.median_windows"] = per_well.loc[(sd, cond), "windows"]
            for band in ("lt1", "1to2", "ge2"):
                r = strata.loc[(sd, band, cond)]
                num[f"tableS4.sd{sd}ms.{band}.{cond}"] = f"{int(r.zero)} {int(r.multi)} {int(r.windows)}"
    return num


# ------------------------------------------------------------------------------------------------ Table S2
READINGS = (("peaks per minute", "peaks per min"), ("peaks per event", "peaks per event"), ("peaks per second of event", "peaks per active s"),
            ("count above one rise and fall", "one hump"), ("count above thinned reference", "thinned"), ("count above native surrogates", "native"),
            ("held-out, same vs. matched event", "same minus other"), ("held-out vs. single-rise reference", "other half"),
            ("count excess and held-out", "one hump + other half"))


def table_s2(out: Path) -> dict:
    """Positive calls of every reading in the matched challenge: synthetic wells at 20 and 40 ms, and the recorded
    backgrounds without a held-out positive before anything was written (20 ms)."""
    syn = pd.read_csv(FROZEN / "round10" / "d_challenge_synthetic.csv")
    real = pd.read_csv(FROZEN / "round10" / "d_challenge_real.csv")
    quiet = real[(real.sigma_ms == 20) & (real.version == "untouched") & (real["other half"] != "yes")][["background", "well"]]
    real = real.merge(quiet, on=["background", "well"])
    columns = [("synthetic", 20, syn), ("synthetic", 40, syn), ("real", 20, real)]
    rows, num = [], {}
    for label, col in READINGS:
        row = {"reading": label}
        for name, sg, d in columns:
            d = d[d.sigma_ms == sg]
            for part, sel in (("plateau", (d.version == "A")), ("waves 0.2", d.version.isin(["B", "C"]) & (d.depth == 0.2)), ("waves 0.4", d.version.isin(["B", "C"]) & (d.depth == 0.4))):
                v = d.loc[sel, col]
                row[f"{name} {sg} ms, {part}"] = cell = _frac(v == "yes")
                num[f"tableS2.{col}.{name}.{sg}ms.{part.replace(' ', '')}"] = cell
        rows.append(row)
    table = pd.DataFrame(rows).set_index("reading")
    table.to_csv(out / "tableS2_matched_challenge.csv")
    print(table.to_string())
    return num


# ------------------------------------------------------------------------------------------------ check, compare
STEPS = {"fig1": fig1, "tableS6": table_s6, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "table2": table2, "tableS2": table_s2}


def _agree(found, target: str, decimals: str) -> bool:
    if decimals == "" or pd.isna(decimals):
        return str(found) == str(target)
    return round(float(found), int(decimals)) == round(float(target), int(decimals))


def check(out: Path) -> int:
    found = {}
    for name, fn in STEPS.items():
        print(f"\n===== {name}")
        found.update(fn(out))
    targets = pd.read_csv(ROOT / "docs" / "acceptance_targets.csv", dtype=str, keep_default_na=False)
    targets["found"] = [found.get(k, "not computed") for k in targets.key]
    targets["agrees"] = [k in found and _agree(found[k], v, d) for k, v, d in zip(targets.key, targets.paper_value, targets.decimals)]
    targets.to_csv(out / "acceptance_report.csv", index=False)
    print("\n===== comparison with the values of the paper (docs/acceptance_targets.csv)")
    print(targets[["paper_location", "key", "paper_value", "found", "agrees"]].to_string(index=False))
    print(f"\n{int(targets.agrees.sum())} of {len(targets)} values agree; report written to {out / 'acceptance_report.csv'}")
    return 0 if targets.agrees.all() else 1


def _content(f: Path, g: Path) -> str:
    """'same content' when two files hold the same numbers and text, else a description of the difference."""
    if f.suffix == ".npz":
        with np.load(f) as a, np.load(g) as b:
            if set(a.files) != set(b.files) or any(a[k].shape != b[k].shape for k in a.files):
                return "arrays or shapes differ"
            numeric = [k for k in a.files if a[k].dtype.kind in "iufb"]
            diff = max((float(np.nanmax(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in numeric if a[k].size), default=0.0)
            other = all(np.array_equal(a[k], b[k]) for k in a.files if k not in numeric)
            return "same content" if (diff == 0.0 and other) else f"largest numeric difference {diff:.3g}; other arrays {'equal' if other else 'differ'}"
    if f.suffix == ".csv":
        a, b = pd.read_csv(f), pd.read_csv(g)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            return f"shape {a.shape} -> {b.shape}"
        na, nb = a.select_dtypes("number"), b.select_dtypes("number")
        other = a.drop(columns=na.columns).astype(str).equals(b.drop(columns=nb.columns).astype(str))
        x, y = na.to_numpy(float), nb.to_numpy(float)
        both = np.isfinite(x) & np.isfinite(y)
        diff = float(np.max(np.abs(x[both] - y[both]))) if both.any() else 0.0
        gaps = bool(np.array_equal(np.isfinite(x), np.isfinite(y)) and np.array_equal(x[~both], y[~both], equal_nan=True))
        if diff == 0.0 and gaps and other:
            return "same content"
        cells = int((np.abs(x - y)[both] > 0).sum())
        return f"{cells} of {x.size} numbers differ, largest difference {diff:.3g}; missing values in {'the same' if gaps else 'different'} cells; text columns {'equal' if other else 'differ'}"
    same = f.read_bytes().replace(b"\r\n", b"\n") == g.read_bytes().replace(b"\r\n", b"\n")
    return "same content" if same else "text differs (logs carry run times and progress lines)"


def compare(out: Path) -> int:
    """Every file of results/work against its frozen counterpart. Files that no script has rewritten are plain copies."""
    work = ROOT / "results" / "work"
    if not work.exists():
        print("results/work does not exist: nothing has been recomputed")
        return 0
    rows = []
    for f in sorted(FROZEN.rglob("*")):
        g = work / f.relative_to(FROZEN)
        if not f.is_file() or not g.exists():
            continue
        result = "identical bytes" if f.read_bytes() == g.read_bytes() else _content(f, g)
        rows.append({"file": f.relative_to(FROZEN).as_posix(), "result": result})
    table = pd.DataFrame(rows, columns=["file", "result"])
    table.to_csv(out / "work_against_frozen.csv", index=False)
    differ = table[~table.result.isin(["identical bytes", "same content"])]
    print(f"{len(table)} files compared: {int((table.result == 'identical bytes').sum())} identical bytes, {int((table.result == 'same content').sum())} same content, {len(differ)} different")
    if len(differ):
        print(differ[["file", "result"]].to_string(index=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=list(STEPS) + ["check", "compare"])
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--recompute", action="store_true", help="table2: run the attribution again from data/derived")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "check":
        return check(args.out)
    if args.what == "compare":
        return compare(args.out)
    numbers = STEPS[args.what](args.out, recompute=True) if (args.what == "table2" and args.recompute) else STEPS[args.what](args.out)
    (args.out / f"{args.what}_numbers.json").write_text(json.dumps({k: (v if isinstance(v, str) else float(v)) for k, v in numbers.items()}, indent=2) + "\n", encoding="utf-8")
    failed = [k for k, v in numbers.items() if "equals_frozen" in k or "equal_frozen" in k if v != "yes"]
    if failed:
        print(f"\nNOT REPRODUCED: {', '.join(failed)}. Model draws depend on the versions of numpy and scipy; the frozen export was\n"
              "made with the versions in requirements.txt (python -m pip install -r requirements.txt).")
        return 1
    print(f"\n{args.what}: reproduced; outputs in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
