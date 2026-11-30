"""Recompute start/peak rates for the four paired gabazine wells at three merge intervals."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="default: results/work/paper/paired_merge_gap.csv")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from netresp.config import project_path
    from netresp import calibrate, peaknull as pn, waves as wv
    from netresp.io import tampere

    detector = pn.Detector()
    sigma_bins = .020 / detector.bin_s
    pre = tampere.load_stage("tampere_hpsc", "baseline")
    post = tampere.load_stage("tampere_hpsc", "post")
    rows = []
    for well, baseline in sorted(pre.items()):
        if baseline.condition != "Gabazine":
            continue
        halves = wv.halves(calibrate.choose(baseline, 6))
        recordings = {stage: [wv.binned(recording, half, detector.bin_s) for half in halves]
                      for stage, recording in (("pre", baseline), ("post", post[well]))}
        for interval in (.5, 1., 2.):
            gap = round(interval / detector.bin_s)
            row = {"well": well, "merge_s": interval}
            for stage, channels in recordings.items():
                rates = []
                for counts in channels:
                    events = pn.outer_events(counts, gap_bins=gap)
                    assert len(events) >= 10, (well, stage, interval)
                    pooled = counts.sum(axis=0)
                    duration = (baseline if stage == "pre" else post[well]).duration
                    peaks = pn.observed(pooled, events, sigma_bins, detector).sum()
                    rates.append((len(events) / (counts.shape[1] * detector.bin_s / 60), peaks / (duration / 60)))
                row[f"starts_{stage}"], row[f"peaks_{stage}"] = np.mean(rates, axis=0)
            row["starts_ratio"] = row["starts_post"] / row["starts_pre"]
            row["peaks_ratio"] = row["peaks_post"] / row["peaks_pre"]
            rows.append(row)
    output = pd.DataFrame(rows)
    assert len(output) == 12
    frozen = pd.read_csv(project_path("results", "round10", "v_paired_robust.csv"))
    frozen = frozen.loc[frozen.group.eq("gabazine") & frozen.choice.str.startswith("round 9")].set_index("unit")
    baseline = output.loc[output.merge_s.eq(1)].set_index("well").loc[frozen.index]
    for method, name in (("starts", "starts"), ("peaks", "O 20 ms")):
        for stage in ("pre", "post"):
            np.testing.assert_allclose(baseline[f"{method}_{stage}"], frozen[f"{name} {stage}"], atol=1e-10)
    target = args.output or project_path("results", "paper") / "paired_merge_gap.csv"
    output.to_csv(target, index=False)
    print(output[["well", "merge_s", "starts_ratio", "peaks_ratio"]].to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()

