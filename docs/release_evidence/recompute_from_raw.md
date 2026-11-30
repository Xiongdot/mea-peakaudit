# Recomputation from the public recordings (2026-11-30)

The scripts below were run on the raw public recordings (`data/SOURCES.md`) into `results/work/`, and every output
was compared with its counterpart in `results/frozen/` by `python reproduce_core.py compare`. Machine: Windows 11,
24 logical processors, Python 3.12 with the package versions of `requirements.txt`. Durations are wall-clock times
with other steps running at the same time.

| Step | Used in | Exit code | Minutes | Output | Compared with the frozen table |
|---|---|---|---|---|---|
| `analysis/replay_merge_gap.py` | Table S6 | 0 | 0.3 | `paper/paired_merge_gap.csv` | identical bytes |
| `analysis/152_r10_paired_robust.py run` | Fig. 1, Results A | 0 | 4.0 | `round10/v_paired_robust.csv` | identical bytes |
| `analysis/130_r9_thinning.py replicate` | Fig. 2 | 0 | 0.5 | `round9/t_thinning_wells.csv` | identical bytes |
| `analysis/151_r10_review_checks.py crosstime` | Fig. 2, Fig. 5 | 0 | 0.1 | `round10/v_crosstime.csv` | identical bytes |
| `analysis/154_r10_rerun_wells.py run` | Fig. 3, census | 0 | 18.4 | `round10/k_calibration_r10.csv` | identical bytes |
| `analysis/150_r10_challenge.py synthetic` | Fig. 4c, Table S2 | 0 | 11.1 | `round10/d_challenge_synthetic.csv` | identical bytes |
| `analysis/150_r10_challenge.py real` | Fig. 4b, Fig. 5, Table S2 | 0 | 21.0 | `round10/d_challenge_real.csv` | identical bytes |
| `analysis/export_heldout_margins.py 10` | Fig. 4b | 0 | 15.4 | `paper/fig4b_reference_by_assignment.csv` | identical bytes |
| | | | | `paper/heldout_margins.csv` | identical bytes |
| `analysis/155_r10_published_rule.py` | Supplement S5 | 0 | 3.2 | `round10/d_published_rule_challenge.csv` | identical bytes |
| | | | | `round10/d_published_rule_figshare.csv` | identical bytes |
| | | | | `round10/d_published_rule_hpsc.csv` | identical bytes |
| `analysis/export_final_panels.py thin method benchmark` | display panels of Figs. 2-4 | 0 | 1.1 | `paper/fig2_thinning.npz` | identical bytes |
| | | | | `paper/fig3_method.npz` | identical bytes |
| | | | | `paper/fig4_challenge.npz` | identical bytes |
| `analysis/export_display_traces.py` | display panels of Figs. 1, 2, S9 | 0 | 0.3 | `paper/hpsc_A8_display.npz` | identical bytes |
| | | | | `paper/mouse_A1_display.npz` | identical bytes |
| | | | | `paper/organoid_w12_display.npz` | identical bytes |
| `analysis/153_r10_trujillo_clocks.py run` | Fig. S9, Supplement S6 | 0 | 1.0 | `round10/x_trujillo_onelist_clocks.csv` | identical bytes |
| | | | | `round10/x_trujillo_onelist_tool.csv` | identical bytes |
| `analysis/151_r10_review_checks.py splits identity tampere` | Fig. S7 | 0 | 2.0 | `round10/v_splits.csv` | identical bytes |
| | | | | `round10/v_identity_wells.csv` | identical bytes |
| | | | | `round10/v_identity_hpsc.csv` | identical bytes |
| | | | | `round10/v_crosstime_tampere.csv` | identical bytes |
| `reproduce_core.py table2 --recompute` | Table II, Table S4 | 0 | 0.2 | `paper/window_counts.csv` | same content |

The three files of `data/derived/` were rebuilt by `python analysis/make_derived_inputs.py`:

```
fig3_a4_counts.npz: rebuilt from the raw file; arrays equal the copy in data/derived
div18_pooled_1ms.npz: rebuilt from the raw file; arrays equal the copy in data/derived
div18_channels_10ms.npz: rebuilt from the raw file; arrays equal the copy in data/derived
```

"identical bytes": the recomputed file equals the frozen file byte for byte. "same content": the same arrays or
numbers and text, stored differently (here: line ends, see `docs/EXCEPTIONS.md`, item 5).

One correction was made to the release while it was being checked: `analysis/151_r10_review_checks.py` had been
copied from a later state of the analysis project in which `crosstime` cut each recording in the middle instead of
into two halves of 450 s; the 450-s halves that produced the frozen table were restored, after which the table was
recomputed identically. Not rerun for this release: the scripts of earlier rounds behind Supplementary Figs. S1-S6
and Tables S3 and S5 (`analysis/127`-`142`), and `analysis/156`, `159`; their tables are included as frozen.
