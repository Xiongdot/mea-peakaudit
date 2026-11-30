# Reproducing the paper

All commands are run from the repository root with Python 3.12. Paths are relative to the root.

## 1. Environment

```
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate  on Linux and macOS
python -m pip install -r requirements.txt      # the versions the paper was computed with
python -m pip install -e .
```

`python -m pip install -e .` alone installs current versions of the same packages; with numpy 2.5.5, scipy 1.18.1,
pandas 3.1.1, scikit-learn 1.9.1 and matplotlib 3.11.2 the commands of section 2 give the same results
(`docs/release_evidence/`).

## 2. The reviewer path (inputs in the repository only, a few minutes)

```
python reproduce_core.py fig3          # Fig. 3: refit of DIV18 well A4 from its binned counts
python reproduce_core.py fig4          # Fig. 4: held-out margins, calls and decision tables from frozen scores
python reproduce_core.py check         # every key number of the paper against docs/acceptance_targets.csv
python -m netresp.calibrate --help
python -m pytest -q
sha256sum -c MANIFEST.sha256           # or: python tools/make_manifest.py --check
```

`check` writes `reproduced/acceptance_report.csv`: one row per number of the paper with the value found and whether
they agree. The values of the paper in `docs/acceptance_targets.csv` were taken from the text and from the LaTeX
tables of the manuscript; counts must agree exactly, other values to the number of decimals printed in the paper.

## 3. Figure by figure

"Frozen inputs" are files in `results/frozen/` and `data/derived/`. "From raw" means the public recordings of
`data/SOURCES.md`; those scripts write into `results/work/`, and `python reproduce_core.py compare` then lists every
difference from `results/frozen/`.

| Paper item | Numbers from frozen inputs | Drawing (frozen inputs) | Recomputation from raw recordings |
|---|---|---|---|
| Fig. 1, Results A (hPSC wells before and after gabazine) | `reproduce_core.py fig1` | `figures/make_main_figures.py` | `analysis/152_r10_paired_robust.py run`; display traces `analysis/export_display_traces.py` |
| Fig. 2 (thinning control, roughness across segments) | `reproduce_core.py fig2` | `figures/make_main_figures.py` | `analysis/130_r9_thinning.py replicate`, `analysis/151_r10_review_checks.py crosstime`; display traces `analysis/export_final_panels.py thin`, `analysis/export_display_traces.py` |
| Fig. 3 (single-rise reference and held-out timing in DIV18 A4) | `reproduce_core.py fig3` (fits the model again) | `figures/make_main_figures.py` | `analysis/make_derived_inputs.py` (binned counts), `analysis/154_r10_rerun_wells.py run` (all 113 recordings), `analysis/export_final_panels.py method` |
| Fig. 4 (matched challenge: recorded backgrounds and synthetic wells) | `reproduce_core.py fig4` | `figures/make_main_figures.py` | `analysis/150_r10_challenge.py synthetic real`, `analysis/export_heldout_margins.py`, `analysis/export_final_panels.py benchmark` |
| Fig. 5 (operating range, 20 against 40 ms; roughness) | `reproduce_core.py fig5` | `figures/make_main_figures.py` | as Fig. 4 and Fig. 2 |
| Table I (recording sources) | no numbers | manuscript | `data/SOURCES.md` |
| Table II (published population-peak rule) | `reproduce_core.py table2`; `--recompute` runs the attribution again from `data/derived/` | manuscript | `analysis/make_derived_inputs.py`, then `reproduce_core.py table2 --recompute`; the rule on the challenge: `analysis/155_r10_published_rule.py` |
| Supplementary Figs. S1-S6 | tables in `results/frozen/round8`, `round9` | `figures/supplementary_figures_S1_S6.py` | scripts 127-142 in `analysis/` (see the header of each); exceptions in `docs/EXCEPTIONS.md` |
| Supplementary Figs. S7, S8 | tables in `results/frozen/round10` | `figures/supplementary_figures_S7_S8.py` | scripts 150-159 in `analysis/` |
| Supplementary Fig. S9 (organoid well on two clocks) | `results/frozen/round10/x_trujillo_onelist_clocks.csv` | `figures/make_main_figures.py` | `analysis/153_r10_trujillo_clocks.py run`; display traces `analysis/export_display_traces.py` |
| Supplementary Table S1 (recordings) | counts of wells, electrodes and minutes; `data/SOURCES.md` | | the loaders in `netresp/io/` |
| Supplementary Table S2 (positive calls in the matched challenge) | `reproduce_core.py tableS2` | | as Fig. 4 |
| Supplementary Table S3 (comparators) | `figures/supplementary_tables.py` | | not recomputable here (`docs/EXCEPTIONS.md`, item 1) |
| Supplementary Table S4 (windows by duration under the published rule) | `reproduce_core.py table2` | | as Table II |
| Supplementary Table S5 (synthetic wells with known truth) | `figures/supplementary_tables.py` | | `analysis/133_r9_calibrate_wells.py`, `analysis/141_r9_sensitivity.py` |
| Supplementary Table S6 (merge gap) | `reproduce_core.py tableS6` | | `analysis/replay_merge_gap.py` |
| Supplement S6 (external applications) | tables in `results/frozen/round9`, `round10` | `figures/supplementary_figures_S1_S6.py` | `analysis/135_r9_trujillo.py`, `136_r9_gladkov.py`, `137_r9_late_rise.py`, `142_r9_second_wave.py`, `153_r10_trujillo_clocks.py` |

The figure scripts write to `figures/out/`. The six main-figure files come out byte for byte equal to those in
`figures/paper/`; the supplementary figure files differ from them only in the creation date that the PDF records.
With `MEA_PEAKAUDIT_FIGURES=work` the main figures are drawn from `results/work/` instead.

## 4. Recomputing from the public recordings

1. Download the recordings as described in `data/SOURCES.md` into `data/raw/` (or set `MEA_PEAKAUDIT_DATA` to the
   folder that holds them). The mouse plates alone (2.1 GB) suffice for Figs. 2 and 3, Table II and the mouse part
   of Fig. 4; Fig. 1 and Table S6 need the hPSC plate of data set 2.
2. `python analysis/make_derived_inputs.py` rebuilds the three files of `data/derived/` and compares them.
3. Run the scripts named in the table above. Each takes the step names given in its header (without a name it runs
   all of its steps). The first script that reads the mouse recordings writes a cache of the parsed files to
   `cache/` (about 100 MB).
4. `python reproduce_core.py compare` compares every table in `results/work/` with `results/frozen/`.

The scripts use 6 to 10 worker processes; every recording has its own random generator, so the number of workers does
not change the results. On a 24-thread desktop the census (`154`) took about 18 minutes and the matched challenge
(`150`) the longest. `docs/release_evidence/` records which tables were recomputed from raw recordings for this
release, how long each took and whether they agree with the frozen tables.

## 5. Your own recordings

```
python -m netresp.calibrate spikes.csv --duration 900 --config configs/primary_20ms.yaml --out calibration_out
```

`spikes.csv` needs the columns `time_s` and `channel`. This command uses its own seed and is not a replay of any
result of the paper. `docs/calibrate_manual.md` explains the output.
