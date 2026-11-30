# mea-peakaudit

Code, frozen result tables and reproduction commands for

> **More Peaks, Fewer Event Starts: What Population-Rate Peaks Measure in Multielectrode Array Recordings**


<img width="1799" height="1047" alt="image" src="https://github.com/user-attachments/assets/6a8c7125-6078-42ed-8f39-6db82a636ae0" />


More population-rate peaks need not mean more network events. Even when peak counts agree with a detector-matched reference, activity may still rise together across electrodes.

`mea-peakaudit` provides three complementary measurements for interpreting population-rate peaks in neuronal network recordings:

- **Event initiation:** How often do participation-defined network events begin?
- **Peak-count calibration:** How many peaks would the same detector return from events with one rise and fall?
- **Shared timing:** Do electrodes that did not select the peaks also show rises at those times?

Peak-count calibration and shared-timing tests address different questions. Evidence of excess peaks is not required before testing shared timing.

## Why it matters

In a paired human neuronal culture example, event-start rates decreased after gabazine while detected peak rates increased (median post/pre ratios: 0.64 and 1.47 across four treated wells on one plate). The detector-matched reference predicted a peak-rate ratio of 1.45.

In an unmodified mouse recording, observed peak counts agreed with single-rise references, yet separate electrode groups showed shared rises.

Known-waveform challenges further demonstrate why neither peak counts nor agreement with a count reference is sufficient to establish shared timing.

## Getting started

Use `netresp.calibrate` to analyse your own spike recordings, or reproduce the paper's key results using the inputs included in this repository.

The repository contains the analysis package, parameter configurations, frozen result tables, figure-generation scripts and reproduction commands. The scope and limitations of reproducibility are documented explicitly.

A peak count of the smoothed population rate is often read as a count of network events. In recordings of cultured
neuronal networks the two can move in opposite directions: after disinhibition the same wells start fewer events while
the detector reports more peaks. This repository contains the tool that separates the two readings
(`netresp.calibrate`), the analysis scripts behind every figure and table of the paper, the frozen tables they
produced, and commands that recompute the key numbers.

## Quick start

```
git clone https://github.com/Xiongdot/mea-peakaudit.git
cd mea-peakaudit
python -m venv .venv                       # Python 3.12
# activate the environment, then:
python -m pip install -e .                # for the exact versions of the paper, first: python -m pip install -r requirements.txt
python reproduce_core.py fig3              # refits the Fig. 3 example from binned counts; about 20 s
python reproduce_core.py fig4              # rebuilds the Fig. 4 decisions from frozen scores; a few seconds
python reproduce_core.py check             # all key numbers of the paper against docs/acceptance_targets.csv
python -m netresp.calibrate --help
python -m pytest -q
sha256sum -c MANIFEST.sha256               # Windows without sha256sum: python tools/make_manifest.py --check
```

`REPRODUCE.md` lists, for every figure and table, the command, its inputs, its outputs and what was verified.

## Using the tool on your own recording

```
python -m netresp.calibrate spikes.csv --duration 900 --config configs/primary_20ms.yaml --out calibration_out
```

`spikes.csv` has the columns `time_s` (seconds from the start of the recording) and `channel`. The output is
`summary.txt` and `calibration.csv`. For each recording the tool reports

1. **starts**: network events per minute, with their range over merge gaps of 0.5, 1 and 2 s and when any one electrode
   is left out;
2. **peaks**: the number of late peaks the detector reports inside the events (O), the number expected if every event
   were a single rise and fall (E) with a 95 % band, and a statement that is made only when both electrode
   assignments agree;
3. **held-out timing**: what the electrodes that did *not* choose the peaks do at those peaks and troughs, against a
   single-rise baseline, with an explicit "not scorable" when there are fewer than ten peak-trough pairs.

`docs/calibrate_manual.md` explains every output line, the limits of each reference and when the tool abstains.

## From the paper to the code

The package was validated under its existing module names and was not restructured for the release. The steps of the
paper map to it as follows.

| Step in the paper | Function | File |
|---|---|---|
| Spike counts in 10-ms bins; active electrodes (≥ 0.1 Hz); two alternating electrode assignments | `binned`, `active`, `halves` | `netresp/waves.py` |
| At most eight electrodes per assignment, evenly spaced | `choose` | `netresp/calibrate.py` |
| Participation-defined bouts (start: ≥ 50 % of the locating electrodes, at least 3, within 50 ms; end: ≤ 20 %) | `detect_waves`, `WaveParams` | `netresp/waves.py` |
| Network events: bouts joined when less than 1 s apart (0.5 and 2 s as sensitivity) | `outer_events` | `netresp/peaknull.py` |
| Peak detector (Gaussian SD 10/20/40/80 ms; height 1.5, prominence 1.0 spikes per bin; ≥ 80 ms apart); late peaks ≥ 300 ms after event start | `Detector`, `observed` | `netresp/peaknull.py` |
| Single-rise reference: unimodal fit per event, draws with each electrode's own dispersion, expected count and 95 % band | `one_hump`, `dispersions`, `hump_layout`, `draw`, `expected_parametric` | `netresp/peaknull.py` |
| Statement "more / fewer / as expected / not scorable" | `statement` | `netresp/peaknull.py` |
| Sampling-fluctuation control: all spikes, smoothed count × q, spikes kept at random with probability q | `thinning`, `thinned_reference`, `thinned_band`; experiment in `analysis/130_r9_thinning.py` | `netresp/peaknull.py` |
| Cross-segment roughness (two 450-s halves) against the response to random deletion | `crosstime` in `analysis/151_r10_review_checks.py` | `analysis/` |
| Held-out electrode timing: contrast at late peaks minus troughs on the other assignment, single-rise baseline, other-event references, labels and abstention | `readout`, `readout_baseline`, `readout_label` | `netresp/peaknull.py` |
| Reference from whole electrode traces of matched other events, with its self-check | `Native`, `match_events`, `native_self_check` | `netresp/peaknull.py` |
| One electrode assignment, all filter widths, all references | `calibrate_half` | `netresp/peaknull.py` |
| One recording, both assignments, agreement rule, text summary | `calibrate_recording`, `agreed`, `summary` | `netresp/calibrate.py` |
| Matched challenge: versions of one synthetic well; tails written into recorded backgrounds; decisions | `challenge_well`, `write_tail`, `readings`, `decide` | `netresp/challenge.py` |
| Late wave on two clocks (event onset, main peak) | `two_clocks`, `late_rise` | `netresp/laterise.py` |
| Published population-peak rule (1-ms counts, 20-ms moving average, Gaussian kernel, 2 × RMS, 1 s apart) | `analysis/155_r10_published_rule.py`; attribution to event windows in `analysis/table2_peak_attribution/` | `analysis/` |

All constants are collected in `configs/primary_20ms.yaml`; a test fails if a value there and the default in the code
differ.

## Layout

```
netresp/                 the package (see netresp/__init__.py)
configs/                 parameter sets: primary 20 ms, sensitivity 40 ms, merge gaps 0.5/1/2 s; paths of raw data
reproduce_core.py        recompute the key numbers of the paper from frozen inputs; compare recomputed tables
analysis/                the scripts that produced every result table from the public recordings
figures/                 figure and table scripts; figures/paper holds the figure files of the paper
data/SOURCES.md          the public recordings: address, version, licence, what was derived from them
data/derived/            three small binned inputs (rebuilt by analysis/make_derived_inputs.py)
data/raw/                where downloaded recordings go; not part of the repository
results/frozen/          the tables behind the paper; never written by the code
results/work/            working copy, created on first use; analysis scripts read and write here
docs/                    tool manual, field definitions, acceptance targets, list of exceptions, release evidence
tests/                   unit tests, numerical regression against the paper, configuration and hygiene tests
tools/make_manifest.py   writes and checks MANIFEST.sha256
```

## What is reproduced, and from what

Three levels are kept apart; `REPRODUCE.md` assigns every figure and table to one of them.

1. **Recomputed here from inputs in the repository.** `reproduce_core.py fig3` fits the model again from binned
   counts; `fig4`, `fig1`, `fig2`, `fig5`, `table2` and `tableS6` recompute the summaries from frozen per-well tables
   (`table2 --recompute` also runs the attribution again from binned counts). All figures are redrawn from frozen
   inputs by `figures/*.py`; the six main-figure files come out byte for byte.
2. **Recomputable from the public raw recordings.** After the downloads described in `data/SOURCES.md`, the scripts in
   `analysis/` rebuild the frozen tables into `results/work/`; `python reproduce_core.py compare` reports every
   difference from the frozen tables. `docs/release_evidence/` records the outcome of such a run.
3. **Frozen only.** The comparator analyses need third-party code and model weights that are not redistributed here;
   their result tables are included, the code that ran them is not. See `docs/EXCEPTIONS.md`.

Counts in the tables are exact. Quantities that depend on model draws (expected counts, bands, baselines) are
reproduced to the last digit with the package versions of `requirements.txt` and the seeds in the scripts; with other
versions of numpy or scipy individual draws can differ, and `reproduce_core.py compare` then shows by how much.

The figure modules assert the counts of the paper before drawing (for example that 564 background-version-width
combinations are present). These are guards: no number of the paper is used as a computed result. The values of the
paper are kept in one place, `docs/acceptance_targets.csv`, and are read only by `reproduce_core.py check` and by the
tests.

## Data

No raw recording is stored here. `data/SOURCES.md` gives the public address, version and licence of each data set,
the download command where one exists, and what the repository contains that is derived from it.

## Naming

File names and comments keep the labels under which the analyses were run: `r8`, `r9`, `r10` are successive rounds of
analysis, and "the round-N review" in a comment refers to an internal review of that round. Script numbers give the
order in which the scripts were written. Supplementary Figs. S1 to S8 are drawn by
`figures/supplementary_figures_S1_S6.py` and `figures/supplementary_figures_S7_S8.py`; Fig. S9 and the main figures
by `figures/make_main_figures.py`.

## Tests

`python -m pytest -q` runs the unit tests of the package (events, references, statements, held-out read-out, matched
challenge), the regression of the paper's numbers from frozen inputs, the agreement of `configs/` with the defaults
in the code, and checks that no local path, address or credential and no raw recording is in the repository.

## Citation and licence

Please cite the paper (see `CITATION.cff`). The code is released under the BSD 3-Clause licence (`LICENSE`). Files
derived from public recordings keep the terms of their sources (`data/SOURCES.md`).
