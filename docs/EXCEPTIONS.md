# What is not reproduced here, or only under conditions

This list is meant to be complete. Everything not named here is either recomputed by `reproduce_core.py` from inputs
in the repository or recomputable from the public recordings with the commands in `REPRODUCE.md`.

## 1. Comparator analyses (Supplement S5, Supplementary Table S3): result tables only

The comparison with the logISI burst detector and with autoMEA was run with

- a line-by-line Python port of the published R implementation of the logISI method. The licence of the R sources it
  was ported from could not be confirmed, so the port is not redistributed;
- autoMEA 0.0.19 with its published trained weights, which are third-party material and are not copied here.

The scripts that drove these two tools and scored their output are therefore not part of the repository. Their
result tables are included unchanged in `results/frozen/round9/` (`c_stress_*.csv`, `c_logisi_ciba.csv`,
`c_automea_ciba.csv` and the logs), and `figures/supplementary_tables.py` rebuilds Supplementary Table S3 from them.
The numbers of this part can be redrawn but not recomputed from this repository.

## 2. High-density recordings in Supplementary Fig. S1d: values written in the figure script

The three pairs of start rates shown for the high-density cultures (data set 7 in `data/SOURCES.md`) come from an
earlier exploratory analysis whose code is not part of this release. They are written as numbers in
`figures/supplementary_figures_S1_S6.py` (function `fig1`). No statement of the main text rests on them.

## 3. Tables from earlier exploratory analyses that Supplementary Figs. S1 and S2 use

`results/frozen/round8/` holds the tables of an earlier round. `analysis/127_r8_peak_null.py` wrote them; one of its
steps reads per-well tables of a still earlier round that are not included, so that script documents the method and
is covered by the unit tests, but it cannot be rerun as a whole from this repository.

## 4. Results that need the raw recordings

Everything in `analysis/` reads the public recordings and needs the downloads of `data/SOURCES.md`:

- the hippocampal recordings (data set 4) carry no licence statement; nothing but per-culture summary statistics is
  stored here, and unpacking the archive needs `bsdtar`;
- the organoid recordings of data set 3 are read by HTTP range requests from files of more than 1 GB each; the fetch
  script stores only the spike variables it needs and does not verify the checksum of the whole file;
- the fetch script for data set 3 and the loader for data set 5 need `h5py`, and the fetch script for data set 2
  needs `requests` (`python -m pip install -e ".[fetch]"`).

## 5. Numbers that depend on random draws

Expected counts, bands and baselines are means and quantiles of model draws. They are reproduced to the last digit
with the package versions of `requirements.txt` and the seeds in the scripts. Changing the number of worker
processes does not change them (every recording has its own generator). With other versions of numpy or scipy single
draws can differ; counts of detected peaks and events do not depend on random numbers.

The frozen CSV tables were written on Windows, where pandas ends lines with CR LF (one table, `paper/window_counts.csv`,
was written on another system and has LF). A table recomputed on another system therefore differs in its line ends
only; `python reproduce_core.py compare` reads the tables and reports such files as "same content".

Two plotting inputs hold display material rather than results: `results/frozen/paper/fig3_method.npz` and
`fig4_challenge.npz` contain the traces of one example event each. `analysis/export_final_panels.py` rebuilds them from
the raw recordings.

## 6. Table II uses an independently written event rule

The attribution of published-rule peaks to event windows (`analysis/table2_peak_attribution/`) was written
independently of the package on purpose. Its event rule and its alternating split (electrodes in the order of their
label) are close to, but not identical with, `netresp.peaknull.outer_events` and the split by sorted channel
identifier used elsewhere. The table is descriptive: the windows of the two electrode assignments describe the same
activity and are not independent events.

## 7. Scope of the evidence

The recordings are public development data: the mouse plates and the hPSC and rat plates were explored while the
method was built. The matched challenge writes known waveforms into synthetic wells and into recorded backgrounds;
matched versions of one well are not independent wells. The paired comparison rests on four gabazine wells of one
plate. The repository reproduces the numbers of the paper; it does not add independent replication.
