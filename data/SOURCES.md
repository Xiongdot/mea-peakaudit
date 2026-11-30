# Public recordings used in the paper

No raw recording is stored in this repository. Each data set below is downloaded from its own archive into
`data/raw/<folder>` (or into the folder named by the environment variable `MEA_PEAKAUDIT_DATA`). The licences were
read from the archives' metadata on 2026-11-30 (`docs/release_evidence/licence_check.md`); please check the archive for the current terms
and cite the original publications when you use the data.

| # | Preparation (reference) | Archive, version | Licence | Folder under the data root | How to obtain | Role in the paper |
|---|---|---|---|---|---|---|
| 1 | Mouse cortical cultures, two 24-well plates, DIV17 and DIV18, 12 electrodes per well (Vinogradov et al. 2024, doi:10.1101/2024.08.21.608974; Schäfer et al. 2026, doi:10.1016/j.isci.2026.117499) | Figshare, doi:10.6084/m9.figshare.27110542, version 1 | Apache-2.0 | `figshare_27110542/` | download the two files named below from the Figshare page | discovery, thinning control, challenge backgrounds, Figs. 2-5, Table II |
| 2 | hPSC-derived and rat cortical cultures, pharmacology plates, 16 electrodes per well (Kapucu et al. 2022, doi:10.1038/s41597-022-01242-4) | G-Node GIN `NeuroGroup_TUNI/Comparative_MEA_dataset`, commit `0f0f1351` (2023-06-22) | CC BY 4.0 | `tampere_gin/repo/` (git clone), `tampere_gin/files/` | `git clone https://gin.g-node.org/NeuroGroup_TUNI/Comparative_MEA_dataset.git data/raw/tampere_gin/repo`, then `python analysis/00_fetch_tampere.py` (verifies size and MD5 of every file against the repository's annex keys) | paired same-well comparison (Fig. 1, Table S6), sparse backgrounds, census |
| 3 | Human cortical organoids, 64 electrodes per well (Trujillo et al. 2019, doi:10.1016/j.stem.2019.08.002) | Zenodo, doi:10.5281/zenodo.4751759 | CC BY 4.0 | `zenodo_4751759_trujillo2019/` | `python analysis/134_r9_fetch_external.py trujillo` (reads only the spike variables of two recording days by HTTP range requests and writes a manifest) | external application, Fig. S9, Supplement S6 |
| 4 | Hippocampal cultures with superbursts (Gladkov et al. 2018, doi:10.1371/journal.pone.0192468) | OSF project `eaf7k`, file `LongSuperburst.rar` | none stated on the project page | `gladkov2018_osf_eaf7k/` | `python analysis/134_r9_fetch_external.py gladkov` (records the SHA-256 of the archive; unpacking the RAR file needs bsdtar, which is the tar of Windows and macOS) | external filter-scale challenge, Supplement S6 |
| 5 | Mouse cortical organoids, sorted units (van der Molen et al. 2026, doi:10.1038/s41593-025-02111-0) | DANDI 001603, version 0.260923.0623, doi:10.48324/dandi.001603/0.260923.0623 | CC BY 4.0 | `dandi_001603/` | `python analysis/121_r8_fetch_public.py organoid` | additional late-wave read-out, Supplement S6 |
| 6 | Rat cortical chips before and after bicuculline (Ciba et al. 2020, doi:10.1162/neco_a_01277) | GitHub `ManuelCiba/SynchronyMeasures-Robustness`, file `01_CalcSync/MEA-TS-Data.zip` | GPL-3.0 (repository licence) | `ciba2020_synchrony/` | download the zip file from the repository | comparator implementation checks only (Supplement S5) |
| 7 | High-density mouse cortical cultures (Lonardoni et al. 2017, doi:10.1371/journal.pcbi.1005672) | Zenodo record 4977727, https://zenodo.org/records/4977727 (data set DOI: 10.5061/dryad.5k67r) | CC0 | not read by this repository | see `docs/EXCEPTIONS.md` | context only (Fig. S1d) |

Files of data set 1 and their SHA-256:

```
340da722a6ea64cfd2ba4f4aa48ad53dc9aa115a21bc1af14c7cea20d4e4b84d  day17_potassium4.2_spikes.csv    (1 739 265 406 bytes)
93a551d3cc0f124785f2b05e2f53b6047f25013a98423d16e0962f89d4e324f8  day18_potassium4.2_spikes2.csv     (343 291 266 bytes)
```

Treatment labels of data set 1 are not in the files: wells A2-A6 and B2-B6 are the bicuculline wells according to the
authors' well map, so treatment coincides with plate position. Data sets 3 and 5 have no vehicle arm. The fetch
scripts send a generic client name and no personal information.

`analysis/121_r8_fetch_public.py retina` also fetches developing-retina recordings (Hennig et al. 2011) that were
used in an exploratory analysis and are not part of the paper; their licence was not checked for this release.

## Seeds, source identifiers and settings of the results

Every analysis script names its base seed at the top (`SEED = ...`); a recording's seed is the base seed plus its
position in the list of recordings, and the tables carry the plate, well or recording identifier in the columns
`unit`, `well`, `background` or `culture`. The seeds of the main results are:

| Result | Script | Seeds | Source identifiers |
|---|---|---|---|
| Fig. 1, Results A (paired hPSC wells) | `analysis/152_r10_paired_robust.py` | base 20261201; 24 alternative electrode choices from the same generator | hPSC plate, wells A5-A8 (gabazine) and the four vehicle wells |
| Table S6 (merge gap) | `analysis/replay_merge_gap.py` | none (no random step) | hPSC wells A5-A8 |
| Fig. 2 (thinning) | `analysis/130_r9_thinning.py` | base 20261201 | 48 wells: `17|A1` ... `18|D6` |
| Fig. 2 (roughness across segments) | `analysis/151_r10_review_checks.py crosstime` | base 20261130 | same 48 wells, two halves of 450 s |
| Fig. 3 (DIV18 A4) and the census | `analysis/133_r9_calibrate_wells.py`, `analysis/154_r10_rerun_wells.py` | base 20261202 + position; well `18|A4` has 20261230 | 113 recordings (48 mouse wells, 24 hPSC and 32 rat baselines, 9 after gabazine) |
| Fig. 4c (synthetic challenge) | `analysis/150_r10_challenge.py synthetic` | 1000 + well index (24 wells), three spike-train statistics | synthetic |
| Fig. 4b, Fig. 5 (recorded backgrounds) | `analysis/150_r10_challenge.py real`, `analysis/export_heldout_margins.py` | 5000 + background index | 47 backgrounds without a held-out positive before writing |
| Table II (published rule) | `analysis/table2_peak_attribution/assignment.py` | none | DIV18 plate, first 900 s, 24 wells |
| Fig. S9, Supplement S6 (organoids) | `analysis/153_r10_trujillo_clocks.py` | base 20261202 | recording days 161217 and 170207, wells 5-12 |

The parameter sets are in `configs/`; `docs/FIELDS.md` defines the columns of the frozen tables.

## What this repository contains that is derived from these recordings

| Files | Derived from | Content | Terms |
|---|---|---|---|
| `data/derived/fig3_a4_counts.npz` | data set 1, DIV18 well A4 | spike counts of 12 electrodes in 10-ms bins, electrode identifiers, seed | Apache-2.0 (copy in `data/licences/Apache-2.0.txt`); changed from the original by binning |
| `data/derived/div18_pooled_1ms.npz`, `div18_channels_10ms.npz` | data set 1, DIV18, first 900 s | spike counts per well in 1-ms bins; per electrode in 10-ms bins | as above |
| `results/frozen/paper/fig2_thinning.npz`, `fig3_method.npz`, `fig4_challenge.npz`, `mouse_A1_display.npz` | data set 1 | binned counts and smoothed traces of single events for the display panels, model draws | as above |
| `results/frozen/paper/hpsc_A8_display.npz` | data set 2, hPSC well A8 | binned counts of six electrodes over 120 s before and after gabazine, event and peak times | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ ; changed by selection and binning |
| `results/frozen/paper/organoid_w12_display.npz` | data set 3, well 12, day 161217 | event-aligned held-out traces | CC BY 4.0; changed by selection, binning and alignment |
| all `*.csv` under `results/frozen/` | data sets 1-6 | summary statistics per well, recording, electrode assignment or electrode segment (counts, rates, ratios, labels); no spike times | results of this work |

`analysis/make_derived_inputs.py` rebuilds the three files of `data/derived/` from the raw files of data set 1 and
compares them with the copies here. Nothing is derived from data set 4 beyond per-culture summary statistics, because
its project page states no licence.
