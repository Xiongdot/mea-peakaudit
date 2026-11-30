# Licence check (2026-11-30)

## Third-party recordings

| Data set | Where the licence was read | Licence found | Consequence for this repository |
|---|---|---|---|
| Figshare 27110542 (mouse cortical cultures) | Figshare API record of the item, version 1 | Apache-2.0 | binned counts and display traces of single wells and events are included, with the licence text (`data/licences/Apache-2.0.txt`) and a statement of the changes (`data/SOURCES.md`) |
| G-Node GIN `NeuroGroup_TUNI/Comparative_MEA_dataset` | `datacite.yml` and `LICENSE` of the repository (directory `Data`) | CC BY 4.0 | one display file (binned counts of six electrodes of one well, 2 x 120 s) and summary tables; attribution and changes in `data/SOURCES.md` |
| Zenodo 4751759 (human cortical organoids) | Zenodo API record | CC BY 4.0 | one display file (event-aligned traces of one well) and summary tables |
| DANDI 001603, version 0.260923.0623 (mouse organoids) | DANDI API, version metadata | CC BY 4.0 | summary tables only |
| OSF `eaf7k` (hippocampal superbursts) | OSF API, node licence | none stated | per-culture summary statistics only; no counts, traces or spike times |
| GitHub `ManuelCiba/SynchronyMeasures-Robustness` (rat cortical chips) | GitHub API, licence of the repository | GPL-3.0 | spike and burst counts per electrode segment in two comparator tables; no spike times, no code from that repository |
| Zenodo record 4977727 (high-density cultures; data set DOI 10.5061/dryad.5k67r) | Zenodo API record | CC0 | three pairs of start rates written in a figure script |

No raw recording, in whole or in part, is in the repository (checked by `tests/test_repo_hygiene.py`).

## Third-party code and models

| Item | Status |
|---|---|
| logISI burst detector: line-by-line port of the published R implementation | not included; licence of the R sources not confirmed |
| autoMEA 0.0.19 and its trained weights | not included |
| Scripts driving and scoring these two comparators | not included (they import the two items above) |
| Event rule and peak attribution of Table II (`analysis/table2_peak_attribution/`) | written for this work; included |

## Dependencies

numpy, scipy, pandas, scikit-learn, matplotlib (BSD-style licences), PyYAML and pytest (MIT) are installed from the
package index and are not redistributed. The code of this repository is under the BSD 3-Clause licence.
