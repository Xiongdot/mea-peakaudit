# Clean-room run of the reviewer path (2026-11-30)

The release folder was committed into a new, empty version-control repository, cloned into another folder, and the
commands of `REPRODUCE.md`, section 2, were run in the clone with a new virtual environment (Windows 11, Python
3.12.10). The files of this folder (`docs/release_evidence/`) and `MANIFEST.sha256` were written after the run; all
other files of the release are the ones that were tested.

| Check | Result |
|---|---|
| Files in the commit | 197 (the 196 files of `MANIFEST.sha256` and the manifest itself) |
| Files under ignored folders that were committed | 0 |
| Files of the release missing from the commit | 0 |
| Line ends after checkout | LF for all text files; the frozen tables keep the CR LF they were written with (87 files), as set in `.gitattributes` |
| `python -m pip install -r requirements.txt`, then `python -m pip install -e .` | exit 0 (numpy 2.5.0, scipy 1.18.0, pandas 3.0.3, scikit-learn 1.9.0, matplotlib 3.11.1, PyYAML 6.0.3, pytest 8.4.2) |
| `python reproduce_core.py fig3` | exit 0, 36 s; largest difference from the frozen export of Fig. 3: 0 |
| `python reproduce_core.py fig4` | exit 0, 1 s; margins, calls and paired decisions equal the frozen tables |
| `python reproduce_core.py check` | exit 0, 30 s; 162 of 162 values of the paper agree (`acceptance_report.csv` in this folder) |
| `python -m netresp.calibrate --help` | exit 0 |
| `python -m pytest -q` | 45 passed (`pytest_log.txt` in this folder) |
| `python tools/make_manifest.py --check` and `sha256sum -c MANIFEST.sha256` | all files verified |
| Files left behind that version control would see | none (all outputs go to ignored folders) |

The same path was also run with `python -m pip install -e .` alone, which installed newer versions (numpy 2.5.5,
scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, pytest 9.2.0): `fig3`, `fig4`, `check`
(162 of 162) and `--help` gave the same results and the manifest verified. Two hygiene tests failed in that run
because of a wording in this folder and a missing exemption for `data/raw/README.md`; both were corrected before the
run above. A later attempt of the same kind installed pandas 3.1.2, whose compiled library the application-control
policy of the test computer did not allow to load; that attempt says nothing about the repository and is not counted.
