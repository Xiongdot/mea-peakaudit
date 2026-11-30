# Privacy and hygiene check (2026-11-30)

Scope: every file of the release, text and binary, as listed in `MANIFEST.sha256`; the outputs the code writes
(`results/work/`, `reproduced/`, `figures/out/`, `cache/`) are excluded by `.gitignore` and were not scanned.

| Check | Method | Result |
|---|---|---|
| Absolute local paths, user directories, drive letters | `tests/test_repo_hygiene.py` (regular expressions over all text files) and a byte search over all files | none found |
| Name of the computer and of the local user account | byte search over all files | none found |
| E-mail addresses | `tests/test_repo_hygiene.py` | none found; the manuscript's corresponding address is deliberately not in the repository |
| Access tokens and keys | `tests/test_repo_hygiene.py` | none found; the fetch scripts use only public endpoints without authentication and send a generic client name |
| Placeholders and debug leftovers | `tests/test_repo_hygiene.py` | none found |
| Raw recordings | `tests/test_repo_hygiene.py`; `.gitignore` excludes `data/raw/` | none in the repository |
| Metadata of the figure files | the PDF information dictionaries | Creator and Producer name matplotlib; the supplementary figures carry their creation date; no author, path or host |
| Text arrays inside the `.npz` files | read with `allow_pickle=False` | well identifiers and electrode numbers only; no pickled objects |
| Names that appear on purpose | | the two authors in `README.md`, `CITATION.cff` and `LICENSE`; the repository address |

Version-control history: the release folder was assembled without a version-control history. The first commit made
from it is therefore the whole history of the public repository; no history of the analysis project is carried over.
`.gitattributes` keeps text files with LF line ends and the frozen tables, derived inputs and figure files byte for
byte, so that `MANIFEST.sha256` verifies after a clone on any platform (tested: `docs/release_evidence/clean_room.md`).
