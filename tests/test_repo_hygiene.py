"""Nothing that should stay private, and no placeholder, in the files of the repository."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "reproduced", "cache", "work", "out", "raw"}
TEXT = {".py", ".md", ".txt", ".csv", ".tsv", ".yaml", ".yml", ".toml", ".cff", ".json", ".cfg", ".sha256", ""}
# patterns are assembled from pieces so that this file does not match itself
PATTERNS = {
    "home directory of a user": re.compile(r"[A-Za-z]:[\\/]" + "Users" + r"[\\/]|/" + "home" + r"/[a-z]|/" + "Users" + "/[A-Za-z]"),
    "drive path": re.compile(r"\b[D-Zd-z]:[\\/][A-Za-z]"),
    "e-mail address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}"),
    "credential": re.compile(r"(?i)(api[_-]?key|secret|passw" + r"ord|bearer\s+[a-z0-9]|tok" + r"en\s*=)"),
    "placeholder": re.compile(r"\bTODO\b|\bFIXME\b|(?i:to be added)|(?i:lorem ipsum)"),      # upper case: `todo` is a variable name in the code
}
ALLOWED = {"e-mail address": {"git@github.com"}}


def tracked_files():
    for f in ROOT.rglob("*"):
        if f == Path(__file__).resolve():                           # the patterns above describe what is searched for
            continue
        if f.is_file() and not (set(f.relative_to(ROOT).parts[:-1]) & SKIP_DIRS) and f.suffix.lower() in TEXT and f.stat().st_size < 5_000_000:
            yield f


def test_no_private_strings_or_placeholders():
    hits = []
    for f in tracked_files():
        text = f.read_text(encoding="utf-8", errors="replace")
        for name, pattern in PATTERNS.items():
            for m in pattern.finditer(text):
                if m.group(0) not in ALLOWED.get(name, ()):
                    hits.append(f"{f.relative_to(ROOT).as_posix()}: {name}")       # the string itself is not printed
                    break
    assert not hits, hits


def test_raw_data_are_not_part_of_the_repository():
    raw = ROOT / "data" / "raw"
    assert {f.name for f in raw.iterdir()} <= {"README.md"} if raw.exists() else True


def test_manifest_lists_only_files_that_exist_and_no_working_output():
    manifest = ROOT / "MANIFEST.sha256"
    if not manifest.exists():
        return
    for line in manifest.read_text(encoding="utf-8").splitlines():
        name = line.split("  ", 1)[1]
        assert (ROOT / name).is_file(), name
        assert name == "data/raw/README.md" or not name.startswith(("results/work/", "reproduced/", "figures/out/", "cache/", "data/raw/")), name
