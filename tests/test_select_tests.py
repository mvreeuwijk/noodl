"""CI branch test selection (`.github/scripts/select_tests.py`) and `AGENTS.md` stay in step,
and selecting everything covers 100% of `tests/**/test_*.py`.
"""

from __future__ import annotations

import glob
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "select_tests", ROOT / ".github" / "scripts" / "select_tests.py"
)
select_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(select_tests)

_AGENTS_TO_APP = {
    "building": "building",
    "sewer": "sewer",
    "water": "water",
    "wsimod": "wsimod",
    "street air quality": "street",
    "electrical": "electrical",
    "coupling": "coupling",
}


def _expand(patterns: list[str]) -> set[str]:
    """Expand pytest path specs (files, directories, globs) relative to repo root to test files."""
    found: set[str] = set()
    for pat in patterns:
        for match in glob.glob(str(ROOT / pat), recursive=True):
            path = Path(match)
            if path.is_dir():
                for tf in path.rglob("test_*.py"):
                    found.add(tf.relative_to(ROOT).as_posix())
            elif path.is_file() and path.name.startswith("test_") and path.suffix == ".py":
                found.add(path.relative_to(ROOT).as_posix())
    return found


def test_select_everything_covers_every_test_file():
    all_tests = {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("test_*.py")}
    selected = _expand(select_tests.select(["pyproject.toml"]))
    missing = sorted(all_tests - selected)
    assert missing == [], f"Tests not covered by select_tests.py: {missing}"


def test_everything_triggers():
    expected = select_tests.select(["pyproject.toml"])
    assert select_tests.select(["tests/conftest.py"]) == expected
    assert select_tests.select([".github/scripts/select_tests.py"]) == expected


def test_specific_prefix_mappings():
    electrical = select_tests.select(["src/noodl/layers/_flow_unknowns.py"])
    assert "tests/apps/electrical" in electrical
    assert "tests/benchmarks/test_floating_capacitors_smoke.py" in electrical
    assert "tests/benchmarks/test_mna_stepping_smoke.py" in electrical

    bench = select_tests.select(["benchmarks/composed.py"])
    assert "tests/benchmarks" in bench


def test_agents_md_table_matches_select_tests():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")

    # Core list in AGENTS.md matches CORE verbatim.
    core_match = re.search(r"Core \(always include\):\s*```bash\s*(.*?)\s*```", text, re.S)
    assert core_match is not None, "Core test block missing from AGENTS.md"
    agents_core = core_match.group(1).split()
    assert agents_core == select_tests.CORE

    # Application table rows match APPS.
    core_files = _expand(select_tests.CORE)
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        m = re.match(r"^\|\s*([^|]+?)\s*\|\s*`([^`]+)`\s*\|$", line)
        if m:
            label = m.group(1).strip()
            if label in _AGENTS_TO_APP:
                rows[_AGENTS_TO_APP[label]] = m.group(2).split()

    assert set(rows) == set(select_tests.APPS), (
        f"AGENTS.md table keys {set(rows)} != select_tests.APPS {set(select_tests.APPS)}"
    )
    for app, (_, app_paths) in select_tests.APPS.items():
        agents_paths = rows[app]
        # Every path in select_tests.APPS must be listed in AGENTS.md.
        missing = [p for p in app_paths if p not in agents_paths]
        assert missing == [], f"AGENTS.md row {app!r} missing paths from select_tests.py: {missing}"
        # Any extra path in AGENTS.md must already be covered by CORE.
        extra_files = _expand([p for p in agents_paths if p not in app_paths]) - core_files
        assert extra_files == set(), (
            f"AGENTS.md row {app!r} lists non-core tests absent from select_tests.py: "
            f"{sorted(extra_files)}"
        )
