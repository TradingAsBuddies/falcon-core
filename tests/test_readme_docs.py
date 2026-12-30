"""README must match the code it documents.

The README drifted from `setup.py`: two of the console scripts were never
documented (falcon-core#12). These tests fail when the two disagree again.
Stdlib only — no network, no database.
"""

import re
from pathlib import Path

from falcon_core.sentinel.base import SentinelRunner

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SETUP = (ROOT / "setup.py").read_text(encoding="utf-8")


def _console_scripts():
    block = re.search(r'"console_scripts":\s*\[(.*?)\]', SETUP, re.S).group(1)
    return re.findall(r'"(falcon-[a-z-]+)=', block)


def test_console_scripts_are_found():
    assert len(_console_scripts()) >= 7


def test_every_console_script_is_documented():
    missing = [s for s in _console_scripts() if f"`{s}`" not in README]
    assert not missing, f"README does not document: {missing}"


def test_every_builtin_sentinel_is_listed():
    missing = [n for n in SentinelRunner().sentinel_names if f"`{n}`" not in README]
    assert not missing, f"README does not list sentinel(s): {missing}"


def test_license_statements_agree():
    """README footer and the packaging metadata must name the same license."""
    readme_license = re.search(r"^## License\s*\n+\s*(\S+)", README, re.M).group(1)
    assert readme_license == "MIT"
    assert "License :: OSI Approved :: MIT License" in SETUP
    assert "Apache Software License" not in SETUP
