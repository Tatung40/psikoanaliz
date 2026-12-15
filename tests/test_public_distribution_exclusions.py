"""Unverified-rights files are excluded from public distributions but retained in the repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _listed():
    return [l for l in (ROOT / "licenses/public_distribution_exclusions.txt").read_text().splitlines() if l and not l.startswith("#")]


def test_excluded_files_are_retained_as_evidence():
    assert _listed() and all((ROOT / p).is_file() for p in _listed())


def test_exclusions_applied_to_container_and_source_archives():
    docker = (ROOT / ".dockerignore").read_text().splitlines()
    attrs = (ROOT / ".gitattributes").read_text().splitlines()
    for p in _listed():
        assert p in docker and f"{p} export-ignore" in attrs
