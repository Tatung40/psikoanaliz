"""Unverified-rights files are excluded from public distributions but retained in the repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _listed():
    return [l for l in (ROOT / "licenses/public_distribution_exclusions.txt").read_text().splitlines() if l and not l.startswith("#")]


def test_excluded_files_withdrawn_from_tree_but_hash_bound_in_history():
    import json
    from validation.r_mirt_phase2.withdrawn_evidence import read
    m = json.loads((ROOT / "validation/r_mirt_phase2/evidence/LSAT6_WITHDRAWN.json").read_text())
    assert _listed() and set(_listed()) == set(m["files"])
    for p in _listed():
        assert not (ROOT / p).exists() and read(p)


def test_exclusions_applied_to_container_and_source_archives():
    docker = (ROOT / ".dockerignore").read_text().splitlines()
    attrs = (ROOT / ".gitattributes").read_text().splitlines()
    for p in _listed():
        assert p in docker and f"{p} export-ignore" in attrs
