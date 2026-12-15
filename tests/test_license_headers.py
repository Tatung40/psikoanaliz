"""Permanent licence/attribution gates: LICENSE text, SPDX headers on adapted and GPL-using files, notices shipped."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPL3_SHA256 = "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"
HEADERS = {
    "core/equating_ctt.py": ("GPL-3.0-only", "equate", "Anthony Albano"),
    "core/equating_kernel.py": ("GPL-3.0-only", "kequate", "Björn Andersson"),
    "core/irt_itemfit.py": ("GPL-3.0-or-later", "mirt", "Phil Chalmers"),
    "core/rater_reliability.py": ("GPL-3.0-or-later", "Pingouin", "krippendorff"),
    "core/ctt_dual_engine.py": ("GPL-3.0-or-later", "Pingouin", "Raphael Vallat"),
}


def test_license_is_verbatim_gplv3():
    assert hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest() == GPL3_SHA256
    assert hashlib.sha256((ROOT / "licenses/upstream/GPL-3.0.txt").read_bytes()).hexdigest() == GPL3_SHA256


def test_spdx_and_upstream_attribution_headers():
    for rel, (spdx, *names) in HEADERS.items():
        head = (ROOT / rel).read_text(encoding="utf-8")[:3000]
        assert head.startswith(f"# SPDX-License-Identifier: {spdx}\n"), rel
        assert all(n in head for n in names), rel


def test_prior_mit_grants_preserved_and_notices_not_excluded_from_image():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "MIT izinleri geçerliliğini korur" in readme and "GPL-3.0-only" in readme
    ignored = (ROOT / ".dockerignore").read_text().split()
    for notice in ("LICENSE", "COPYRIGHT_NOTICE.md", "THIRD_PARTY_LICENSES.md", "licenses", "REUSE.toml"):
        assert notice not in ignored and (ROOT / notice).exists()
