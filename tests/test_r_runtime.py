"""Pinned R packages: only the server installs them, only from the lock file, and only a verified build is used."""
import ast
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import time

import pytest

import r_runtime as R

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A managed server with stand-ins for R and CRAN; the real build runs in the free-hosting workflow."""
    tools = tmp_path / "bin"; tools.mkdir(); calls = tmp_path / "calls"; calls.touch()
    (tools / "Rscript").write_text("#!/bin/sh\nprintf 'R version 4.5.0'\n", encoding="utf-8")
    (tools / "R").write_text(f"""#!/bin/sh
echo "$5" >> {calls}
lib="${{4#--library=}}"; file="$(basename "$5" .tar.gz)"; mkdir -p "$lib/${{file%%_*}}"
printf 'Package: %s\\nVersion: %s\\n' "${{file%%_*}}" "${{file#*_}}" > "$lib/${{file%%_*}}/DESCRIPTION"
""", encoding="utf-8")
    for tool in tools.iterdir(): tool.chmod(0o755)
    package = lambda name, version: {"package": name, "version": version, "sha256": hashlib.sha256(name.encode()).hexdigest()}
    lock = {"source": "https://cran.test", "groups": {"lme4": [package("Rcpp", "1.1.2"), package("lme4", "2.1-0")],
                                                      "TAM": [package("TAM", "4.3-25")]}}
    file = tmp_path / "lock.json"; file.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv(R.SWITCH, "1"); monkeypatch.setenv("R_LIBS", "/site")
    monkeypatch.setattr(R, "STORE", tmp_path / "store"); monkeypatch.setattr(R, "LOCK_FILE", file)
    monkeypatch.setattr(R, "CHECKS", {"lme4": "pass", "TAM": "pass"})
    monkeypatch.setattr(R.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(url.rsplit("/", 1)[1].split("_")[0].encode()))
    R._r_version.cache_clear()
    started = []
    monkeypatch.setattr(R, "_start", lambda: started.append(1))
    yield type("Host", (), dict(lock=lock, file=file, calls=calls, started=started))
    R._r_version.cache_clear()
    if R.STORE.is_dir(): R._remove(R.STORE)


def _installed(host):
    return [Path(line).name for line in host.calls.read_text().split()]


def test_lock_file_holds_the_validated_versions_of_the_container():
    from core.generalizability_advanced import LME4_VERSION
    from core.mfrm import TAM_VERSION
    lock = json.loads((ROOT / "scripts/r_runtime.lock.json").read_text(encoding="utf-8"))
    packages = [p for group in lock["groups"].values() for p in group]
    versions = {p["package"]: p["version"] for p in packages}
    assert lock["source"].startswith("https://cloud.r-project.org/") and list(lock["groups"]) == list(R.CHECKS)
    assert versions["lme4"] == LME4_VERSION and versions["TAM"].replace("-", ".") == TAM_VERSION
    assert all(re.fullmatch("[0-9a-f]{64}", p["sha256"]) for p in packages) and len(versions) == len(packages)
    with (ROOT / "licenses/container_source_manifest.csv").open(encoding="utf-8") as handle:
        image = {row[1]: row[2] for row in csv.reader(handle) if row and row[0] == "R"}
    assert {name: image.get(name) for name in versions} == versions


def test_build_is_published_once_and_put_first(host):
    assert R.activate() == ["lme4", "TAM"] and os.environ["R_LIBS"] == "/site"
    assert R.provision() == "ok" and R.activate() == []
    assert _installed(host) == ["Rcpp_1.1.2.tar.gz", "lme4_2.1-0.tar.gz", "TAM_4.3-25.tar.gz"]
    expected = os.pathsep.join([R.library("TAM"), R.library("lme4"), "/site"])
    R.activate(); assert os.environ["R_LIBS"] == expected                       # repeated page runs change nothing
    assert not os.stat(Path(R.library("TAM")) / "TAM" / "DESCRIPTION").st_mode & 0o222
    assert R.provision() == "ok" and len(_installed(host)) == 3 and R.state("TAM") == "ready"
    R.ensure(); assert not host.started


def test_wrong_source_or_failed_bridge_is_never_used(host, monkeypatch):
    host.lock["groups"]["lme4"][1]["sha256"] = "0" * 64
    host.file.write_text(json.dumps(host.lock), encoding="utf-8")
    assert R.provision() == "failed" and _installed(host) == ["Rcpp_1.1.2.tar.gz"]
    assert R.activate() == ["lme4", "TAM"] and os.environ["R_LIBS"] == "/site" and not R._running()
    host.lock["groups"]["lme4"][1]["sha256"] = hashlib.sha256(b"lme4").hexdigest()
    host.file.write_text(json.dumps(host.lock), encoding="utf-8")                # a corrected lock file starts afresh
    assert R._attempt("lme4")["attempts"] == 0
    monkeypatch.setitem(R.CHECKS, "TAM", "raise SystemExit('bridge failed')")
    assert R.provision() == "failed" and R.activate() == ["TAM"] and R.state("lme4") == "ready"


def test_recovery_after_interruption_damage_and_host_rebuild(host):
    (R.STORE / "lme4-stopped" / "Rcpp").mkdir(parents=True)                      # a build that was killed half-way
    assert R.library("lme4") is None and R.provision() == "ok" and not (R.STORE / "lme4-stopped").exists()
    R._marker("TAM").write_text("{", encoding="utf-8")                          # damaged record
    assert R.activate() == ["TAM"] and R.provision() == "ok" and R.activate() == []
    library = Path(R.library("lme4")); library.chmod(0o700); R._remove(library / "lme4"); library.chmod(0o500)   # lost package
    assert R.library("lme4") is None and R.provision() == "ok"
    R._remove(R.STORE)                                                          # rebuilt host: empty disk
    R.ensure(); assert host.started == [1] and R.provision() == "ok" and R.activate() == []


def test_only_a_managed_server_starts_one_build_and_attempts_are_limited(host, monkeypatch):
    monkeypatch.setenv(R.SWITCH, "0"); R.ensure(); assert not host.started
    monkeypatch.delenv(R.SWITCH); assert not R.managed()                         # neither a workstation nor CI
    monkeypatch.setattr(R, "ROOT", Path("/mount/src/psikoanaliz")); assert R.managed()
    R.STORE.mkdir()
    with (R.STORE / "install.lock").open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert R.provision() == "busy" and R.state("TAM") == "running"
        R.ensure(); assert not host.started
    monkeypatch.setattr(R, "ROOT", ROOT); monkeypatch.setenv(R.SWITCH, "1")
    monkeypatch.setitem(R.CHECKS, "lme4", "raise SystemExit(1)")
    for attempt in range(1, R.ATTEMPTS + 1):
        assert R.provision() == "failed"
        R.ensure(); assert len(host.started) == attempt - 1                      # not again at once
        assert R.state("TAM") == ("failed" if attempt == R.ATTEMPTS else "missing")
        record = json.loads((R.STORE / "attempts.json").read_text()); assert record["attempts"] == attempt
        (R.STORE / "attempts.json").write_text(json.dumps({**record, "time": time.time() - R.PAUSE - 1}))
        R.ensure(); assert len(host.started) == min(attempt, R.ATTEMPTS - 1)


def test_visitors_get_information_and_no_way_to_install(host, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from ui.i18n import translate
    from ui.presentation import _wrap_button
    script = "from ui import presentation\npresentation.install()\nfrom ui.gtheory_runtime import render\nrender()\n"
    for state, words in {"running": "hazırlıyor", "missing": "hazırlıyor", "failed": "hazırlanamadı", "ready": None}.items():
        monkeypatch.setattr(R, "state", lambda group: state)
        page = AppTest.from_string(script).run()
        shown = [e.value for e in (*page.warning, *page.error)]
        assert not page.exception and not page.button and len(shown) == bool(words) and all(words in t for t in shown)
        assert all(translate(t, "en") != t for t in shown)
    installers = {"install_engine", "provision", "_start"}
    for file in [ROOT / "app.py", *(ROOT / "pages").glob("*.py"), *(ROOT / "ui").glob("*.py")]:
        names = {n.attr if isinstance(n, ast.Attribute) else n.id for n in ast.walk(ast.parse(file.read_text(encoding="utf-8")))
                 if isinstance(n, (ast.Attribute, ast.Name))}
        assert not names & installers or file.name == "mfrm_view.py", file.name
    assert _wrap_button(lambda *a, **k: True)(None, "TAM", key="mfrm_install_tam") is False   # the one remaining call


def test_a_missing_or_unusable_r_does_not_stop_the_page(host, monkeypatch):
    monkeypatch.setattr(R.shutil, "which", lambda name: None); R.ensure()
    monkeypatch.setattr(R.shutil, "which", lambda name: "/nonexistent/" + name); R._r_version.cache_clear()
    R.ensure(); assert not host.started and os.environ["R_LIBS"] == "/site"


def test_a_killed_build_counts_as_an_attempt(host, monkeypatch):
    def killed(group):
        raise KeyboardInterrupt                                                 # leaves like SIGKILL: nothing after it runs
    monkeypatch.setattr(R, "_build", killed)
    with pytest.raises(KeyboardInterrupt): R.provision()
    R.ensure(); assert R._attempt("lme4")["attempts"] == 1 and not host.started and R.state("lme4") == "missing"
