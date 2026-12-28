"""Opt-in lme4 provisioning: no action on page load, one installer, no false success."""
import fcntl
import shutil
import time

import pytest

from ui import gtheory_runtime as G


def _package(library, name, version):
    (library / name).mkdir(parents=True)
    (library / name / "DESCRIPTION").write_text(f"Package: {name}\nVersion: {version}\n", encoding="utf-8")


def test_only_the_pinned_version_counts_as_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "_libraries", lambda: (tmp_path,))
    assert not G.installed()
    _package(tmp_path, "jsonlite", "2.0.0"); _package(tmp_path, "lme4", "2.1-1")
    assert not G.installed()
    shutil.rmtree(tmp_path / "lme4"); _package(tmp_path, "lme4", G.LME4_VERSION)
    assert G.installed()


def test_install_lock_cleanup_timeout_and_no_false_success(tmp_path, monkeypatch):
    if not shutil.which("Rscript"):
        pytest.skip("NOT EXECUTED: Rscript unavailable")
    library = tmp_path / "Rlib"; (library / "00LOCK-lme4").mkdir(parents=True); (library / "Rcpp").mkdir()
    lock = tmp_path / "install.lock"
    with lock.open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert G.install(lock_path=lock, library=library, command="quit(status = 0)")[0] == "busy"
        assert (library / "00LOCK-lme4").exists()
    assert G.install(lock_path=lock, library=library, command="quit(status = 1)")[0] == "failed"
    assert not list(library.glob("00LOCK*")) and (library / "Rcpp").is_dir()
    marker, start = tmp_path / "orphan.txt", time.monotonic()
    state, log = G.install(lock_path=lock, library=library, timeout=2,
                           command=f'system("sh -c \'sleep 4; touch {marker}\'", wait = TRUE)')
    assert state == "failed" and "TIMEOUT" in log and time.monotonic() - start < 10
    time.sleep(4); assert not marker.exists()
    monkeypatch.setattr(G, "verify", lambda: (False, "REML bridge failed"))
    assert G.install(lock_path=lock, library=library, command="quit(status = 0)") == ("failed", "REML bridge failed")
    monkeypatch.setattr(G, "verify", lambda: (True, ""))
    assert G.install(lock_path=lock, library=library, command="quit(status = 0)") == ("ok", "")


def test_page_offers_but_never_starts_the_installation(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(G.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(G, "install", lambda: pytest.fail("installation started on page load"))
    script = "from ui import gtheory_runtime as G\nG.render()\n"
    monkeypatch.setattr(G, "installed", lambda: False)
    assert [b.key for b in AppTest.from_string(script).run().button] == ["gt_install_lme4"]
    monkeypatch.setattr(G, "installed", lambda: True)
    assert not AppTest.from_string(script).run().button

    def broken():
        raise FileNotFoundError("Rscript")
    monkeypatch.setattr(G, "installed", broken)
    page = AppTest.from_string(script).run()
    assert not page.button and not page.exception
