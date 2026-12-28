"""Opt-in provisioning of the pinned R lme4 runtime on hosts that do not build the Dockerfile.

Same arrangement as the TAM installer in core/mfrm.py: nothing runs on page load, one installer per server, and
success is reported only after the unchanged REML bridge has analysed a balanced fixture. Estimation code never
installs packages and never substitutes another estimator. The CRAN source of lme4 2.1-0 is byte-identical to the
commit pinned in scripts/install_gtheory_runtime.R.
"""
import fcntl
import functools
import os
import shutil
import signal
import subprocess
from pathlib import Path

import numpy as np
import streamlit as st

from core.mfrm import INSTALL_LOCK, user_r_library
from ui.presentation import essential

LME4_VERSION = "2.1-0"
INSTALL_R = ('lib <- path.expand(Sys.getenv("R_LIBS_USER")); dir.create(lib, recursive=TRUE, showWarnings=FALSE); '
             '.libPaths(c(lib, .libPaths())); options(repos=c(CRAN="https://cloud.r-project.org")); '
             'for (p in c("remotes","jsonlite")) if (!requireNamespace(p,quietly=TRUE)) install.packages(p, lib=lib); '
             # Minimum Rcpp of lme4 2.1-0; an older system copy would otherwise block the build.
             'if (!requireNamespace("Rcpp",quietly=TRUE) || packageVersion("Rcpp") < "1.1.1.1.1") install.packages("Rcpp", lib=lib); '
             f'remotes::install_version("lme4",version="{LME4_VERSION}",upgrade="never",dependencies=NA,lib=lib); '
             f'stopifnot(packageVersion("lme4",lib.loc=lib)==package_version("{LME4_VERSION}"))')


@functools.lru_cache(maxsize=1)
def _libraries():
    out = subprocess.run([shutil.which("Rscript"), "-e", 'cat(.libPaths(), sep="\\n")'],
                         capture_output=True, text=True, timeout=60)
    return tuple(dict.fromkeys([user_r_library(), *map(Path, out.stdout.split("\n"))]))


def _version(package):
    for library in _libraries():
        try:
            for line in (library / package / "DESCRIPTION").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            continue
    return None


def installed():
    return _version("lme4") == LME4_VERSION and _version("jsonlite") is not None


def verify():
    """Run the production REML bridge on the fixture used by the container image. Returns (ok, reason)."""
    from core.generalizability_advanced import analyze, example
    try:
        result = analyze(example("balanced").query("r == 0"), "p x i", {"p": "p", "i": "i"}, "score", engine="REML")
    except ValueError as error:
        return False, str(error)
    ok = result["status"] == "LIBRARY TESTED" and bool(np.isfinite(result["g"].to_numpy()).all())
    return ok, "" if ok else result["status"]


def install(timeout=1500, lock_path=INSTALL_LOCK, command=INSTALL_R, library=None):
    """Return (status, log) with status 'ok', 'busy' or 'failed'. The lock is shared with the TAM installer."""
    library = Path(library) if library else user_r_library()
    with Path(lock_path).open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "busy", ""
        for stale in library.glob("00LOCK*"):
            shutil.rmtree(stale, ignore_errors=True)
        process = subprocess.Popen([shutil.which("Rscript"), "-e", command], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            log, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            log, _ = process.communicate()
            return "failed", f"TIMEOUT {timeout} s\n" + (log or "")[-3000:]
        if process.returncode:
            return "failed", (log or "")[-3500:]
        ok, reason = verify()
        return ("ok", "") if ok else ("failed", reason)


def render():
    """Offer the installation only where R exists and the pinned package does not."""
    if not shutil.which("Rscript"):
        return
    try:
        if installed():
            return
    except (OSError, subprocess.SubprocessError):
        return  # unusable R: the analysis itself refuses and explains
    with st.expander("R lme4 kurulumu (bu sunucuda eksik)", expanded=False):
        st.warning(essential(
            "G kuramı kestirimi R lme4 2.1-0 gerektirir. Paket kaynak koddan derlenir; işlem birkaç dakika sürer "
            "ve ücretsiz sunucunun kaynak sınırına takılabilir. Kurulum yalnız bu sunucu örneği için geçerlidir."))
        if st.button("lme4 2.1-0 kurulumunu başlat", key="gt_install_lme4"):
            with st.spinner("R lme4 kuruluyor; bu işlem birkaç dakika sürebilir..."):
                state, log = install()
            if state == "ok":
                st.rerun()
            elif state == "busy":
                st.warning(essential("Başka bir oturumda R paketi kuruluyor. Birkaç dakika sonra sayfayı yenileyin."))
            else:
                st.error("lme4 kurulamadı; kestirim başlatılmadı. Kurulum günlüğünün son bölümü:")
                st.code(log)
