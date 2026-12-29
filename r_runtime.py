"""Administrator-controlled R packages (lme4, TAM) for hosts that do not build the Dockerfile.

scripts/r_runtime.lock.json fixes every package, version and SHA-256 checksum; only a change merged into the repository
alters it. On Streamlit Community Cloud the server provisions these packages itself, once per host, in a separate
low-priority process. No visitor action selects, starts or changes an installation. On another host the administrator
runs `python r_runtime.py` under the service account.

A package group becomes visible to R only after every version matches the lock file and the unchanged production bridge
has analysed its fixture. Until then the analyses keep refusing; no other estimator is substituted. After a host rebuild
the directory is empty and the same steps run again. An interrupted build is never used: it is discarded and restarted.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
LOCK_FILE = ROOT / "scripts" / "r_runtime.lock.json"
STORE = Path.home() / ".local" / "share" / "psikoanaliz-r"
SWITCH = "PSIKOANALIZ_R_RUNTIME"      # administrator setting: "1" provision on this host, "0" never provision
ATTEMPTS, PAUSE = 3, 900              # automatic attempts per host and lock file, seconds between them
CHECKS = {      # the production bridges on the fixtures that the container image also uses
    "lme4": "from core.generalizability_advanced import analyze, example; import numpy as np; "
            "r = analyze(example('balanced').query('r == 0'), 'p x i', {'p': 'p', 'i': 'i'}, 'score', engine='REML'); "
            "assert r['status'] == 'LIBRARY TESTED' and np.isfinite(r['g'].to_numpy()).all()",
    "TAM": "import pandas as pd; from core import mfrm; ok, why = mfrm.engine_available(); assert ok, why; "
           "mfrm.analyze(pd.read_csv('examples/mfrm/balanced_3facet.csv'), 'person_id', 'item_id', 'rater_id', 'score')",
}


def _lock():
    return json.loads(LOCK_FILE.read_text(encoding="utf-8"))      # read again: a running server may pull a new version


def managed():
    """Whether this server provisions its own packages: Community Cloud, unless the administrator decides otherwise."""
    return os.environ.get(SWITCH, "1" if ROOT.parts[:3] == ("/", "mount", "src") else "0") == "1"


@functools.lru_cache(maxsize=1)
def _r_version():
    return subprocess.run([shutil.which("Rscript"), "-e", "cat(R.version.string, R.version$platform)"],
                          capture_output=True, text=True, timeout=60, check=True).stdout


def _marker(group):
    """Name depends on R and on the lock file, so a changed R or lock file always means a new build."""
    groups = _lock()["groups"]
    names = list(groups)
    content = json.dumps([_r_version(), {n: groups[n] for n in names[:names.index(group) + 1]}], sort_keys=True)
    return STORE / f"{group}-{hashlib.sha256(content.encode()).hexdigest()[:16]}.json"


def _version(library, package):
    try:
        lines = (Path(library) / package / "DESCRIPTION").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return next((line.split(":", 1)[1].strip() for line in lines if line.startswith("Version:")), None)


def _published(marker):
    try:
        return json.loads(marker.read_text(encoding="utf-8"))["library"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def library(group):
    """The published library of the group, or None when it is absent, incomplete or not the locked versions."""
    path = _published(_marker(group))
    return path if path and all(_version(path, p["package"]) == p["version"] for p in _lock()["groups"][group]) else None


def activate():
    """Put the published libraries first in R's search path for this server. Returns the groups that are missing."""
    found = {group: library(group) for group in _lock()["groups"]}
    ready = [path for path in reversed(found.values()) if path]
    others = [p for p in os.environ.get("R_LIBS", "").split(os.pathsep) if p and not p.startswith(str(STORE))]
    if ready:
        os.environ["R_LIBS"] = os.pathsep.join(ready + others)
    return [group for group, path in found.items() if not path]


def _locked(handle):
    import fcntl
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _running():
    if not (STORE / "install.lock").exists():
        return False
    with (STORE / "install.lock").open("a+") as handle:
        return not _locked(handle)


def _attempt(group):
    """Attempts at this build that have not succeeded. Counted when they start, so a killed process counts as well."""
    try:
        record = json.loads((STORE / "attempts.json").read_text(encoding="utf-8"))
        if record["build"] == _marker(group).stem:
            return record
    except (OSError, ValueError, KeyError):
        pass
    return {"attempts": 0, "time": 0}


def state(group):
    """'ready', 'running', 'missing' (starts by itself) or 'failed' (needs the administrator)."""
    if library(group):
        return "ready"
    if _running():
        return "running"
    return "failed" if any(_attempt(name)["attempts"] >= ATTEMPTS for name in _lock()["groups"]) else "missing"


def ensure():
    """Start of every page run: use the published packages; on a managed host start the one build that is missing."""
    if not shutil.which("Rscript") or not (managed() or STORE.is_dir()):
        return
    try:
        missing = activate()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return          # unusable R or a lock file being replaced: the analyses themselves refuse and explain
    if not missing or not managed() or _running():
        return
    last = _attempt(missing[0])
    if last["attempts"] >= ATTEMPTS or time.time() - last["time"] < PAUSE:
        return
    _start()


def _start():
    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE / "install.log").open("ab") as log:      # a second process finds the lock taken and leaves
        subprocess.Popen([sys.executable, str(ROOT / "r_runtime.py")], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True)


def _download(package, folder, source):
    name = f"{package['package']}_{package['version']}.tar.gz"
    for url in (f"{source}/{name}", f"{source}/Archive/{package['package']}/{name}"):
        try:
            with urllib.request.urlopen(url, timeout=120) as reply:
                content = reply.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:       # superseded versions move to the archive
                continue
            raise
        if hashlib.sha256(content).hexdigest() != package["sha256"]:
            raise RuntimeError(f"checksum mismatch: {name}")
        (folder / name).write_bytes(content)
        return folder / name
    raise RuntimeError(f"source not found: {name}")


def _run(command, env, timeout):
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
    try:
        output, _ = process.communicate(timeout=timeout)
    except BaseException:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise
    if process.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exit {process.returncode}: {output[-2500:]}")
    return output


def _remove(path):
    for folder, _, _ in os.walk(path):
        os.chmod(folder, stat.S_IRWXU)
    shutil.rmtree(path)


def _build(group):
    lock = _lock()
    names, packages = list(lock["groups"]), lock["groups"][group]
    used = {_published(marker) for marker in STORE.glob("*-*.json") if marker != _marker(group)}
    for leftover in STORE.glob(f"{group}-*"):
        if leftover.is_dir() and str(leftover) not in used:
            _remove(leftover)       # interrupted build; this process holds the lock
    target = Path(tempfile.mkdtemp(prefix=f"{group}-", dir=STORE))
    libraries = [str(target), *(library(name) for name in reversed(names[:names.index(group)]))]
    env = {**os.environ, "R_LIBS": os.pathsep.join(libraries), "R_LIBS_USER": str(target)}
    with tempfile.TemporaryDirectory() as sources:
        for package in packages:
            started = time.monotonic()
            _run([shutil.which("R"), "CMD", "INSTALL", "--no-docs", f"--library={target}",
                  str(_download(package, Path(sources), lock["source"]))], env, 1800)
            print(f"{package['package']} {package['version']} {time.monotonic() - started:.0f} s", flush=True)
    wrong = [p["package"] for p in packages if _version(target, p["package"]) != p["version"]]
    if wrong:
        raise RuntimeError(f"unexpected version: {wrong}")
    _run([sys.executable, "-c", CHECKS[group]], env, 900)
    for folder, folders, files in os.walk(target):          # published packages are not written to again
        for name in files:
            os.chmod(os.path.join(folder, name), os.stat(os.path.join(folder, name)).st_mode & ~0o222)
        os.chmod(folder, os.stat(folder).st_mode & ~0o222)
    marker = _marker(group)
    partial = marker.with_suffix(".partial")
    partial.write_text(json.dumps({"library": str(target), "R": _r_version()}), encoding="utf-8")
    os.replace(partial, marker)


def provision():
    """Build what is missing. Returns 'ok', 'busy' or 'failed'."""
    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE / "install.lock").open("a+") as handle:
        if not _locked(handle):
            return "busy"
        for group in _lock()["groups"]:
            if library(group):
                continue
            record = {"build": _marker(group).stem, "attempts": _attempt(group)["attempts"] + 1, "time": time.time()}
            (STORE / "attempts.json").write_text(json.dumps(record), encoding="utf-8")
            try:
                _build(group)
            except Exception as error:
                print(f"{group}: {type(error).__name__}: {error}", flush=True)
                return "failed"
        (STORE / "attempts.json").unlink(missing_ok=True)
    return "ok"


if __name__ == "__main__":
    os.nice(10)
    result = provision()
    print(result, flush=True)
    sys.exit(result == "failed")
