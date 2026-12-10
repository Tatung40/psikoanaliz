"""Fail-closed D4-only optimizer selection; no change to scientific admission.

PASS evidence: run 48561954812 / artifact 16411469361, source 3efc4ed.
The process-wide dispatcher is inert without this call's ContextVar. It is
installed once under a lock, never repeatedly patched/restored across threads.
"""
from contextvars import ContextVar
from importlib import import_module, metadata
from pathlib import Path
from threading import Lock
import hashlib
import inspect
import os
import platform
import sys

_VERSIONS = {"mirt": "1.2.0", "numpy": "2.2.6", "scipy": "1.15.3"}
_PINS = {
    "mirt.estimation.em": "a59d5f994897b2e3ebf6501d4e2f25251901be358e3740242340becfc81d2181",
    "mirt.estimation._dichotomous_objective": "e7521c81abe0f0d347d7d713c19d1f3dff33a24108ccb610b6318b1fc940e7fe",
    "mirt.estimation._item_priors": "17e04ba614407d07d08bf804c3d0fb8db9d8104172dcc289e5a4beabc6d4e9c1",
    "scipy.optimize._lbfgsb_py": "2a02d8c91f9479083c721c3eb6d75aae6e5b94cba8a79958e0aa88fc7aa4fb67",
    "mirt.estimation._em_context": "2bd4c4a3dd1b1beaa3679ea368e226a6277a095dcfefe413d7e594e325d9e120",
    "mirt.models.dichotomous": "d485a33c59286af31c7fe5ddf21fbfdd9eb4290b64d652c44d210f040039e115",
    "mirt.estimation.priors": "769df466743d92381b24582938684c46c30afb86e6d0436205644d3296b23646",
    "mirt.estimation.base": "d37aacefa148591fa71958b9e1fb98614422d36bb88b8a06883727f0ff42a929",
    "mirt": "0a0cbfda5d0c55b582506c3345fa496819e8a64f059ff79a07bb9d52422ab863"
}
_ENGINE_SHA256 = "f53279c5c73e523334664a5c3d60fec0180ac7ff707f9766adcc8b632a49dc31"
_SETTINGS = {"max_iter": 50000, "tol": 1e-10, "n_quadpts": 61}
_ACTIVE = ContextVar("4pl_D4_optimizer", default=None)
_LOCK = Lock()
_ORIGINAL = None

def request_supported(data, kwargs, eligible):
    # Performance evidence is two complete D4 fixtures, not every 4PL profile.
    supported = (eligible is True and getattr(data, "shape", None) == (3000, 12)
            and set(kwargs) == {"model", "max_iter", "tol", "n_quadpts", "priors"}
            and kwargs["model"] == "4PL"
            and all(kwargs.get(k) == v for k, v in _SETTINGS.items()))
    if not supported:
        return False
    try:
        from mirt.estimation.priors import default_priors
        expected, actual = default_priors("4PL"), kwargs["priors"]
        if type(actual) is not type(expected) or set(vars(actual)) != set(vars(expected)):
            return False
        return all(type(vars(actual)[k]) is type(v) and vars(vars(actual)[k]) == vars(v)
                   for k, v in vars(expected).items())
    except (ImportError, TypeError, ValueError, AttributeError):
        return False

def environment_supported():
    """Unknown source, ABI, optimization flags or threading => serial only."""
    try:
        if (sys.flags.optimize or sys.version_info[:2] != (3, 11)
                or sys.byteorder != "little" or platform.system() != "Linux"
                or platform.machine() != "x86_64"):
            return False
        if any(metadata.version(k) != v for k, v in _VERSIONS.items()):
            return False
        if any(os.environ.get(k) != "1" for k in
               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
            return False
        import numpy as np
        from scipy.optimize import _lbfgsb
        if np.dtype(np.int32).itemsize != 4 or np.dtype(np.float64).itemsize != 8:
            return False
        # Exact scipy release + its source driver + the native RC signature.
        doc = _lbfgsb.setulb.__doc__ or ""
        if not all(k in doc for k in ("task", "isave", "dsave", "maxls", "ln_task")):
            return False
        for name, expected in _PINS.items():
            path = inspect.getsourcefile(import_module(name))
            if not path or hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                return False
        engine = Path(__file__).with_name("irt_4pl_batch.py")
        if hashlib.sha256(engine.read_bytes()).hexdigest() != _ENGINE_SHA256:
            return False
        from mirt.estimation.em import EMEstimator
        method = EMEstimator._m_step
        if method is not _dispatch and (
                method.__module__ != "mirt.estimation.em"
                or method.__qualname__ != "EMEstimator._m_step"):
            return False
        return True
    except (ImportError, OSError, ValueError, TypeError, AttributeError):
        return False

def _dispatch(self, model, responses, posterior_weights):
    request = _ACTIVE.get()
    if request is not None and (request["owner"] is None or request["owner"] is self):
        request["owner"] = self
        from core.irt_4pl_batch import batched_step
        # Unexpected invariants fail the call; never silently retry a fit.
        return batched_step(self, model, responses, posterior_weights, False)
    return _ORIGINAL(self, model, responses, posterior_weights)

def _install():
    global _ORIGINAL
    from mirt.estimation.em import EMEstimator
    with _LOCK:
        if EMEstimator._m_step is _dispatch:
            return True
        if _ORIGINAL is not None:
            return False
        original = EMEstimator._m_step
        if original.__module__ != "mirt.estimation.em" or original.__qualname__ != "EMEstimator._m_step":
            return False
        _ORIGINAL = original
        EMEstimator._m_step = _dispatch
        return True

def fit(mirt, data, kwargs, *, eligible=False):
    """Exactly one original public fit call, with scoped M-step dispatch only."""
    if not request_supported(data, kwargs, eligible) or not environment_supported():
        return mirt.fit_mirt(data, **kwargs)
    if not _install():
        return mirt.fit_mirt(data, **kwargs)
    token = _ACTIVE.set({"owner": None})
    try:
        return mirt.fit_mirt(data, **kwargs)
    finally:
        _ACTIVE.reset(token)
