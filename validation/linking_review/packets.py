"""Rebuild downloadable examples from archived ML results. No item fitting."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from mirt.results.fit_result import FitResult
from scipy.special import softmax

from core import equating_link_uncertainty as link
from core.irt_python_mirt_adapter import PythonMirtResult
from validation.mega_scientific_closure.scalar_contract import link_packet


def main(artifact, target):
    # Exact GitHub Actions archive link3pl-instance-raw, run 48165692094
    assert (
        hashlib.sha256(artifact.read_bytes()).hexdigest()
        == "761bb60958cb549d2ae8224ef9b3f9d79f7cd8408b4d13bc69fa9318e8fd3c72"
    )
    raw = zipfile.ZipFile(artifact)
    target.mkdir(parents=True, exist_ok=True)
    for form, one, two, seed, mu in (("X", "A", "R", 811, 0.0), ("Y", "B", "F", 812, 0.35)):

        def save(model, packet):
            assert packet["sha256"] == link._digest(packet)
            (target / f"{model}_{form}.json").write_bytes(
                json.dumps(packet, allow_nan=False, ensure_ascii=False).encode()
            )

        save("1PL", link_packet("1PL_fixed", one))
        save("2PL", link_packet("2PL", two))
        fit = FitResult.from_dict(json.loads(raw.read(form + "/NATIVE_FIT.json")))
        x = pd.read_csv(raw.open(form + "/data.csv"))
        outcome = PythonMirtResult(
            "python_mirt",
            "3PL",
            6000,
            8,
            2,
            fit,
            estimation="ML",
            solver_settings=dict(max_iter=1000, tol=1e-8, n_quadpts=61),
        )
        packet = link.sampling_packet(outcome, x.to_numpy(float), list(x))
        check = json.loads(raw.read(form + "/Python_INFORMATION.json"))
        assert check["preflight"]
        np.testing.assert_array_equal(packet["center"], check["center"])
        save("3PL", packet)
        # Replay only the deterministic input to master_pcm_link_prepare.py.
        rng = np.random.default_rng(np.random.SeedSequence([20261206, seed]))
        theta = rng.normal(mu, 1, 500)
        b = np.linspace(-1, 1, 8)[:, None] + [-0.8, 0, 0.8]
        p = softmax(
            theta[:, None, None] * np.arange(4)[None, None, :]
            - np.pad(np.cumsum(b, axis=1), ((0, 0), (1, 0)))[None, :, :],
            axis=2,
        )
        responses = (rng.uniform(size=(500, 8, 1)) > np.cumsum(p, axis=2)).sum(2).astype(float)
        for model in ("PCM", "GRM", "GPCM"):
            outcome = link.archived_pcm_form(form) if model == "PCM" else link.archived_poly_form(model, form)
            packet = link.sampling_packet(outcome, responses, list(x))
            if model != "PCM":
                assert "identical archived point" in packet["source_note"]
            save(model, packet)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
