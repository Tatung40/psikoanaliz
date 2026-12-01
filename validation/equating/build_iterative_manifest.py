"""Build iterative_evidence_paths.json: archived-evidence float leaves whose value depends on an iterative scipy solver
(minimize / minimize_scalar / least_squares / brentq / fminbound). Each compare script is run twice through
iterative_dependency_probe.py, plainly and with every solver output perturbed by a relative 1e-9; a leaf is iterative
iff it moves. Leaves that stay bit-identical are closed-form and keep the strict 1e-12 reproducibility bound.
Usage: python validation/equating/build_iterative_manifest.py  (no R, no estimation beyond the archived compare scripts)."""
import json, os, subprocess, sys
from pathlib import Path
EQ = Path(__file__).resolve().parent
RUNS = {"irt": "r_reference_run_46173780153.txt", "gap": "r_reference_gap_run_46183580176.txt"}


def leaves(o, p="evidence"):
    if isinstance(o, dict):
        for k, v in o.items(): yield from leaves(v, f"{p}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from leaves(v, f"{p}[{i}]")
    else: yield p, o


def run(name, perturb):
    env = dict(os.environ, PERTURB="1" if perturb else "0")
    out = subprocess.run([sys.executable, "-W", "ignore", str(EQ / "iterative_dependency_probe.py"), str(EQ / f"compare_{name}.py"),
                          str(EQ / RUNS[name])], capture_output=True, text=True, check=True, env=env).stdout
    return dict(leaves(json.loads(out)))


if __name__ == "__main__":
    manifest = {"method": __doc__.split("\n")[0], "perturbation": "relative 1e-9 (+1e-12) on every iterative solver output",
                "bounds": {"iterative": 1e-8, "closed_form": 1e-12}, "paths": {}}
    for name in RUNS:
        base, pert = run(name, False), run(name, True)
        assert base.keys() == pert.keys()
        manifest["paths"][name] = sorted(k for k, v in base.items() if isinstance(v, float) and v != pert[k])
        manifest.setdefault("strict_float_leaves", {})[name] = sum(isinstance(v, float) and v == pert[k] for k, v in base.items())
    (EQ / "iterative_evidence_paths.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print({k: len(v) for k, v in manifest["paths"].items()}, manifest["strict_float_leaves"])
