"""Post-registration acceptance checks; original frozen scripts stay unchanged.

From the repository root, with PYTHONPATH=.:validation/polytomous_local_fit:
  python validation/polytomous_local_fit/sx2_conditional_validation.py check ARCHIVE
  python validation/polytomous_local_fit/sx2_conditional_validation.py practical NEW_OUTPUT.csv.gz
The practical command is for future verification, not a replacement of archived runs.
"""
import argparse
import gzip
import json
import math
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

MCSE_LIMIT = .004
SD_LIMIT = .012
TIME_LIMIT = 30.


def mcse_failures(folder):
    """Additional registered full-chain criterion in sections 13 and 16."""
    failures = []
    for stage in ("F3", "F4"):
        path = Path(folder) / f"{stage}.json"
        try:
            tables = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(tables, list) or len(tables) != 2:
                raise ValueError("expected two designs")
            for t in tables:
                se = t["0.05"]["se"]
                if not isinstance(se, (int, float)) or isinstance(se, bool) or not math.isfinite(se) or not 0 <= se <= MCSE_LIMIT:
                    failures.append(f"{stage} {t['design']}: invalid or above-limit MCSE {se!r} (limit {MCSE_LIMIT})")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            failures.append(f"{stage}: invalid or missing record: {exc}")
    return failures


def check(folder):
    import sx2_conditional_simulation as frozen

    failures = frozen.check(folder)
    extra = mcse_failures(folder)
    for message in extra:
        print("FAILED", message)
    return failures + len(extra)


def practical_failures(seconds, deviations):
    """Apply the original practical limits before display rounding."""
    failures = []
    for model in ("PCM", "RSM"):
        times = seconds.get(model, ())
        if len(times) != 3 or any(not math.isfinite(t) or not 0 <= t <= TIME_LIMIT for t in times):
            failures.append(f"{model}: invalid or above-limit timings {times!r} (limit {TIME_LIMIT} s)")
    if len(deviations) != 49 or any(not math.isfinite(s) or not 0 <= s <= SD_LIMIT for s in deviations):
        failures.append(f"invalid or above-limit seed deviations (49 required; limit {SD_LIMIT})")
    return failures


def practical(output):
    """Use the frozen inputs, seeds, estimator and statistic, enforcing exit status."""
    import numpy as np
    import sx2_conditional_practical as frozen

    # Never overwrite a historical result (including through a symlink).
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    seeds, seconds, deviations, lines = 300, {}, [], []
    print(f"Python {platform.python_version()}, numpy {np.__version__}, {platform.machine()}, one process per time measurement")
    print(f"{seeds} streams; {frozen.length(9)} tables below 10 items, else {frozen.length(10)}; {frozen.STEPS} moves between them")
    invalid = False
    for model in ("PCM", "RSM"):
        case = frozen.data(model, 40, 5, 5000, "centred", 1.)
        seconds[model] = []
        for run in range(3):
            start = time.perf_counter()
            frozen.test(*case, [20301005, run])
            seconds[model].append(time.perf_counter() - start)
        print(f"{model}: {seconds[model]!r} s", flush=True)
    with Pool() as pool:
        for at, (name, design) in enumerate({**frozen.CASES, **frozen.NEW}.items()):
            case = frozen.data(*design)
            p = np.array(pool.map(frozen.one, [(case, [20301004, at, s]) for s in range(seeds)], chunksize=5))
            if p.shape != (seeds, design[1] + 1) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                invalid = True
            sd = p.std(0, ddof=1)
            deviations.extend(sd.tolist())
            lines.extend(f"{name},{s}," + ",".join(f"{v:.17g}" for v in row) for s, row in enumerate(p))
            print(f"{name}: seed standard deviations {sd.tolist()!r}", flush=True)
    with output.open("xb") as f, gzip.GzipFile("", "wb", mtime=0, fileobj=f) as g:
        g.write(("\n".join(lines) + "\n").encode())
    failures = practical_failures(seconds, deviations)
    if invalid:
        failures.append("invalid practical p-values or dimensions")
    for message in failures:
        print("FAILED", message)
    print("Practical criteria:", "FAIL" if failures else "PASS")
    return len(failures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "practical"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    return int(bool(check(args.path) if args.mode == "check" else practical(args.path)))


if __name__ == "__main__":
    sys.exit(main())
