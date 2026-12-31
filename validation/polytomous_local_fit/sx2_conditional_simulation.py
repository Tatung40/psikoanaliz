"""Error rate and power of the conditional S-X2 test with the engine of the application.

Every sample runs the complete procedure: responses, calibration, pooling, S-X2, chain. The stages, seeds and criteria are fixed
in SX2_CONDITIONAL_TEST.md, sections 7, 9, 13 and 16. A result counts as a rejection when p <= .05.
The records of the stages A to L, F, F2, power and power2 belong to the commits named there. There the designs of a stage could
share random numbers; now every design, sample and purpose has its own stream (SeedSequence with the key stage, design, sample).
Usage, from the repository root, with PYTHONPATH=.:validation/polytomous_local_fit
  python validation/polytomous_local_fit/sx2_conditional_simulation.py STAGE OUTPUT.json [SAMPLES]     also writes OUTPUT.csv.gz, p of every sample
  python validation/polytomous_local_fit/sx2_conditional_simulation.py check FOLDER
"""
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import beta

import sx2_simulation as original
from core import local_fit_models as models
from core import local_fit_statistics as statistics
from core.local_fit_sx2_conditional import length, own, test, without
from core.local_fit_sx2_reference import Reference, tail

SHORT, FIRST = (100, 4), (2000, 4)                         # tables and moves between them: error rate; application, first registration
SECOND = (None, 2)                                         # application, second registration: core.local_fit_sx2_conditional.length
THIRD, ITEMS = (None, 2), (200, 2)                        # third registration: application; stage "items", all chains
BOTH = ("RSM", "PCM")


def latent(g, kind, n):
    """Standardized latent values: normal, skewed (chi-square with 3 df) or two separate groups."""
    if kind == "skewed latent":
        return (g.chisquare(3, n) - 3) / 6 ** .5
    if kind == "two groups":
        return np.where(g.random(n) < .3, 1.4, -.6) + .4 * g.normal(size=n)
    return g.normal(size=n)


def parameters(g, model, items, k, shape, sd):
    if shape != "random":
        return original.truth(model, items, k, shape, sd)
    curves, v = original.truth(model, items, k, "centred", sd)                  # new parameters for every sample
    if model == "RSM":
        return curves, np.r_[np.log(sd), v[1:items + 1] + g.normal(0, .5, items), v[items + 1:] + g.normal(0, .4, k - 2)]
    return curves, np.r_[np.log(sd), v[1:] + g.normal(0, .5, len(v) - 1)]


def change(P, z, sd, misfit, item=3):
    """The item (number 4 unless given) does not follow the model."""
    p, code = P[item], np.arange(P[item].shape[1])
    if misfit == "noise":
        return .7 * p + .3 / len(code)
    d = np.log(p / p[:, :1]) - np.outer(sd * z, code)
    if misfit == "steps":                                  # step pattern of the item reversed, location kept
        d = 2 * code * d[:, -1:] / code[-1] - d
    q = np.exp(np.outer(sd * z, code) * {"slope 2": 2., "slope 0.5": .5, "steps": 1.}[misfit] + d)
    return q / q.sum(1, keepdims=True)


def sample(task):
    design, seed, at, number, (tables, steps), limit = task
    model, items, k, persons, shape, sd, gap = design[:7]
    kind, misfit = design[7] if len(design) > 7 else "normal", design[8] if len(design) > 8 else ""
    g = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(at, number, 0)))
    curves, v = parameters(g, model, items, k, shape, sd)
    z = latent(g, kind, persons)
    P = curves.probabilities(v, z)
    if misfit:
        for item in (3, 5) if misfit.startswith("two ") else (3,):
            P[item] = change(P, z, sd, misfit.removeprefix("two "), item)
    x = np.column_stack([(g.random(persons)[:, None] > p.cumsum(1)[:, :-1]).sum(1) for p in P]).astype(float)
    if gap:
        x[g.random(x.shape) < gap] = np.nan
    whole = np.isfinite(x).all(1)
    single = limit == "items"
    out = np.full((items, 5 if single else 2), np.nan)     # p of the conditional test, p of the weighted chi-square limit
    if any(len(np.unique(x[whole, j])) < curves.K[j] for j in range(items)):
        return out
    try:
        fit = models.fit(x, model, curves.K)
        z, w = models.grid(fit["nodes"])
        rows = statistics.sx2(x[whole], fit["curves"].probabilities(fit["v"], z), w, [0] * items)
    except ValueError:
        return out
    chain = [seed, at, number, 1]
    out[:, 0], common, _ = test(x[whole], model, curves.K, [r["groups"] for r in rows], chain, tables, steps)
    if single:                                             # p of the single items, common p, p of "at most one item deviates"
        out[:, 3] = common
        out[:, 2], out[:, 4] = own(out[:, 0], common, *without(x[whole], model, curves.K, chain, tables))
    elif limit:
        try:
            reference = Reference(fit, rows[0]["observed"].sum(1), x[~whole & np.isfinite(x).any(1)])
            out[:, 1] = [tail(r["stat"], reference.weights(i, r["groups"])) if r["groups"] else np.nan for i, r in enumerate(rows)]
        except statistics.Unavailable:
            pass
    return out


def items_summary(design, r):
    """Stage "items": rejections at .05 per item before and after the correction, and of the two hypotheses for the whole test."""
    done = np.isfinite(r[:, 0, 0])
    before, after = (np.where(np.isfinite(r[done][:, :, c]), r[done][:, :, c], 1.) <= .05 + 1e-12 for c in (0, 2))
    several = r[done][:, 0, 4] <= .05 + 1e-12
    after = after & ~several[:, None]                      # the application gives no p for single items then
    changed = [] if len(design) < 9 or not design[8] else [3, 5] if design[8].startswith("two ") else [3]
    others = [i for i in range(design[1]) if i not in changed]
    return dict(design=list(design), samples=len(r), not_calibrated=int((~done).sum()), changed=changed, before=before.sum(0).tolist(), after=after.sum(0).tolist(),
                any_other_before=int(before[:, others].any(1).sum()), any_other_after=int(after[:, others].any(1).sum()),
                common=int((r[done][:, 0, 3] <= .05 + 1e-12).sum()), more_than_one=int(several.sum()))


def summary(design, r):
    done = np.isfinite(r[:, :, 0]).any(1)
    p, q = r[done, :, 0], r[done, :, 1]
    seen, items = np.isfinite(p), p.shape[1]
    table = dict(design=list(design), samples=len(r), not_calibrated=int((~done).sum()), not_evaluable=float((~seen).mean()))
    for alpha in (.01, .05, .10):
        hit = np.where(seen, p <= alpha + 1e-12, np.nan)
        each, n, y = np.nanmean(hit, 1), seen.sum(0), np.nansum(hit, 0)
        table[str(alpha)] = dict(rate=float(np.nanmean(hit)), se=float(each.std(ddof=1) / len(each) ** .5), items=np.nanmean(hit, 0).round(4).tolist(),
                                 item_upper=float(beta.ppf(1 - .05 / items, y + 1, np.maximum(n - y, 1e-9)).max()))
    if np.isfinite(q).any():
        table["limit"] = dict(rate=float(np.nanmean(np.where(np.isfinite(q), q <= .05, np.nan))), items=np.nanmean(np.where(np.isfinite(q), q <= .05, np.nan), 0).round(4).tolist())
    return table


def designs(stage):
    """(samples, (tables, moves between them), limit, designs)"""
    if stage in ("A", "B", "C", "D"):                      # the original designs of SX2_NULL_DISTRIBUTION.md
        return dict(A=6000, B=1000, C=1500, D=400)[stage], SHORT, False, original.designs(stage)
    if stage == "H":                                       # held out: new lengths, categories, parameters and latent distributions
        return 6000, SHORT, True, [
            ("RSM", 5, 3, 100, "centred", 1., 0.), ("PCM", 5, 3, 100, "centred", 1., 0.),
            ("RSM", 3, 3, 200, "centred", 1., 0.), ("PCM", 3, 4, 400, "centred", 1., 0.),
            ("RSM", 6, 4, 500, "random", 1., 0., "skewed latent"), ("PCM", 6, 4, 500, "random", 1., 0., "skewed latent"),
            ("RSM", 7, 5, 2000, "centred", 1., 0., "two groups"), ("PCM", 7, 3, 2000, "centred", 1., 0., "two groups"),
            ("RSM", 15, 3, 400, "spread", 1., 0., "skewed latent"), ("PCM", 12, 0, 800, "random", 1.5, 0., "two groups"),
            ("RSM", 6, 7, 1500, "random", 1., 0.), ("PCM", 6, 7, 1500, "random", 1., 0.)]
    if stage == "L":                                       # held out: large tables
        return 400, SHORT, False, [("RSM", 60, 3, 3000, "centred", 1., 0.), ("PCM", 60, 4, 800, "centred", 1., 0.),
                                   ("RSM", 5, 4, 20000, "centred", 1., 0.), ("PCM", 5, 4, 20000, "centred", 1., 0.)]
    if stage in ("F", "F2"):                               # chain of the application at full length
        return 1500, FIRST if stage == "F" else SECOND, False, [(m, 6, 4, 500, "random", 1., 0.) for m in BOTH]
    if stage in ("C3", "C4"):                                      # the four designs of stage C that shared random numbers in pairs
        return 1500, (100, 2), False, [(m, 8, 4, 1000, shape, 1., 0.) for m in BOTH for shape in ("spread", "skewed")]
    if stage in ("F3", "F4"):
        return 750, THIRD, False, [(m, 6, 4, 500, "random", 1., 0.) for m in BOTH]
    if stage in ("items", "items4"):                       # the seven designs of the power stage, no deviating item, two deviating items
        return 500, ITEMS, "items", designs("power")[3] + [(m, 8, 4, 800, "centred", 1., 0., "normal", "") for m in BOTH] + \
            [(m, 8, 4, 800, "centred", 1.2, 0., "normal", "two slope 0.5") for m in BOTH]
    if stage in ("power", "power2"):
        return 300, FIRST if stage == "power" else SECOND, True, [(m, 10, 4, 1000, "centred", 1., 0., "normal", "slope 2") for m in BOTH] + \
            [(m, 8, 4, 800, "centred", 1.2, 0., "skewed latent", e) for m in BOTH for e in ("slope 0.5", "noise")] + \
            [("RSM", 8, 4, 800, "centred", 1.2, 0., "normal", "steps")]
    raise ValueError(stage)


def raw(path, results):
    """p of every sample, one line per design and sample: p of the items, for the stage of the items also p of the single items
    (without the gate), common p and p of "at most one item deviates". Empty: no result."""
    lines = []
    for at, r in results:
        for number, one in enumerate(r):
            values = np.r_[one[:, 0], one[:, 2], one[0, 3:]] if one.shape[1] == 5 else one[:, 0]
            lines.append(f"{at},{number}," + ",".join("" if np.isnan(v) else f"{v:.6g}" for v in values))
    with open(path, "wb") as f, gzip.GzipFile("", "wb", mtime=0, fileobj=f) as g:
        g.write(("\n".join(lines) + "\n").encode())


def comparisons(tables):
    """Number of rates that are compared with .05: items that follow the model, "at most one item deviates", common p."""
    return sum(t["design"][1] - len(t["changed"]) + 1 + (not t["changed"]) for t in tables if len(t["changed"]) < 2)


def check_items(tables, simultaneous, show=True):
    """Criteria for the single items. A rate is above .05 when its exact lower limit is. simultaneous: the limits together have the
    error .05 (section 16). Otherwise the limits registered in section 13: .05 divided by the number of designs and, for items, by
    their number. Those have the error .087 together, not .05 as stated there (section 15)."""
    found, share, worst = [], .05 / (comparisons(tables) if simultaneous else len(tables)), 0.
    for t in tables:
        n, J, name, other = t["samples"] - t["not_calibrated"], t["design"][1], " ".join(map(str, t["design"])), [i for i in range(t["design"][1]) if i not in t["changed"]]
        low = lambda y, a: float(beta.ppf(a, y, n - y + 1)) if y else 0.
        before, after = (np.array(t[k])[other] / n for k in ("before", "after"))
        n and show and print(f"  {name}: other items rejected {before.mean():.3f} (largest {before.max():.3f}), corrected {after.mean():.3f} ({after.max():.3f}); any of them {t['any_other_before'] / n:.3f}, "
              f"corrected {t['any_other_after'] / n:.3f}; changed item {[round(t['before'][i] / n, 3) for i in t['changed']]}, corrected {[round(t['after'][i] / n, 3) for i in t['changed']]}; "
              f"common p {t['common'] / n:.3f}; more than one item {t['more_than_one'] / n:.3f}; refused {t['not_calibrated']}")
        if len(t["changed"]) < 2:
            single = share if simultaneous else share / J
            worst = max([worst, low(t["more_than_one"], share)] + [low(t["after"][i], single) for i in other] + [low(t["common"], share)] * (not t["changed"]))
            found += [f"{name}: item {i + 1} above .05" for i in other if low(t["after"][i], single) > .05]
            found += [f"{name}: 'at most one item' rejected above .05"] * (low(t["more_than_one"], share) > .05)
        if len(t["changed"]) == 1:                         # refused samples count as not rejected
            hits = t["after"][3]
            found += [f"{name}: misfit not detected after the correction"] * (not (hits and beta.ppf(.025, hits, t["samples"] - hits + 1) > .10))
        if not t["changed"]:
            found += [f"{name}: common p rejected above .05"] * (low(t["common"], share) > .05)
    print(f"  {comparisons(tables)} comparisons with .05, {'error .05 for all together' if simultaneous else 'limits of section 13'}: largest lower limit {worst:.4f}")
    return found


def check(folder):
    """Applies the criteria of the protocol to the recorded results; prints every violation and returns their number."""
    failures = 0
    for stage in SEEDS:
        if not (Path(folder) / f"{stage}.json").exists():
            print(f"stage {stage}: not run")
            failures += 1
            continue
        tables, found = json.loads((Path(folder) / f"{stage}.json").read_text(encoding="utf-8")), []
        if [t["design"] for t in tables] != [list(d) for d in designs(stage)[3]] or any(t["samples"] != designs(stage)[0] for t in tables):
            found.append("designs or numbers of samples differ from the protocol")
        if stage.startswith("items"):
            found += check_items(tables, stage != "items")
            if stage == "items":
                late = check_items(tables, True, show=False)
                print("  analysis after the registration, error .05 for all comparisons together:", "; ".join(late) or "no rate above .05")
            failures += len(found)
            print("\n".join("FAILED " + f for f in found) or f"stage {stage}: all criteria hold")
            continue
        for t in tables:
            q, name = t["0.05"], " ".join(map(str, t["design"]))
            low, high = q["rate"] - 1.96 * q["se"], q["rate"] + 1.96 * q["se"]
            found += [f"{name}: {t['not_evaluable']:.4f} without a result"] * (t["not_evaluable"] > .01)
            if stage.startswith("power"):                  # refused samples count as not rejected
                hits = round(q["items"][3] * (t["samples"] - t["not_calibrated"]))
                bound = beta.ppf(.025, hits, t["samples"] - hits + 1) if hits else 0.
                print(f"  {name}: item 4 rejected in {hits} of {t['samples']}, lower limit {bound:.3f}; limit distribution {t['limit']['items'][3]:.3f}")
                found += [f"{name}: misfit not detected"] * (not bound > .10)
                continue
            if stage in ("A", "H"):
                found += [f"{name}: upper limit of an item {q['item_upper']:.4f}"] * (q["item_upper"] > .07)
                found += [f"{name}: standard error {q['se']:.4f}"] * (q["se"] > .004)
            found += [f"{name}: lower limit {low:.4f}"] * (low < .03)
            found += [f"{name}: interval {low:.4f} to {high:.4f} outside .04 to .06"] * (low > .06 or high < .04)
        if not stage.startswith("power"):
            rate, se = np.mean([t["0.05"]["rate"] for t in tables]), np.sum([t["0.05"]["se"] ** 2 for t in tables]) ** .5 / len(tables)
            print(f"stage {stage}: {len(tables)} designs, mean rate {rate:.4f}, 95% interval {rate - 1.96 * se:.4f} to {rate + 1.96 * se:.4f}, "
                  f"largest upper limit of an item {max(t['0.05']['item_upper'] for t in tables):.4f}, refused {sum(t['not_calibrated'] for t in tables)} of {sum(t['samples'] for t in tables)}")
            found += [f"stage {stage}: mean rate outside .04 to .06"] * (not (rate - 1.96 * se >= .04 and rate + 1.96 * se <= .06))
            if stage in ("A", "H"):
                found += [f"stage {stage}: mean rate {rate:.4f} outside .048 to .052"] * (not .048 <= rate <= .052)
        failures += len(found)
        print("\n".join("FAILED " + f for f in found) or f"stage {stage}: all criteria hold")
    return failures


SEEDS = dict(A=20280101, B=20280102, C=20280103, D=20280104, H=20280105, L=20280106, F=20280107, power=20280108, F2=20280307, power2=20280308,   # F2, power2: second registration
             C3=20290501, F3=20290502, items=20290503,                       # third registration
             C4=20301001, F4=20301002, items4=20301003)                      # fourth registration


if __name__ == "__main__":
    stage, path = sys.argv[1:3]
    if stage == "check":
        sys.exit(check(path) > 0)
    seed = SEEDS.get(stage)
    if stage.startswith("pilot-"):                         # development only
        stage, seed = stage[6:], 20270301
    n, tables, limit, which = designs(stage)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else n
    out, every = [], []
    with Pool() as pool:
        for at, design in enumerate(which):
            start = time.time()
            r = np.array(pool.map(sample, [(design, seed, at, s, tables, limit) for s in range(n)], chunksize=2))
            every.append((at, r))
            raw(Path(path).with_suffix(".csv.gz"), every)
            if limit == "items":
                out.append(dict(items_summary(design, r), tables=tables[0], steps=tables[1]))
                print(out[-1], f"{time.time() - start:.0f} s", flush=True)
                Path(path).write_text(json.dumps(out, indent=1), encoding="utf-8")
                continue
            t = dict(summary(design, r), tables=tables[0] or length(design[1]), steps=tables[1])
            out.append(t)
            q = t["0.05"]
            print(*design, f"| {q['rate']:.4f} ({q['se']:.4f}) items {min(q['items']):.3f}-{max(q['items']):.3f} upper {q['item_upper']:.4f} item4 {q['items'][min(3, len(q['items']) - 1)]:.3f}"
                  f" | .01: {t['0.01']['rate']:.4f} .10: {t['0.1']['rate']:.4f} | refused {t['not_calibrated']} no p {t['not_evaluable']:.4f}",
                  f"| limit {t['limit']['rate']:.4f} item4 {t['limit']['items'][min(3, len(q['items']) - 1)]:.3f} max {max(t['limit']['items']):.3f}" if "limit" in t else "", f"| {time.time() - start:.0f} s", flush=True)
            Path(path).write_text(json.dumps(out, indent=1), encoding="utf-8")
