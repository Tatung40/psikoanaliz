"""Local dependence and item fit for polytomous models: R reference values, exact enumeration, invariances and refusals."""
import importlib
import json
from fractions import Fraction
from math import factorial, prod
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, softmax
from scipy.stats import chi2

from core import local_fit
from core import local_fit_models as models
from core import local_fit_polytomous as L
from core import local_fit_sx2_conditional as conditional
from core import local_fit_statistics as S
from core.local_fit_sx2_reference import Reference, tail
from validation.polytomous_local_fit import multiprecision
from validation.polytomous_local_fit.fixtures import responses

ARCHIVE = json.loads((Path(__file__).resolve().parents[1] / "validation/polytomous_local_fit/reference_values.json").read_text())


def data(rows):
    return np.array([[np.nan if v == "." else float(v) for v in row] for row in rows])


def curves(case):
    """Category probabilities at the archived parameters, written out again here."""
    z, w = models.grid(case["nodes"])
    P = []
    for s, d in zip(np.split(np.array(case["slope"]), np.cumsum(case["K"])[:-1]), np.split(np.array(case["intercept"]), np.cumsum(case["K"])[:-1])):
        eta = np.outer(z, s) + d
        if case["model"] == "GRM":
            above = np.column_stack([np.ones(len(z)), expit(eta[:, 1:]), np.zeros(len(z))])
            P.append(above[:, :-1] - above[:, 1:])
        else:
            P.append(softmax(eta, axis=1))
    return w, P


def compare(case, x, P, w, tolerance):
    r, ordered = case["mirt"], case["model"] != "NRM"
    pairs = S.local_dependence(x, P, w, ordered)
    close = lambda a, b: np.testing.assert_allclose(np.asarray(a, float), np.array(b, float), rtol=tolerance, atol=tolerance)
    close([p["X2"] for p in pairs], r["X2"])
    close([p["G2"] for p in pairs], r["G2"])
    close([p["p_X2"] for p in pairs], r["p"])
    close(np.abs([p["V"] for p in pairs]), np.abs(r["V"]))
    if not ordered:
        return
    close([p["V"] for p in pairs], r["V"])
    whole = x[np.isfinite(x).all(1)]
    fit = S.sx2(whole, P, w, case["K"])
    close([f["stat"] for f in fit], r["sx2"])
    # R mirt counts one parameter too many for the RSM items after the first one (README.md)
    extra = np.arange(len(P)) > 0 if case["model"] == "RSM" else np.zeros(len(P), bool)
    assert [f["df"] for f in fit] == [int(v) + int(e) for v, e in zip(r["sx2_df"], extra)]
    close([f["p"] for f, e in zip(fit, extra) if not e], [v for v, e in zip(r["sx2_p"], extra) if not e])
    close([f["rmsea"] for f, e in zip(fit, extra) if not e], [v for v, e in zip(r["rmsea"], extra) if not e])


@pytest.mark.parametrize("name", ARCHIVE["cases"])
def test_statistics_equal_r_mirt_at_the_same_parameters(name):
    case = ARCHIVE["cases"][name]
    w, P = curves(case)
    compare(case, data(case["data"]), P, w, 1e-9)


@pytest.mark.parametrize("name", ARCHIVE["cases"])
def test_complete_analysis_equals_r_mirt(name):
    case = ARCHIVE["cases"][name]
    x = pd.DataFrame(data(case["data"]), columns=[f"I{j + 1}" for j in range(len(case["K"]))])
    out = L.run(x, case["model"], complete_cases=True)
    assert out["fit"]["loglik"] == pytest.approx(case["loglik"], abs=1e-6)
    w, P = L.probabilities(out)
    compare(case, x.to_numpy(), P, w, 2e-5)
    if case["model"] != "NRM":
        q = out["q3"]["q3"].to_numpy()[np.triu_indices(len(P), 1)]
        np.testing.assert_allclose(q, case["mirt"]["Q3"], atol=1e-6)
        np.testing.assert_allclose(out["q3"]["adjusted"].to_numpy()[np.triu_indices(len(P), 1)], q - q.mean(), atol=1e-14)


@pytest.mark.parametrize("model", ARCHIVE["binary"])
def test_binary_ld_equals_r_mirt(model):
    case = ARCHIVE["binary"][model]
    x = pd.DataFrame(data(case["data"]), columns=[f"I{j + 1}" for j in range(6)])
    w, P = L.binary_probabilities(pd.DataFrame({k: case[k] for k in "abcd"}))
    rows = S.local_dependence(x.to_numpy(), P, w)
    for key in ("X2", "G2", "V"):
        np.testing.assert_allclose([r[key] for r in rows], case["mirt"][key], rtol=1e-10, atol=1e-10)
    table = L.binary_ld(x, pd.DataFrame({k: case[k] for k in "abcd"}))["pairs"]
    assert (table["Serbestlik derecesi"] == 1).all()


@pytest.mark.parametrize("model", multiprecision.CASES)
def test_expectations_equal_the_enumeration_of_every_pattern(model):
    assert max(multiprecision.check(model).values()) < 1e-11


# ------------------------------------------------------------------ definitions
def test_gamma_by_counting_pairs():
    O = np.array([[4, 1, 0], [2, 5, 3], [0, 2, 6.]])
    up = down = 0.
    for (a, b), n in np.ndenumerate(O):
        for (c, d), m in np.ndenumerate(O):
            up, down = up + n * m * ((c - a) * (d - b) > 0) / 2, down + n * m * ((c - a) * (d - b) < 0) / 2
    assert S._gamma(O) == pytest.approx((up - down) / (up + down), abs=1e-14)


def test_pooled_cells_are_a_partition_with_the_minimum_expected_frequency():
    x = responses("GRM", (500, (4, 5, 4, 3, 5), (.8, 2.5), 1.2, 0., 0.), 5)
    fit = models.fit(x, "GRM", [4, 5, 4, 3, 5])
    z, w = models.grid(fit["nodes"])
    for r in S.sx2(x, fit["curves"].probabilities(fit["v"], z), w, [4, 5, 4, 3, 5]):
        members = [m for g in r["groups"] for _, _, cell in g for m in cell]
        assert len(members) == len(set(members))
        for g in r["groups"]:
            for o, e, cell in g:
                assert e >= 1 and o == sum(r["observed"][m] for m in cell) and e == pytest.approx(sum(r["expected"][m] for m in cell))
        assert r["df"] == sum(len(g) - 1 for g in r["groups"]) - r["observed"].shape[1]
        assert r["p"] == pytest.approx(chi2.sf(r["stat"], r["df"]))
        used = r["observed"][1:-1].sum()
        assert sum(o for g in r["groups"] for o, _, _ in g) == used                # no person is lost by pooling


def test_total_score_distribution_and_expectations_add_up():
    x = responses("GPCM", (400, (3, 4, 2, 5), (.8, 1.6), 0., 0., 0.), 11)
    fit = models.fit(x, "GPCM", [3, 4, 2, 5])
    z, w = models.grid(fit["nodes"])
    P = fit["curves"].probabilities(fit["v"], z)
    total, rest = S.score_distributions(P)
    np.testing.assert_allclose(total.sum(0), 1, atol=1e-13)
    for i in range(4):
        np.testing.assert_allclose(S.expected_by_score(P, w, i, total, rest).sum(1), 1, atol=1e-12)


@pytest.mark.parametrize("model,parameters", [("GRM", 14), ("GPCM", 14), ("PCM", 11), ("RSM", 7), ("NRM", 20)])
def test_number_of_parameters(model, parameters):
    x = responses(model, (600, (4, 4, 4, 4) if model == "RSM" else (3, 5, 4, 2), (.9, 1.6), 0., 0., 0.), 21)
    fit = L.run(pd.DataFrame(x), model)["fit"]
    assert fit["parameters"] == parameters and fit["score"] <= models.SCORE_TOLERANCE


# ------------------------------------------------------------------ invariance
def test_nominal_calibration_reaches_the_maximum_of_the_minimal_example():
    """validation/polytomous_local_fit/nrm_calibration.R: three identified forms in base R; R mirt stops 0.59 below this maximum."""
    slope = {"separated": [[0, .6, 1.4], [0, .9, 1.8], [0, .4, 1.2], [0, .8, 1.6]],
             "nearly_equal": [[0, 1.2, .02], [0, .9, 1.8], [0, 1.4, -.02], [0, .8, 1.6]]}
    intercept = np.array([[0, .5, -.2], [0, .3, .1], [0, -.2, .2], [0, .4, -.3]])
    z = np.linspace(-6, 6, 61); w = np.exp(-z * z / 2); w /= w.sum()
    pattern = np.stack(np.meshgrid(*[range(3)] * 4, indexing="ij"), -1).reshape(-1, 4)
    text = (Path(multiprecision.__file__).parent / "EVIDENCE_nrm_calibration.txt").read_text(encoding="utf-8")
    for name, a in slope.items():
        P = softmax(np.array(a)[:, None] * z[None, :, None] + intercept[:, None], axis=2)
        n = np.round(1000 * np.prod([P[j][:, pattern[:, j]] for j in range(4)], axis=0).T @ w).astype(int)
        reference = float(text.split(name + ":")[1].split("log-likelihood")[1].split()[0])
        fit = L.run(pd.DataFrame(np.repeat(pattern, n, axis=0), columns=list("abcd")), "NRM")["fit"]
        assert fit["loglik"] == pytest.approx(reference, abs=1e-8)


def test_nominal_results_do_not_depend_on_the_labels():
    x = pd.DataFrame(responses("NRM", (700, (4, 3, 4, 5), (1., 1.), 0., .05, 0.), 31), columns=list("PQRS"))
    rng = np.random.default_rng(1)
    y = pd.DataFrame({c: x[c].map(dict(enumerate(rng.permutation(list("ABCDE")[:int(x[c].max()) + 1])))) for c in x})
    one, two = (L.run(d, "NRM")["ld"]["pairs"].set_index(["Madde 1", "Madde 2"]).sort_index() for d in (x, y))
    np.testing.assert_allclose(one.to_numpy(float), two.to_numpy(float), rtol=1e-6)


@pytest.mark.parametrize("model", ["GRM", "GPCM", "PCM", "RSM"])
def test_reversed_scoring_gives_the_same_diagnostics(model):
    K = 4
    x = pd.DataFrame(responses(model, (600, (K,) * 6, (.8, 1.6), 0., 0., 0.), 41), columns=list("abcdef"))
    one, two = L.run(x, model), L.run(K - 1 - x, model)
    for key in ("q3", "ld"):
        a, b = (o[key]["pairs"].set_index(["Madde 1", "Madde 2"]).sort_index().to_numpy(float) for o in (one, two))
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_order_of_items_does_not_matter():
    x = pd.DataFrame(responses("GRM", (500, (3, 5, 2, 4, 4), (.8, 1.8), 0., 0., 0.), 51), columns=list("abcde"))
    one, two = L.run(x, "GRM"), L.run(x[list("ecadb")], "GRM")
    a, b = (o["sx2"]["items"].set_index("Madde").sort_index().to_numpy(float) for o in (one, two))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)


# ------------------------------------------------------------------ S-X2 of the PCM and the RSM: jointly estimated parameters
def limit_by_enumeration(curves, v, persons, i, groups):
    """Weights of the limit from all response patterns and numerical derivatives; nothing of core.local_fit_sx2_reference."""
    from itertools import product
    X = np.array(list(product(*(range(k) for k in curves.K))))
    score, (z, w) = X.sum(1), models.grid(61)
    pattern = lambda t: np.prod([p[:, X[:, j]] for j, p in enumerate(curves.probabilities(t, z))], axis=0).T @ w
    P, h = pattern(v), 1e-3
    D = np.column_stack([(8 * (pattern(v + e) - pattern(v - e)) - pattern(v + 2 * e) + pattern(v - 2 * e)) / (12 * h) for e in h * np.eye(len(v))])
    sums = np.eye(len(persons))[score].T
    Ps, Ds = sums @ P, sums @ D
    U, q = D / P[:, None] - (Ds / Ps[:, None])[score], persons[score] * P / Ps[score]
    information = (U * q[:, None]).T @ U + persons.sum() * (Ds / Ps[:, None]).T @ Ds
    M = np.array([[(s, x) in cell[2] for s, x in zip(score, X[:, i])] for g in groups for cell in g], float)
    E, share, L = M @ q, (M * (P / Ps[score])) @ sums.T, M @ (q[:, None] * U)
    C = np.diag(E) - (share * persons) @ share.T - L @ np.linalg.solve(information, L.T)
    values = np.linalg.eigvalsh(C / np.sqrt(np.outer(E, E)))
    return values[values > 1e-9]


@pytest.mark.parametrize("model,K,seed", [("RSM", (4, 4, 4, 4), 201), ("PCM", (3, 5, 2, 4), 202)])
def test_sx2_reference_equals_the_enumeration_of_every_pattern(model, K, seed):
    x = responses(model, (900, K, (1., 1.), .8, 0., 0.), seed)
    fit = models.fit(x, model, K)
    z, w = models.grid(fit["nodes"])
    rows = S.sx2(x, fit["curves"].probabilities(fit["v"], z), w, [0] * len(K))
    persons = np.bincount(x.sum(1).astype(int), minlength=sum(K) - len(K) + 1).astype(float)
    reference = Reference(fit, persons)
    for i, r in enumerate(rows):
        weights = reference.weights(i, r["groups"])
        np.testing.assert_allclose(weights, limit_by_enumeration(fit["curves"], fit["v"], persons, i, r["groups"]), atol=1e-8)
        assert len(weights) == r["df"] and 0 < weights[0] and weights[-1] <= 1 + 1e-12          # estimation removes no dimension
        used = r["df"] - weights.sum()
        assert 0 < used < K[i] and abs(used - round(used)) > .01                               # and is no whole number


def test_expected_table_of_the_rasch_family_does_not_depend_on_the_latent_distribution():
    for model, K in (("PCM", (3, 5, 2, 4)), ("RSM", (4, 4, 4))):
        curves, (z, w) = models.Curves(model, K), models.grid(61)
        v = np.random.default_rng(1).normal(0, .6, curves.size)
        table = lambda sd, weight: S.expected_by_score(curves.probabilities(np.r_[np.log(sd), v[1:]], z), weight, 1,
                                                       *S.score_distributions(curves.probabilities(np.r_[np.log(sd), v[1:]], z)))
        flat = np.exp(-abs(z - .4)) / np.exp(-abs(z - .4)).sum()
        np.testing.assert_allclose(table(.5, w), table(2., flat), atol=1e-13)


@pytest.mark.parametrize("r", [1, 2, 7, 60, 400])
def test_tail_of_the_weighted_sum(r):
    for p in (.999, .5, .05, 1e-6, 1e-40):
        x = chi2.isf(p, r)
        assert tail(x, np.ones(r)) == pytest.approx(chi2.sf(x, r), rel=1e-10)
        assert tail(3 * x, np.full(r, 3.)) == pytest.approx(chi2.sf(x, r), rel=1e-10)
    # two pairs of equal weights: closed form
    assert tail(5., [1., 1., .4, .4]) == pytest.approx((np.exp(-2.5) - .4 * np.exp(-6.25)) / .6, rel=1e-10)
    assert tail(0., np.ones(r)) == 1.
    with pytest.raises(S.Unavailable):
        tail(1., [1., 0.])


@pytest.mark.parametrize("model", ["GRM", "GPCM", "PCM", "RSM"])
def test_sx2_table_shows_the_reference_of_its_model(model):
    x = pd.DataFrame(responses(model, (500, (4,) * 5, (.9, 1.3), 0., .02, 0.), 211), columns=list("abcde"))
    out = L.run(x, model, complete_cases=True)
    table, (w, P) = out["sx2"]["items"], L.probabilities(out)
    rows = S.sx2(x.dropna().to_numpy(), P, w, [4] * 5)
    np.testing.assert_array_equal(table["S-X²"], [r["stat"] for r in rows])
    if model in ("GRM", "GPCM"):                                                             # the published rule, unchanged
        for column, key in (("Serbestlik derecesi", "df"), ("p", "p"), ("RMSEA", "rmsea")):
            np.testing.assert_array_equal(table[column], [r[key] for r in rows])
        return
    assert list(table) == ["Madde", "S-X²", "Beklenen S-X²", "p (model)"]                    # no df, no RMSEA and no FDR correction
    p, common, _ = conditional.test(x.dropna().to_numpy(), model, [4] * 5, [r["groups"] for r in rows], out["sx2"]["seed"])
    np.testing.assert_array_equal(table["p (model)"], p)
    assert out["sx2"]["tests"]["p"].tolist() == [common]
    cells = np.array([r["df"] + 4 for r in rows])
    assert (table["Beklenen S-X²"] < cells).all() and (table["Beklenen S-X²"] > cells - 4).all()


def test_a_missing_reference_keeps_the_statistic(monkeypatch):
    x = pd.DataFrame(responses("RSM", (400, (4,) * 5, (1., 1.), 0., 0., 0.), 221), columns=list("abcde"))
    def refuse(*_):
        raise S.Unavailable("neden")
    monkeypatch.setattr(L, "Reference", refuse)
    table = L.run(x, "RSM")["sx2"]["items"]
    assert np.isfinite(table["S-X²"]).all() and table["Beklenen S-X²"].isna().all()


# ------------------------------------------------------------------ conditional test of S-X2
SMALL = np.array([[0, 1, 0], [1, 0, 0], [0, 1, 1], [1, 1, 0], [2, 0, 0], [1, 1, 1], [0, 2, 1], [2, 1, 1], [2, 1, 2], [1, 2, 2], [0, 0, 2], [1, 0, 1]])


@pytest.mark.parametrize("model,exact", [("PCM", (.973576, .611935, .455923)), ("RSM", (.986100, .708197, .510791))])
def test_conditional_p_equals_the_complete_enumeration_in_base_r(model, exact):
    E = .6 + .15 * np.arange(7)[:, None] + .3 * np.arange(3)                                   # as in sx2_conditional_exact.R
    pools = [[[[0, E[s, k], frozenset({(s, k)})] for k in range(3) if 0 <= s - k <= 4] for s in range(1, 6)]] * 3
    p, _, values = conditional.test(SMALL, model, [3] * 3, pools, 3, 30000, 2)
    hit = values >= conditional.Statistic(SMALL.sum(1), [3] * 3, pools)(SMALL.T) - 1e-9
    se = hit.reshape(100, 300, 3).mean(1).std(0, ddof=1) / 10
    assert (abs(p - exact) < 4 * se).all() and (se < .006).all()


def test_length_of_the_chain_depends_only_on_the_number_of_items():
    assert [conditional.length(n) for n in (3, 9, 10, 60)] == [10000, 10000, 4000, 4000] and conditional.STEPS == 2
    pools = [[[[0, 1., frozenset({(s, k)})] for k in range(3) if 0 <= s - k <= 4] for s in range(1, 6)]] * 3
    first, second = (conditional.test(SMALL, "PCM", [3] * 3, pools, 5) for _ in range(2))
    assert first[2].shape == (10000, 3) and np.array_equal(first[2], second[2])                # same seed, same chain


@pytest.mark.parametrize("model,K", [("PCM", (3, 5, 2, 4, 4)), ("RSM", (4,) * 5)])
def test_chain_keeps_the_sufficient_statistics_the_estimates_and_the_cells(model, K):
    x = responses(model, (500, K, (1., 1.), 0., 0., 0.), 231).astype(int)
    chain = conditional.Tables(x, model, conditional.Draws(1))
    chain.move(40)
    y = chain.x.T.astype(int)
    count = lambda t: np.array([np.bincount(c, minlength=5) for c in t.T])
    assert (x != y).mean() > .2 and (x.sum(1) == y.sum(1)).all() and (x.sum(0) == y.sum(0)).all() and (count(x).sum(0) == count(y).sum(0)).all()
    assert (count(x) == count(y)).all() == (model == "PCM")                                    # free in the RSM: the shared steps are tested
    one, two = (models.fit(t.astype(float), model, K) for t in (x, y))
    assert np.array_equal(one["v"], two["v"]) and one["loglik"] == two["loglik"]               # bit for bit
    z, w = models.grid(one["nodes"])
    a, b = (S.sx2(t.astype(float), f["curves"].probabilities(f["v"], z), w, [0] * len(K)) for t, f in ((x, one), (y, two)))
    assert [[[c[1:] for c in g] for g in r["groups"]] for r in a] == [[[c[1:] for c in g] for g in r["groups"]] for r in b]
    statistic = conditional.Statistic(x.sum(1), K, [r["groups"] for r in a])
    np.testing.assert_allclose(statistic(x.T), [r["stat"] for r in a], rtol=1e-12)
    np.testing.assert_allclose(statistic(y.T), [r["stat"] for r in b], rtol=1e-9)


def test_conditional_p_is_given_only_in_the_validated_range(monkeypatch):
    make = lambda n, K: responses("PCM", (n, K, (1., 1.), 0., 0., 0.), 241)
    inside = conditional.outside
    assert inside(make(100, (2, 5, 3)), (2, 5, 3), "PCM") is None
    for x, K in ((make(99, (3, 3, 3)), (3, 3, 3)), (make(200, (3,) * 61), (3,) * 61), (make(200, (3, 3, 8)), (3, 3, 8))):
        assert "aralığın dışında" in inside(x, K, "PCM")
    x = make(300, (3, 3, 3, 3))
    x[x[:, 1] == 2, 1] = 1
    assert "hiç gözlenmedi" in inside(x, (3,) * 4, "RSM") and inside(x, (3,) * 4, "PCM") is None
    few = L.run(pd.DataFrame(make(90, (3, 3, 3, 3)), columns=list("abcd")), "PCM")["sx2"]
    assert list(few["items"]) == ["Madde", "S-X²", "Beklenen S-X²"] and "aralığın dışında" in few["withheld"]


def test_conditional_p_finds_the_misfitting_item():
    rng = np.random.default_rng(251)
    x = responses("PCM", (800, (4,) * 7, (1., 1.), 0., 0., 0.), 251)
    x[:, 3] = np.where(rng.random(800) < .6, rng.integers(0, 4, 800), x[:, 3])
    for model in ("PCM", "RSM"):
        p = L.run(pd.DataFrame(x, columns=list("abcdefg")), model, sx2_seed=1)["sx2"]["items"]["p (model)"]
        assert p[3] <= .005                                # a neighbour in the chain can keep the value of an item


def test_the_seed_does_not_depend_on_the_responses_and_repeats_the_analysis(monkeypatch):
    x = pd.DataFrame(responses("PCM", (300, (3,) * 4, (1., 1.), 0., 0., 0.), 261), columns=list("abcd"))
    first, second = (L.run(x, "PCM")["sx2"] for _ in range(2))
    assert first["seed"] != second["seed"] and max(first["seed"], second["seed"]) < 10 ** 15   # new for every analysis, whole in a spreadsheet
    again = L.run(x, "PCM", sx2_seed=first["seed"])["sx2"]
    pd.testing.assert_frame_equal(first["items"], again["items"], check_exact=True)
    places = {conditional.chain(t, "PCM", [3] * 4, [r["groups"] for r in S.sx2(t, *_curves(t), [0] * 4)], 7, 50)[1]
              for t in (x.to_numpy(float), x.to_numpy(float)[::-1], responses("PCM", (300, (3,) * 4, (1., 1.), 0., 0., 0.), 262))}
    assert len(places) == 1                                # the place of the observed table is a function of the seed alone


def _curves(x):
    fit = models.fit(x, "PCM", [int(c.max()) + 1 for c in x.T])
    z, w = models.grid(fit["nodes"])
    return fit["curves"].probabilities(fit["v"], z), w


# S-X2, p of the items and common p from sx2_conditional_fitted.R: own estimation, expected frequencies, pooling and enumeration in base R
FITTED = {"first": ([0, 0, 0], [0, 1, 0], [0, 1, 2], [1, 0, 0], [1, 0, 0], [1, 0, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [1, 2, 2], [2, 0, 1], [2, 1, 0], [2, 2, 2]),
          "second": ([0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1], [2, 0, 1], [2, 0, 2], [2, 1, 1], [2, 1, 2], [2, 1, 2], [2, 2, 1])}


@pytest.mark.parametrize("name,model,stat,cells,exact", [
    ("first", "PCM", (4.12986, .59573, .01329), (4, 6, 4), (.017717, .732121, 1., .074057)),
    ("second", "PCM", (.32517, .87651, 4.05674), (4, 4, 6), (1., .171845, .114178, .114178)),
    ("first", "RSM", (9.51534, 1.17836, .63943), (4, 4, 4), (.003972, .392621, .607749, .008128)),
    ("second", "RSM", (2.91955, 3.47365, .34941), (4, 4, 4), (.176080, .048589, .816638, .140497))])
def test_fitted_frequencies_cells_and_exact_p_agree_with_base_r(name, model, stat, cells, exact):
    x = np.array(FITTED[name], float)
    fit = models.fit(x, model, [3] * 3)
    z, w = models.grid(fit["nodes"])
    rows = S.sx2(x, fit["curves"].probabilities(fit["v"], z), w, [0] * 3)
    np.testing.assert_allclose([r["stat"] for r in rows], stat, atol=2e-5)
    assert tuple(sum(map(len, r["groups"])) for r in rows) == cells
    runs = np.array([np.r_[conditional.test(x, model, [3] * 3, [r["groups"] for r in rows], [271, s], 3000)[:2]] for s in range(8)])
    assert (abs(runs.mean(0) - exact) <= 5 * runs.std(0, ddof=1) / 8 ** .5 + 1e-9).all()


@pytest.mark.parametrize("model", ["PCM", "RSM"])
def test_chain_connects_tables_that_exchanges_leave_apart(model):
    one = np.repeat([[0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 2, 2], [2, 0, 2]], 20, 0)
    two = np.repeat([[0, 0, 0], [0, 0, 1], [1, 0, 2], [2, 1, 2], [0, 2, 2]], 20, 0)
    count = lambda t: [np.bincount(c, minlength=3).tolist() for c in t.T]
    assert sorted(one.sum(1)) == sorted(two.sum(1)) and count(one) == count(two)
    alone = conditional.Tables(one, model, conditional.Draws(1))
    for _ in range(50):
        alone.exchange()
    assert (alone.x.T == one).all()                        # the earlier moves of the PCM stand still
    for x in (one, two):
        out = L.run(pd.DataFrame(x, columns=list("abc")), model, sx2_seed=1)["sx2"]
        assert out["items"]["p (model)"][:2].max() < .02 and out["tests"]["p"][0] < .02


@pytest.mark.parametrize("model,start,kinds", [("PCM", [[0, 0, 1], [1, 1, 2], [2, 3, 0]], ("link", "redraw", "move")), ("RSM", [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 0, 1]], ("redraw", "move"))])
def test_every_table_is_reached_and_all_are_equally_frequent(model, start, kinds):
    from itertools import product
    start = np.array(start)
    K = start.max(0) + 1
    count = lambda t: np.array([np.bincount(c, minlength=4) for c in t.T])
    keep = lambda t: (count(t) == count(start)).all() if model == "PCM" else \
        (t.sum(0) == start.sum(0)).all() and (count(t).sum(0) == count(start).sum(0)).all() and (count(t)[:, :3] > 0).all()
    tables = [np.array(t) for t in product(*[[r for r in product(*map(range, K)) if sum(r) == s] for s in start.sum(1)]) if keep(np.array(t))]
    at, rng = {t.astype(np.int8).tobytes(): i for i, t in enumerate(tables)}, np.random.default_rng(281)
    draws = conditional.Draws(282)
    for kind in kinds:
        flow = np.zeros((len(tables),) * 2)
        for _ in range(6000):
            i = rng.integers(len(tables))
            chain = conditional.Tables(tables[i], model, draws, K)
            chain.move(1) if kind == "move" else getattr(chain, kind)()
            flow[i, at[chain.x.T.tobytes()]] += 1
        up = np.triu_indices(len(tables), 1)
        both = flow[up] + flow.T[up]
        used = both >= 10
        assert ((flow[up] - flow.T[up])[used] ** 2 / both[used]).sum() < chi2.isf(1e-4, max(used.sum(), 1))      # symmetric
        reached = np.linalg.matrix_power((flow + flow.T > 0) + np.eye(len(tables)), len(tables)) > 0
        assert reached.all() == (kind != "link")           # hexagons of two items are not enough with four categories


@pytest.fixture
def kernel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/polytomous_local_fit"))
    return importlib.import_module("sx2_conditional_kernel")


@pytest.mark.parametrize("name,kinds", [("four", ("exchange", "link", "redraw")), ("edge", ("exchange", "turn", "link"))])
def test_moves_are_exactly_symmetric(kernel, name, kinds):
    n = len(kernel.tables(*kernel.CASES[name][:2], np.array(kernel.CASES[name][2])))
    for kind in kinds:                                     # every sequence of random decisions, probabilities as fractions
        P = [kernel.row((name, kind, i))[0] for i in range(n)]
        assert all(sum(p) == 1 for p in P) and all(P[i][j] == P[j][i] for i in range(n) for j in range(i))
        assert kind != "redraw" or min(map(min, P)) > 0    # every table follows every other one in one move


def test_kinds_of_moves_have_the_documented_shares(kernel):
    assert {k: str(v) for k, v in kernel.shares("RSM").items()} == {"redraw": "1/20", "link": "1/10", "turn": "17/40", "exchange": "17/40"}
    assert {k: str(v) for k, v in kernel.shares("PCM").items()} == {"redraw": "1/20", "link": "1/10", "exchange": "17/20"}


class Chosen(conditional.Draws):
    """The full block is chosen and every person draws the responses of the table `goal` (items x persons)."""

    def __init__(self, goal):
        super().__init__(1)
        self.goal, self.sizes = goal, []

    def one_in(self, n):
        assert n == conditional.FULL
        return True

    def permutation(self, n):
        self.order, before = super().permutation(n), getattr(self, "order", None)
        if before is not None:                             # second call: persons; the first one was the order of the items
            self.items, self.at = before, 0
        return self.order

    def responses(self, K, rest, left):
        values, self.at = self.goal[self.items[self.at], self.order], self.at + 1
        count = np.array(conditional.splits(K, rest)[0], dtype=object)[left]
        before = np.where(values > 0, count[np.arange(len(left)), values - 1], 0)
        assert (count[np.arange(len(left)), values] > before).all()                            # positive probability for every person
        self.sizes.append(len(left))
        return values


@pytest.mark.parametrize("model", ["PCM", "RSM"])
@pytest.mark.parametrize("persons", [55, 2000])
def test_full_block_reaches_any_table_of_the_set(model, persons):
    x = responses("RSM", (persons, (4,) * 6, (1., 1.), 0., 0., 0.), 301).astype(int)
    walk = conditional.Tables(x, model, conditional.Draws(3))
    walk.move(60)
    goal, draws = walk.x.astype(int), Chosen(walk.x.astype(int))
    assert (goal != x.T).mean() > .2
    chain = conditional.Tables(x, model, draws)
    chain.redraw()                                         # one move, one block: NumPy's geometric numbers end at 53
    assert np.array_equal(chain.x, goal) and draws.sizes == [persons] * 6


def test_full_block_is_drawn_for_any_number_of_persons(monkeypatch):
    seen = []
    monkeypatch.setattr(conditional.Draws, "one_in", lambda self, n: seen.append(n) or True)
    drawn, x = conditional.Draws.responses, responses("PCM", (300, (3,) * 5, (1., 1.), 0., 0., 0.), 302)
    monkeypatch.setattr(conditional.Draws, "responses", lambda self, K, rest, left: seen.append(len(left)) or drawn(self, K, rest, left))
    conditional.Tables(x, "PCM", conditional.Draws(1)).redraw()
    assert seen == [conditional.FULL] + [300] * 5


def test_random_decisions_are_exact(monkeypatch):
    draws, weights = conditional.Draws(5), [3, 0, 5, 10 ** 30, 1]
    values = iter([0, 2, 3, 7, 8, 7 + 10 ** 30, 8 + 10 ** 30])
    monkeypatch.setattr(conditional.Draws, "below", lambda self, n: next(values))
    assert [draws.weighted(weights) for _ in range(7)] == [0, 0, 2, 2, 3, 3, 4]                 # weight = number of integers
    monkeypatch.undo()
    n = 3 * 2 ** 70
    big = [draws.below(n) for _ in range(6000)]
    assert min(big) >= 0 and max(big) < n and chi2.sf(((np.bincount([b // 2 ** 70 for b in big]) - 2000) ** 2 / 2000).sum(), 2) > 1e-4
    plus, minus = np.array([3, 5, 2]), np.array([4, 1, 6])
    ratio = [Fraction(w, 1) * prod(factorial(int(c) + t) for c in plus) * prod(factorial(int(c) - t) for c in minus) for t, w in zip(range(-2, 2), conditional.line(plus, minus, -2, 1))]
    assert len(set(ratio)) == 1
    assert conditional.ways((3, 4)) == (1, 2, 3, 3, 2, 1)
    assert conditional.ways((7,) * 60)[180] > 2 ** 160     # far beyond 64 bits


@pytest.mark.parametrize("bits", [1, 3, 62])
def test_responses_compare_the_random_bits_with_exact_shares(monkeypatch, bits):
    monkeypatch.setattr(conditional, "BITS", bits)
    conditional.splits.cache_clear()
    K, rest, rng = 4, (3, 4), np.random.default_rng(7)
    left, count = rng.integers(0, 9, 400), conditional.splits(K, rest)[0]
    draws = conditional.Draws(9)
    first = conditional.Draws(9).rng.integers(0, 1 << bits, 400)
    more, below = [], conditional.Draws.below
    monkeypatch.setattr(conditional.Draws, "below", lambda self, n: more.append(below(self, n)) or more[-1])
    new, more = draws.responses(K, rest, left), iter(more)
    for s, f, got in zip(left, first, new):
        shares, low, high = [Fraction(c, count[s][-1]) for c in count[s][:-1]], Fraction(int(f), 1 << bits), Fraction(int(f) + 1, 1 << bits)
        while any(low < c < high for c in shares):         # the bits do not decide: the next 62
            width = (high - low) / 2 ** 62
            low += width * next(more)
            high = low + width
        assert got == sum(c <= low for c in shares)
    assert next(more, None) is None
    conditional.splits.cache_clear()


def test_persons_never_leave_their_group():
    assert 100 + (1 - 2. ** -53) == 101                    # why a random fraction must not be added to the group number
    chain = conditional.Tables(responses("PCM", (400, (3,) * 4, (1., 1.), 0., 0., 0.), 303), "PCM", conditional.Draws(4))
    key = chain.x.sum(0, dtype=np.int16)
    here, there = chain._same(key)
    assert np.array_equal(key[here], key[there]) and sorted(there) == list(range(400)) and (here != there).mean() > .5


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_values_that_are_not_finite_give_no_p(monkeypatch, value):
    values = np.array([[1., 2.], [2., value], [3., 1.]])
    for place in range(3):
        with pytest.raises(ValueError, match="sonlu değil"):
            conditional.share(values, place)
    with pytest.raises(ValueError, match="sonlu değil"):
        conditional.common(values, np.ones(2))
    with pytest.raises(ValueError, match="sonlu değil"):
        conditional.Statistic(SMALL.sum(1), [3] * 3, [[[[0, value, frozenset({(2, k)})] for k in range(3)]]] * 3)
    own, one = conditional.own(np.array([.2, .3]), np.nan, np.full((2, 2), .1), np.array([.1, .1]))
    assert one == 1. and own.tolist() == [.2, .3]
    ready = conditional.Statistic.__call__
    monkeypatch.setattr(conditional.Statistic, "__call__", lambda self, x: ready(self, x) * value)
    out = L.run(pd.DataFrame(responses("PCM", (200, (3,) * 4, (1., 1.), 0., 0., 0.), 304), columns=list("abcd")), "PCM", sx2_seed=1)["sx2"]
    assert "sonlu değil" in out["withheld"] and "tests" not in out and not any(c.startswith("p") for c in out["items"])


def test_archived_results_meet_the_registered_criteria_and_streams_are_distinct(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "validation/polytomous_local_fit"
    monkeypatch.syspath_prepend(str(folder))
    study = importlib.import_module("sx2_conditional_simulation")
    from validation.polytomous_local_fit import sx2_conditional_validation as gate
    assert gate.check(folder / "sx2_conditional_confirmation") == 0
    assert len(set(study.SEEDS.values())) == len(study.SEEDS)
    keys = np.array([np.random.SeedSequence(study.SEEDS[stage], spawn_key=(at, number, 0)).generate_state(2, np.uint64)
                     for stage in ("C3", "F3", "items", "C4", "F4", "items4") for at in range(len(study.designs(stage)[3])) for number in range(100)])
    assert len(np.unique(keys, axis=0)) == len(keys) == 3400


def test_other_items_are_not_blamed_for_a_deviating_one():
    p, whole, each = np.array([.01, .02, .9]), .01, np.array([[np.nan, .4, .6], [.03, np.nan, .7], [.02, .01, np.nan]])
    own, one = conditional.own(p, whole, each, np.array([.3, .02, .01]))
    assert own.tolist() == [.03, .4, .9] and one == .3
    each[1, 0] = np.nan                                    # a shorter test without a result decides nothing
    assert conditional.own(p, whole, each, np.array([.3, np.nan, .01]))[0][0] == 1. and conditional.own(p, whole, each, np.array([.3, np.nan, .01]))[1] == 1.
    rng = np.random.default_rng(291)
    x = responses("RSM", (900, (4,) * 6, (1., 1.), 0., 0., 0.), 291)
    x[:, 3] = np.where(rng.random(900) < .6, rng.integers(0, 4, 900), x[:, 3])
    out = L.run(pd.DataFrame(x, columns=list("abcdef")), "RSM", sx2_seed=2, sx2_single=True)["sx2"]
    assert out["items"]["p (madde)"][3] <= .01 and out["items"]["p (madde)"].drop(3).min() > .05
    assert out["items"]["p (madde çıkarılınca model)"][3] > .05 and out["tests"]["p"].tolist()[0] < .01 < .05 < out["tests"]["p"].tolist()[1]
    x[:, 1] = np.where(rng.random(900) < .6, rng.integers(0, 4, 900), x[:, 1])
    out = L.run(pd.DataFrame(x, columns=list("abcdef")), "RSM", sx2_seed=2, sx2_single=True)["sx2"]
    assert "p (madde)" not in out["items"] and "birden çok madde" in out["single"]


# ------------------------------------------------------------------ dependence, misfit
@pytest.mark.parametrize("model", ["GRM", "PCM", "GPCM", "RSM", "NRM"])
def test_planted_dependence_is_the_strongest_pair(model):
    x = responses(model, (1500, (4,) * 8, (1., 1.2), 0., 0., 1.5), 61)
    out = L.run(pd.DataFrame(x, columns=list("abcdefgh")), model)
    table = out["q3"]["pairs"] if model != "NRM" else out["ld"]["pairs"]
    assert set(table.loc[0, ["Madde 1", "Madde 2"]]) == {"a", "b"}
    if model != "NRM":
        assert table.loc[0, "Düzeltilmiş Q3"] > .15


def test_misfitting_item_has_the_largest_rmsea():
    rng = np.random.default_rng(71)
    x = responses("PCM", (2000, (4,) * 8, (1., 1.), 0., 0., 0.), 71)
    theta = x.sum(1)
    x[:, 3] = np.clip(np.round(1.5 + 1.5 * np.cos(theta / 4) + rng.normal(0, .6, len(x))), 0, 3)      # not monotone
    fit = L.run(pd.DataFrame(x, columns=list("abcdefgh")), "GRM")["sx2"]["items"]
    assert fit.loc[fit["RMSEA"].idxmax(), "Madde"] == "d" and fit.loc[3, "p"] < 1e-6


def test_bootstrap_is_reproducible_and_keeps_the_missing_pattern():
    x = pd.DataFrame(responses("GRM", (300, (3, 4, 3, 4), (.9, 1.5), 0., .05, 0.), 81))
    a, b = (L.run(x, "GRM", bootstrap=8, seed=4)["q3"]["bootstrap"] for _ in range(2))
    assert a == b and a["used"] + a["failed"] == 8 and 1 / 9 <= a["p"] <= 1


# ------------------------------------------------------------------ refusals stay local
def test_missing_responses_stop_only_sx2():
    x = pd.DataFrame(responses("GRM", (400, (3, 4, 3, 4), (.9, 1.5), 0., .08, 0.), 91), columns=list("abcd"))
    out = L.run(x, "GRM")
    assert out["sx2"] is None and "eksiksiz" in out["reasons"]["sx2"]
    assert np.isfinite(out["q3"]["pairs"]["Q3"]).all() and np.isfinite(out["ld"]["pairs"]["LD-X²"]).all()
    assert L.run(x, "GRM", complete_cases=True)["sx2"]["n"] == int(x.notna().all(axis=1).sum()) < len(x)


def test_nominal_model_offers_only_the_statistics_without_scores():
    out = L.run(pd.DataFrame(responses("NRM", (600, (4,) * 6, (1., 1.), 0., 0., 0.), 101)), "NRM")
    assert out["q3"] is None and out["sx2"] is None and set(out["reasons"]) == {"q3", "sx2"}
    assert not out["ld"]["ordered"] and (out["ld"]["pairs"]["Cramér V"] >= 0).all()


def test_short_test_and_missing_degrees_of_freedom_are_item_level_reasons():
    # one item with five categories and two binary items: no total score allows all five categories
    x = pd.DataFrame(responses("GRM", (500, (5, 2, 2), (.9, 1.5), 0., 0., 0.), 111), columns=list("abc"))
    out = L.run(x, "GRM")
    assert "çok kısa" in out["sx2"]["reasons"]["a"] and np.isnan(out["sx2"]["items"].loc[0, "S-X²"])
    assert np.isfinite(out["ld"]["pairs"]["LD-X²"]).all()


def test_sparse_pairs_keep_the_statistic_and_lose_the_p_value():
    x = pd.DataFrame(responses("GRM", (250, (4, 5, 4, 4, 5, 3), (.8, 1.8), 1.6, 0., 0.), 3), columns=list("abcdef"))
    ld = L.run(x, "GRM")["ld"]
    sparse = ld["pairs"]["En küçük beklenen"] < 1
    assert sparse.any() and ld["withheld"] >= sparse.sum()
    assert ld["pairs"].loc[sparse, "p (LD-X²)"].isna().all() and ld["pairs"]["LD-X²"].notna().all()


@pytest.mark.parametrize("change,model,message", [
    (lambda x: x.replace({"b": {1: 2}}), "GRM", "b = 1"),                                  # a category nobody chose
    (lambda x: x.assign(b=1), "GPCM", "değişkenliği olmayan maddeler: b"),
    (lambda x: x.assign(b=x["b"].map({0: "A", 1: "B", 2: "C"})), "PCM", "NRM seçin"),
    (lambda x: x + 2, "GRM", "0 veya 1'den"),
    (lambda x: x + .5, "GRM", "tam sayı"),
    (lambda x: x.assign(b=(x["b"] > 0).astype(int)), "RSM", "aynı basamakları"),
    (lambda x: x.head(20), "PCM", "En az 30"),
    (lambda x: x[["a", "b"]], "PCM", "En az üç madde"),
    (lambda x: (x > 0).astype(int), "GRM", "iki kategorili"),
])
def test_unsupported_responses_are_refused_with_the_reason(change, model, message):
    x = pd.DataFrame(responses("PCM", (300, (3, 3, 3, 3), (1., 1.), 0., 0., 0.), 121).astype(int), columns=list("abcd"))
    with pytest.raises(ValueError, match=message):
        L.run(change(x), model)


def test_residual_without_variance_has_no_q3():
    x = np.random.default_rng(0).integers(0, 3, (60, 3)).astype(float)
    expected = np.full((60, 3), 1.)
    expected[:, 1] = x[:, 1]
    q, _ = S.q3_matrix(x, expected)
    assert np.isnan(q[0, 1]) and np.isfinite(q[0, 2])
    assert np.isnan(S.q3_matrix(x[:20], expected[:20])[0]).all()                     # fewer than 30 common responses


def test_categories_may_start_at_one_and_binary_engine_still_refuses_polytomous_data():
    x = pd.DataFrame(responses("GRM", (300, (3, 4, 3, 4), (.9, 1.5), 0., 0., 0.), 131), columns=list("abcd"))
    one, two = L.run(x, "GRM"), L.run(x + 1, "GRM")
    pd.testing.assert_frame_equal(one["ld"]["pairs"], two["ld"]["pairs"])
    assert two["labels"][0] == ["1", "2", "3"] and two["sx2"]["scores"]["a"]["Toplam puan"].min() == one["sx2"]["scores"]["a"]["Toplam puan"].min() + 4
    with pytest.raises(ValueError):
        local_fit.run(x, "2PL")
