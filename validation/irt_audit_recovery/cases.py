"""Known items and one response pattern per case, chosen so that a probability floor, a node grid or a cancellation shows.

Item columns: binary a, b, c, d; GRM, PCM, GPCM a, b1, b2, b3; NRM a0..a3, c0..c3; Rasch b."""
import numpy as np

STEP = np.array([-.2, 0., .2])


def easy_with_one_hard(model, J):
    """J-1 easy items answered 0 and one steep hard item answered at the top: every category probability near the mode is small."""
    if model in ("2PL", "3PL", "4PL"):
        c = .2 if model != "2PL" else 0.
        return [[1., -3., c, 1.]] * (J - 1) + [[4.9, 5.9, 0., .8 if model == "4PL" else 1.]], [0] * (J - 1) + [1]
    if model == "NRM":
        return [[0., 1., 2., 3., 0., 3., 4., 5.]] * (J - 1) + [[0., 1., 2., 4.9, 0., -1., -3., -5.9]], [0] * (J - 1) + [3]
    a = 1. if model == "PCM" else 4.9
    return [[1., *(-3. + STEP)]] * (J - 1) + [[a, *(5.7 + STEP)]], [0] * (J - 1) + [3]


EAP = {f"{m}_{J}": (m, *easy_with_one_hard(m, J)) for m, J in
       [("2PL", 9), ("3PL", 9), ("4PL", 9), ("3PL", 31), ("GRM", 10), ("PCM", 10), ("GPCM", 10), ("GPCM", 25), ("NRM", 10), ("NRM", 31), ("NRM", 61)]}
EAP["Rasch_100"] = ("Rasch", [[b] for b in np.linspace(-2., 2., 100)], [1, 0] * 50)

# one 2PL item with two loadings, answer 1: P = logistic(a1 F1 + a2 F2 + d), prior correlation r
PLANE = {f"plane_{i}": v for i, v in enumerate([(3.8, 3.1, 3., 0.), (3.535533905932738, 3.535533905932738, 3., 0.), (4.9, 4.9, 3., 0.), (2., 9., 1., 0.),
                                               (12., 12., -5., 0.), (3., 3., 3., .85), (6., -4., 0., -.6), (1., 1., 0., .5)])}

INFORMATION = {f"{m}_{a:g}": (m, [a, -1., 0., 1.]) for m in ("GRM", "GPCM") for a in (1., 4., 5.)}
INFORMATION["PCM_1"] = ("PCM", [1., -1., 0., 1.])
INFORMATION.update({f"NRM_{a:g}": ("NRM", [0., a, -a, 1., 0., .5, 1., 0.]) for a in (1., 4., 5.)})
THETA = (-6., -3., 0., 3., 6.)


def four(J):
    """The audit's 4PL points for the refinement objective: rows are the pattern and its complement."""
    x = np.r_[np.zeros(J - 1), 1.]
    return np.r_[np.ones(J - 1), 4.9], np.r_[np.full(J - 1, -3.), 5.9], np.zeros(J), np.r_[np.ones(J - 1), .5], np.array([x, 1 - x])


def write(path="."):
    import csv
    with open(f"{path}/ITEMS.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow("kind case model item x p1 p2 p3 p4 p5 p6 p7 p8".split())
        for name, (m, items, x) in EAP.items():
            for j, (p, k) in enumerate(zip(items, x), 1): w.writerow(["eap", name, m, j, k, *map(repr, map(float, p))] + [""] * (8 - len(p)))
        for name, p in PLANE.items(): w.writerow(["plane", name, "2PL", 1, 1, *map(repr, p)] + [""] * 4)
        for name, (m, p) in INFORMATION.items(): w.writerow(["info", name, m, 1, 0, *map(repr, p)] + [""] * (8 - len(p)))
        for J in (9, 17, 31):
            a, b, c, d, x = four(J)
            for j in range(J): w.writerow(["objective", f"objective_{J}", "4PL", j + 1, int(x[0, j]), *(repr(float(v[j])) for v in (a, b, c, d))] + [""] * 4)


if __name__ == "__main__":
    write()
