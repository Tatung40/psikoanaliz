from base import *
from factor_analyzer.rotator import Rotator
import sys

for n, method in [("test07", "equamax"), ("test07_gamma", "oblimin")]:
    L = pd.read_csv(
        f"main/tests/expected/{n}/loading_uls_none_2_{n}.csv", index_col=0
    ).values
    print(
        method,
        abs(Rotator(method=method, gamma=0.5).fit_transform(L) - np.loadtxt(n)).max(),
    )
ridge = np.array([[1.0, 0, 0], [0, 1, 0.3], [0, 0.3, 1]])
try:
    a = fit(ridge, n_obs=300, is_cov_matrix=True)
    print("ridge", a.loadings_.T, a.get_standard_errors()[0].T)
except Exception as e:
    print(str(e))
if sys.argv[1] != "cl":
    sys.exit(0)
S = np.array([[1, 0.3, 0.3], [0.3, 1, 0.001], [0.3, 0.001, 1]])


def test(S, b):
    return fit(S, is_cov_matrix=True, n_obs=300, bounds=b, max_iter=1)


def trace(frame, event, arg):
    if (
        event == "line"
        and frame.f_code.co_name == "_fit_fisher_scoring"
        and "t_new" in frame.f_locals
    ):
        v = frame.f_locals
        print(
            "g",
            v["grad"],
            "step",
            v["step"],
            "product",
            v["grad"] * v["step"],
            "projected",
            v["grad"] @ (v["t_new"] - v["t"]),
        )
        sys.settrace(None)
    return trace


bounds = [(0.999, None)] * 3 + [(0.005, None)] + [(0.005, 0.501)] * 2 + [(1, 1)]
sys.settrace(trace)
a = test(S, bounds)
print("accepted after backtrack", a.loadings_.T, a.error_vars_.T)
b = [(None, None)] * 3 + [(0.005, None)] * 3 + [(1, 1)]
for r in [0.0049, 0.005, 0.0051]:
    l = np.sqrt([1 - r, 0.36, 0.49])
    M = np.outer(l, l)
    np.fill_diagonal(M, 1)
    a = fit(M, n_obs=300, is_cov_matrix=True, bounds=b, tol=1e-14)
    print("boundary", r, a.error_vars_[0, 0], a.get_standard_errors()[1][0])
