from test_m4_scoring import _fixed_3pl
import pandas as pd, numpy as np

r = _fixed_3pl([3.0, 1.0], [-6.0, -2.0], [0.2, 0.2])
y = pd.DataFrame(
    [[1, 0], [0, 1], [1, np.nan], [np.nan, 0], [np.nan, np.nan]], columns=["c1", "c2"]
)
import sys

ml = r.score(y, method="ML")
eap = r.score(y, method="EAP")
print(ml.to_string(), eap.to_string(), sep="\n")
assert np.isposinf(ml.theta[2]) and np.isneginf(ml.theta[3]) and np.isnan(ml.theta[4])
np.testing.assert_allclose(eap.iloc[4].to_numpy(), [0.0, 1.0], atol=1e-6)
if "patched" in sys.argv:
    np.testing.assert_allclose(
        ml.iloc[0].to_numpy(), [2.346364765199, 0.837843232775], atol=1e-6
    )
else:
    assert np.isneginf(ml.theta[0]) and np.isnan(ml.se[0])
