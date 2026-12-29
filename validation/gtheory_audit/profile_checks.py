"""Integration checks with the registered R engine, never skipped."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from core import gtheory as G
from tests.test_gtheory_engine import data, fit


def test_direct_lme4(tmp_path):
    d = data("p x i", 3, {"p": 12})
    sd = d.score.std(ddof=0)
    d.assign(y=(d.score-d.score.mean())/sd, unit=sd**2).to_csv(tmp_path/"input.csv", index=False)
    subprocess.run(["Rscript", "--vanilla", Path(__file__).with_name("direct.R"),
                    tmp_path/"input.csv", tmp_path/"reference.csv"], check=True)
    ref = pd.read_csv(tmp_path/"reference.csv")
    previous = None
    for level in (.9, .95, .99):
        r = fit(d, "p x i", ("REML",), profile=True, level=level)
        e = r["estimates"]["REML"]
        assert e["diagnostics"]["profile_level"] == level and "lower" not in e["table"]
        a = e["ml_profile"][["ml", "lower", "upper"]]
        b = ref[ref.level == level].set_index("source").loc[a.index, a.columns]
        print(level, "ML/variance limits max absolute errors", (a-b).abs().max().to_dict(), a.to_dict())
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
        if previous is not None:
            assert (a.lower < previous.lower).all() and (a.upper > previous.upper).all()
        previous = a
    boundary = fit(data("p x i", person=0.), "p x i", ("REML",), profile=True)["estimates"]["REML"]
    assert boundary["diagnostics"]["boundary"] and boundary["ml_profile"] is None
