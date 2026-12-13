import numpy as np, pandas as pd
from factor_analyzer import FactorAnalyzer
from factor_analyzer import (
    ConfirmatoryFactorAnalyzer as C,
    ModelSpecificationParser as P,
)

x = pd.read_csv("main/tests/data/test11.csv").values


def fit(x, m=None, **kw):
    m = np.ones((x.shape[1], 1), int) if m is None else m
    return C(P.parse_model_specification_from_array(x, m), disp=False, **kw).fit(x)


y = pd.read_csv("main/tests/data/test03.csv").values
