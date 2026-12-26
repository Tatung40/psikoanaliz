"""Generate the four fixed tables and the McNemar control for support.R."""
import json
import numpy as np
import pandas as pd
from core import rater_reliability as rr

tables = [
    [[20,6,2,0],[3,15,7,0],[1,2,18,0],[0,0,0,9]],
    [[20,8,0,0],[3,15,0,0],[0,0,18,9],[0,0,2,9]],
    [[9,0,5,0,1],[0,8,0,6,0],[2,0,7,0,3],[0,1,0,9,0],[4,0,1,0,6]],
    [[9,0,0],[0,7,6],[0,1,8]],
    [[20,3],[3,15]],
]
rows = []
for t in tables:
    x = np.repeat(np.indices(np.shape(t)).reshape(2,-1).T, np.ravel(t), axis=0)
    data = rr.from_wide(pd.DataFrame(dict(id=np.arange(len(x)), a=x[:,0], b=x[:,1])), "id", ["a","b"])
    methods = ["mcnemar"] if len(t)==2 else ["stuart_maxwell","bhapkar"]
    for m in methods:
        r = rr.run(m,data)["shown"]
        rows.append(dict(t=t, method=m, **r))
with open("support.json","x") as f:
    json.dump(rows,f)
