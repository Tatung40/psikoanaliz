import json
import numpy as np
import pandas as pd
from core import rater_reliability as r, rater_uncertainty as u

g = np.random.default_rng(3)
z = g.normal(size=(60,1)) + .8*g.normal(size=(60,4)) + g.normal(size=4)*.25
x = np.digitize(z, [-1.5,-.5,.5,1.5]).astype(float)+1
missing = x.copy()
missing[::3,1] = np.nan
missing[1,:3] = np.nan
records = []
for name, arr in (("four", x), ("two", x[:,:2]), ("masked", missing)):
    frame = pd.DataFrame(arr,columns=list("abcd"[:arr.shape[1]]))
    frame.to_csv(name+".csv",index=False)
    data = r.from_wide(frame.assign(id=np.arange(len(frame))),"id",list(frame.columns))
    for m in u.METHODS:
        if not r.applicable(m,data)[0]:
            continue
        point = r.run(m,data)
        s = u.for_data(m,data)
        assert not {"se","ci95"}.intersection(point["shown"])
        assert abs(s["estimate"]-point["result"]["estimate"])<=1e-12
        records.append(dict(case=name, method=m,**s))
with open("se.json","x") as out:
    json.dump(records,out)
