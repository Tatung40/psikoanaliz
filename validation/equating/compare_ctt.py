import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core import equating_ctt as C
F = Path(__file__).with_name('fixtures')
TOL = 1e-9  # predeclared: equate prints full double precision

def refs(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        name, _, js = line.partition(' ')
        out[name] = json.loads(js)
    return out

def python_results():
    eg = pd.read_csv(F / 'ctt_eg.csv'); fx = C.freq(eg.score[eg.form == 'X'], 20); fy = C.freq(eg.score[eg.form == 'Y'], 25)
    res = {f'ctt_eg_{t}': C.equate_groups(fx, fy, t)['yx'] for t in C.TYPES}
    res['ctt_eg_equipercentile_loglinear3'] = C.equate_groups(fx, fy, 'equipercentile', 3)['yx']
    sg = pd.read_csv(F / 'ctt_sg.csv'); xy = C.bifreq(sg.x, sg.y, 20, 20)
    res.update({f'ctt_sg_{t}': C.single_group(xy, t)['yx'] for t in C.TYPES})
    ne = pd.read_csv(F / 'ctt_neat.csv'); P, Q = ne[ne.group == 'P'], ne[ne.group == 'Q']
    tx, ty = C.bifreq(P.total, P.anchor, 20, 8), C.bifreq(Q.total, Q.anchor, 20, 8)
    for t, methods in C.NEAT_SUPPORT.items():
        for m in methods:
            key = f"ctt_neat_{t}_{m.replace(' ', '').replace('/', '')}"
            res[key] = C.neat(tx, ty, t, m, w1=.5)['yx']
    res['ctt_neat_linear_levine_lts'] = C.neat(tx, ty, 'linear', 'levine', w1=.5, lts=True)['yx']
    return res

if __name__ == '__main__':
    R = refs(sys.argv[1]); out = {}
    for k, v in python_results().items():
        r = R.get(k, {})
        if 'yx' not in r:
            out[k] = dict(status='NO R REFERENCE', r=r); continue
        d = float(np.max(np.abs(np.asarray(v) - np.asarray(r['yx'], float))))
        out[k] = dict(status='PASS' if d <= TOL else 'FAIL', max_abs=d)
    for k, v in out.items(): print(f"{k:55s} {v['status']:14s} {v.get('max_abs', '')}")
