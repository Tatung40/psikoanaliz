"""Read-only arithmetic on recovered LRs. No optimizer, generator or release decision."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from core.joint_dif_boundary import p_boundary_upper_bound
from core.joint_dif_inference import planned_holm

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'validation/evidence'
SOURCES = [
    'validation/evidence/recovery_v4/phaseA/A_3PL_lr_rebuilt.csv',
    'validation/evidence/recovery_v4/phaseA/A_3PL_rows_rebuilt.csv',
    'validation/evidence/recovery_v6/recovery/lr_rebuilt.csv',
    'validation/evidence/recovery_v6/recovery/rows.json',
    'validation/evidence/python_mirt_dif_joint_305/v3/4PL/v3_4PL_rows.csv',
    'validation/evidence/python_mirt_dif_joint_305/baseline/python_fits.csv',
]


def source_hashes():
    return {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}


def reconstruct():
    fits = pd.read_csv(E/'python_mirt_dif_joint_305/baseline/python_fits.csv')
    pieces = []
    for model, path in [('3PL', SOURCES[0]), ('4PL', SOURCES[2])]:
        lr = pd.read_csv(ROOT/path)
        if model == '3PL':
            rows = pd.read_csv(ROOT/SOURCES[1])
        else:
            old = pd.read_csv(ROOT/SOURCES[4])
            repairs = json.loads((ROOT/SOURCES[3]).read_text(encoding='utf-8'))
            assert all(r['row_pass'] and all(r['gates'].values()) for r in repairs)
            rows = pd.concat([old[~old.row.isin([r['row'] for r in repairs])],
                              pd.DataFrame([r['eval'] for r in repairs])])
        assert len(rows) == rows.row.nunique() == 32 and len(lr) == 24
        assert rows.row_pass.all() and rows.r_converged.all() and rows.feasible_r.all()
        for name in ('kkt_native_python','kkt_native_r','kkt_common_python','kkt_common_r'):
            assert (rows[name].between(0,1e-5)).all(), name
        for suffix in ('r','common_r','common_python'):
            assert (rows['lambda_min_'+suffix] > 0).all()
            assert rows['condition_'+suffix].between(1,1e8).all()
        assert rows.stability_r.between(0,.001).all()
        assert rows.latent_abs.between(0,.005).all() and (rows.d_loglik.abs() <= .001).all()
        byid = rows.set_index('row')
        df = []
        for row in lr.itertuples():
            h1, h0 = fits.iloc[row.H1], fits.iloc[row.H0]
            assert h1.Model == h0.Model == model and h1.Groups == h0.Groups == row.Groups
            assert h1.Converged and h0.Converged
            d = int(h1.Parameters-h0.Parameters)
            expected = (len(row.Groups.split(' | '))-1)*(2 if row.Family == 'Omnibus' else 1)
            assert d == expected
            for engine in ('python','r'):
                value = 2*(byid.loc[row.H1,'exact_'+engine]-byid.loc[row.H0,'exact_'+engine])
                assert abs(value-getattr(row,'LR_'+engine)) <= 1e-10
            assert np.isfinite(row.LR_python) and row.LR_python >= 0 and row.d_LR <= .001
            df.append(d)
        lr['df'] = df; lr['Model'] = model
        lr['p'] = [p_boundary_upper_bound(v,d,model) for v,d in zip(lr.LR_python,df)]
        lr['Holm'] = np.nan
        for (scope,_), ix in lr.groupby(['Contrast','Family']).groups.items():
            M = 2 if scope == 'Omnibus' else 6
            assert len(ix) == M
            lr.loc[ix,'Holm'] = planned_holm(lr.loc[ix,'p'].to_numpy(),M)
        pieces.append(lr)
    return pd.concat(pieces,ignore_index=True)


def calculate():
    rows = reconstruct()
    counts = {m:dict(eligible=len(t),raw=int((t.p<.05).sum()),holm=int((t.Holm<.05).sum()))
              for m,t in rows.groupby('Model')}
    critical = [dict(Model=m,df=d,alpha=a,LR=brentq(lambda x:p_boundary_upper_bound(x,d,m)-a,0,200,xtol=1e-12))
                for m in ('3PL','4PL') for d in (1,2,4) for a in (.05,.025,.05/6)]
    return rows,dict(scope='Arithmetic regression only; not release eligibility or finite-sample evidence',
                     source_sha256=source_hashes(),counts=counts,critical=critical)


if __name__ == '__main__':
    import sys
    rows, summary = calculate()
    # Caller supplies a fresh arithmetic output directory, never a historical path.
    out = Path(sys.argv[1]); out.mkdir(exist_ok=False)
    rows.to_csv(out/'python.csv',index=False)
    pd.DataFrame(summary['critical']).to_csv(out/'critical_python.csv',index=False)
    (out/'python.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
