"""Source-bound archived points, not fits or simulated observations."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from core.joint_dif_physical import PhysicalLikelihood

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'validation/evidence';BASE=E/'python_mirt_dif_joint_305/baseline'


def records():
    p=ROOT/'tests/fixtures/joint_dif_receipt_v2/original_python_v3_4pl_201.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='f1d6bf31bf367773a1cc059ee17b29abd51ead68e2e985fd1e822538d7ed4480'
    assert hashlib.sha256((BASE/'python_coefficients.json').read_bytes()).hexdigest()=='c72a2beeff27b62f8018eabdc492be9407f4e75810eb7a96e8c7bba038c5bb2b'
    refpath=E/'recovery_v5/reference/reference.json'
    assert hashlib.sha256(refpath.read_bytes()).hexdigest()=='b1cc031791c3f41c54dabcdb4305e10cfa426c19e24882e6dc911816732c9dd8'
    fit=pd.read_csv(BASE/'python_fits.csv',keep_default_na=False)
    py=json.loads((BASE/'python_coefficients.json').read_text());orig={r['row']:r for r in json.loads(p.read_text())}
    ref={r['row']:r for r in json.loads(refpath.read_text())}
    a=pd.read_csv(E/'recovery_v4/phaseA/A_3PL_rows_rebuilt.csv').set_index('row')
    b=pd.read_csv(E/'python_mirt_dif_joint_305/v3/4PL/v3_4PL_rows.csv')
    repairs=json.loads((E/'recovery_v6/recovery/rows.json').read_text())
    b=pd.concat([b[~b.row.isin(ref)],pd.DataFrame([r['eval'] for r in repairs])]).set_index('row')
    out={}
    for k in range(44,108):
        row=fit.iloc[k]
        r=dict(coefficients=py[k],loglik=row.LogLik,parameters=row.Parameters,converged=row.Converged,iterations=row.Iterations,quadpts=61) if k<76 else (ref[k] if k in ref else orig[k])
        out[k]=dict(row=row,coefficients=r['coefficients'],native_loglik=r['loglik'],quadpts=r.get('quadpts',201),expected=(a if k<76 else b).loc[k],
                    parameters=int(r['parameters']),converged=bool(r['converged']),iterations=int(r['iterations']))
    assert len(out)==64 and set(ref)=={77,80,93,102}
    return out


def point(k,table=None,small=False):
    r=(records() if table is None else table)[k];row=r['row'];d=pd.read_csv(BASE/'data_binary.csv');names=[f'M{i}' for i in range(1,13)];scope=row.Groups.split(' | ')
    data={g:d.loc[d.G3==('R' if g=='reference' else g),names].to_numpy(int) for g in scope}
    if small:data={g:y[:8] for g,y in data.items()}
    return PhysicalLikelihood(row.Model,data,r['coefficients'],scope,names,list(filter(None,row.Free_slopes.split(','))),list(filter(None,row.Free_intercepts.split(','))),r['quadpts'])
