"""One-time engineering preflight. Never reused in confirmation."""
from types import SimpleNamespace
import json
import time
import numpy as np
from .native import OUT, DOC, SETTINGS, write, fit, data, truth
from core.polytomous_observed_uncertainty import review, _present, supported
from core.polytomous_inference import parameter_table


def decision(table, i):
    p = truth('GRM') if i==0 else DOC['truth']['GRM' if i==2 else 'GPCM']
    targets = [np.asarray(p[field]).reshape(len(p[field]),-1)[int(item),k]
               for item,field,k in table[['Madde','Parametre','İndeks']].itertuples(index=False,name=None)]
    return (abs(table.Kestirim-np.asarray(targets))<=1.96*table.SH).tolist()


def overhead(i,r,names):
    # Time only the missing postprocessing portion of stage 0, with
    # stored points and full matrices. No calibration or eligibility vote.
    ps={k:np.array(v) for k,v in r['parameters'].items()}
    f=SimpleNamespace(model=SimpleNamespace(parameters=ps),converged=r['converged'],
                      se_method=r['se_method'],standard_errors={})
    out=SimpleNamespace(fit=f,model=r['model'],n_items=r['J'],n_categories=4,
                        n_persons=r['N'],estimation='ML',solver_settings=SETTINGS)
    r['covariance']=np.asarray(r['covariance'])
    t=time.process_time()
    table,_=parameter_table(out,names)
    assert supported(out.model,i!=0)
    result=_present(out,names,table,r)
    decision(result['table'],i)
    return time.process_time()-t


def main():
    from .meter import spent
    root=OUT/'spots'
    root.mkdir()
    charged=15+spent()-json.loads(open("validation-output/poly-resources/spots/spots.cost").read())['charged']
    for i in (2,4,0):
        d=OUT/str(i)
        r=json.loads((d/'native.json').read_text())
        assert r['passed'] and json.loads((d/('correction' if i==4 else 'ordered')/'reference.json').read_text())['passed']
        names=list(map(str,range(r['J'])))
        cpu=r['cpu']+max({2:.03125,4:.015625,0:.046875}[i],overhead(i,r,names))
        forecast=cpu*7500+120
        allowed=forecast+charged+time.process_time()<=3900
        write(root/f'{i}.json',dict(cpu=cpu,forecast=forecast,allowed=allowed))
        if not allowed:
            continue
        for rep in range(20):
            case=root/f'{i}-{rep}'
            case.mkdir()
            write(case/'claim.json',dict(seed=[20261225,320,2941,i,1,rep,0]))
            t=time.process_time()
            rec=dict(passed=False)
            try:
                model,x,seed=data(i,1,rep)
                out=fit(model,x)
                res=review(out,x,names)
                rec.update(code=res['code'],iterations=out.fit.n_iterations)
                if res['covariance'] is not None:
                    rec.update(hit=decision(res['table'],i),diagnostics=res['diagnostics'],passed=True)
            except Exception as e:
                rec['error']=repr(e)
            rec.update(cpu=time.process_time()-t)
            write(case/'result.json',rec)
            print(i,rep,rec.get('code'),rec.get('error'),rec['cpu'],flush=True)


if __name__=='__main__':
    main()
