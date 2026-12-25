"""Index 2 only, fixed R. Keep the event stream outside the repository."""
import hashlib
import json
import os
import time
from .native import data, fit, OUT, DOC, Path
from .spots import decision
from core.polytomous_observed_uncertainty import review


def run():
    for f,h in DOC['sha256'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    assert max(json.loads((OUT/'replay.json').read_text())['2'].values())<1e-10
    assert json.loads((OUT/'2/ordered/reference.json').read_text())['passed']
    pilot=[json.loads((OUT/f'spots/2-{j}/result.json').read_text()) for j in range(20)]
    assert all(r['passed'] for r in pilot)
    assert sum(r['cpu'] for r in pilot)*375+120 <= 3390
    names=list(map(str,range(8)))
    with (OUT/'confirmation.jsonl').open('x',encoding='utf8',newline='\n') as file:
        def record(x):
            file.write(json.dumps(x,allow_nan=False,default=lambda v:v.tolist(),separators=(',',':'))+'\n')
            file.flush()
            os.fsync(file.fileno())
        for rep in range(5000):
            record(dict(claim=rep,seed=[20261225,320,2941,2,2,rep,0]))
            start=time.process_time()
            r=dict(rep=rep,passed=False,hit=[False]*32)
            try:
                model,x,seed=data(2,2,rep)
                r.update(digest=hashlib.sha256(x.tobytes()).hexdigest())
                result=fit(model,x)
                res=review(result,x,names)
                r.update(code=res['code'],iterations=result.fit.n_iterations)
                if res['covariance'] is not None:
                    table=res['table']
                    assert list(table.Parametre)==['discrimination']*8+['thresholds']*24
                    r.update(hit=decision(table,2),diagnostics=res['diagnostics'],passed=True)
            except Exception as e:
                r['error']=repr(e)
            record(dict(r,cpu=time.process_time()-start))


if __name__=='__main__':
    run()
