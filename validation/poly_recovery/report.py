"""Summarize immutable validation outputs. Publish no individual responses."""
import hashlib
import base64
import zlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

ROOT=Path(__file__).parent
OUT=Path("validation-output/poly-recovery")
COST=OUT.parent/"poly-resources"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def clean(d):
    return {k:v for k,v in d.items() if not isinstance(v,(list,dict))}


def packed(matrix):
    raw=np.asarray(matrix,dtype="<f8").tobytes()
    return base64.b64encode(zlib.compress(raw,9)).decode("ascii")


def matrices():
    table={}
    for i in range(11):
        d=OUT/str(i)
        n=read(d/"native.json")
        if not n["passed"]:
            continue
        path=d/("ordered" if i in (0,1,2,9) else "correction" if i in (4,5,6,10) else ".")
        ref=read(path/"reference.json")
        table[i]=dict(native=packed(n["covariance"]),common=packed(ref["common"]["cov"]))
        if ref["passed"]:
            table[i]["independent"]=packed(ref["independent"]["cov"])
    return table


def baseline():
    records={}
    for i in range(11):
        p=OUT/str(i)
        py=read(p/"native.json")
        case=dict(native=clean(py),stages={},hashes={
            f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob('*')) if f.is_file()})
        for key in ("center","SE","delta_SE","parameters","seed","masks"):
            if key in py:
                case["native"][key]=py[key]
        if i==10:
            import pandas as pd
            mask=pd.read_csv(p/"x.csv").isna().to_numpy()
            case["mask_bits"]=np.packbits(mask).tobytes().hex()
            case["person_replay"]=read(p/"replayed.json")
        if i==0:
            case["default"]=read(p/"control.json")
        for stage in (".","correction","ordered"):
            f=p/stage/"reference.json"
            e=f.with_name("errorR")
            if not f.exists() and not e.exists():
                continue
            obj=read(f) if f.exists() else {}
            state=clean(obj)
            if e.exists():
                state["stopped"]=e.read_text().strip()
            for k in ("optimizer","common","independent"):
                if obj.get(k):
                    state[k]=clean(obj[k])
            if "point" in obj:
                state["point"]=obj["point"]
            case["stages"][stage]=state
        records[i]=case
    return records


def outcomes():
    # Replication ID is the zero-based line index. One character per Wald event.
    f=OUT/'confirmation.jsonl'
    expected=read(ROOT/'confirmation.json')
    assert sha(f)==expected['sha256']
    with f.open() as source,(ROOT/'outcomes.tsv').open('x',newline='\n') as output:
        for line in source:
            row=json.loads(line)
            if 'rep' in row:
                status='OK' if row['passed'] else row['code']
                bits=''.join(str(int(h)) for h in row['hit'])
                print(status,bits,row['cpu'],sep='\t',file=output)


def coverage():
    f=OUT/'confirmation.jsonl'
    hits=[]
    reasons=Counter()
    orphan=None
    with f.open() as events:
        for line in events:
            e=json.loads(line)
            if 'claim' in e:
                assert orphan is None and e['claim']==len(hits)
                assert e['seed']==[20261225,320,2941,2,2,len(hits),0]
                orphan=e['claim']
                continue
            assert e['rep']==orphan
            orphan=None
            if not e['passed']:
                assert not any(e['hit'])
                reasons[e.get('error',e.get('code'))]+=1
            hits.append(e['hit'])
    out=dict(sha256=sha(f),terminal=len(hits),orphan=orphan,refusals=dict(reasons))
    if len(hits)!=5000 or orphan is not None:
        return dict(out,status="INCOMPLETE")
    a=np.array(hits,float)
    assert a.shape==(5000,32)
    for k,s in (("discrimination",slice(8)),("thresholds",slice(8,32))):
        means=a[:,s].mean(1)
        m=means.mean()
        se=means.std(ddof=1)/np.sqrt(len(means))
        lo,hi=m-2.69*se,m+2.69*se
        ok=sum(reasons.values())<=50 and se<=.004 and abs(m-.95)<=.02 and lo>=.925 and hi<=.975
        out[k]=dict(covered=int(a[:,s].sum()),denominator=a[:,s].size,
                    estimate=m,MCSE=se,lower=lo,upper=hi,passed=bool(ok),
                    itemwise=a[:,s].mean(0).tolist())
    return out


def collect():
    costs={f.stem:read(f) for f in COST.glob('*/*.cost')}
    costs.pop("confirm",None)
    doc=dict(records=baseline(),charges=costs,spent=sum(v['charged'] for v in costs.values()),
             archived={s:read(OUT/(s+'.json')) for s in ('GRM','GPCM','RSM','replay')},
             NRM={s:read(OUT/'5'/(s+'.json')) for s in ('expected','expectedR')},spots={})
    for i in (2,4,0):
        r=OUT/'spots'
        a=read(r/f'{i}.json')
        if a['allowed']:
            a['results']=[read(r/f'{i}-{j}/result.json') for j in range(20)]
            a['mean_CPU']=sum(s['cpu'] for s in a['results'])/20
        doc['spots'][i]=a

    return doc


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--outcomes']:
        outcomes()
        raise SystemExit
    if sys.argv[1:]==["--confirmation"]:
        cost=read(COST/'confirm/confirm.cost')
        assert 'exit' in cost
        out=coverage()
        out['cost']=cost
        out['total_CPU']=read(ROOT/"results.json")["spent"]+cost["charged"]
        assert out['total_CPU']<=3900
        with (ROOT/"confirmation.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(out,f,ensure_ascii=False,sort_keys=True,indent=2)
            f.write("\n")
        print(out)
        raise SystemExit
    output=collect()
    with (ROOT/"covariances.json").open("x",encoding="ascii",newline="\n") as f:
        json.dump(matrices(),f,indent=1)
        f.write("\n")
    with (ROOT/'results.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(output,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
    print(output['spent'])
