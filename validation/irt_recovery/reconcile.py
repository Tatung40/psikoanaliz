"""Read completed checks, never fit. All inputs are retained, including mismatches."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "checks"
STAGE = "69f48688c5b1f3dce5bb28b7a6cf878947077307"
COV = HERE/"coverage"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def freezes():
    for file, digest in (("FREEZE.txt","546c1f4186b55f5759d98a2d82b07bbbacde9bdff41f222284b2fb995e9af43e"),
                         ("FREEZE_AMENDMENT.txt","c568461a34ba4f2c07b0af997c860e9bb2649e7ae6e4628d6444ed8ada7bc864")):
        assert sha((COV/file).read_bytes()) == digest
        for row in (COV/file).read_text().splitlines()[1:]:
            h,p = row.split()
            if p.startswith("out/"):
                assert row in (COV/"RESULT.txt").read_text(encoding="utf8")
                print(p,"digest listed only, original unavailable")
                continue
            data = ((COV/Path(p).name).read_bytes() if file != "FREEZE.txt" or p.startswith("../")
                    else subprocess.check_output(["git","show",STAGE+":"+p]))
            assert sha(data) == h, p
    print("out/2-continuation.jsonl digest listed only, original unavailable")


def ledger():
    raw = zlib.decompress(base64.b64decode((COV/"LEDGER.b64").read_bytes()))
    assert len(raw)==55000 and sha(raw)=="3f30f406532d565e9e15363ee0013ef1e6d2e3df28cc1b44164d518f1d92b5e0"
    i = np.frombuffer(raw,"<u2",5000)
    tag = np.frombuffer(raw,"u1",20000,10000).reshape(-1,4)
    word = np.frombuffer(raw,"<u4",5000,30000)
    fail = np.frombuffer(raw,"u1",5000,50000)
    original = i < np.array([4896,4816,4766])[i%3]
    assert original.sum()==4825 and np.array_equal(i,np.arange(5000))
    assert sha(b"".join(a[original].tobytes() for a in [i,tag,word,fail])) == (
        "e79a3b1f92c2f2a823dbf912f4ec9e9d4f02cab367536c19f9430af02156baa4")
    hit = (word[:,None] >> np.arange(31,-1,-1)) & 1
    assert fail.max()==1 and fail.sum()==12 and not hit[fail==1].any()
    for cols,count in ((np.arange(32)%4==0,37880),(np.arange(32)%4!=0,113781)):
        y = hit[:,cols]
        assert y.sum()==count
        p = y.mean()
        se = y.mean(1).std(ddof=1)/np.sqrt(5000)
        assert se<=.004 and abs(p-.95)<=.02 and p-2.69*se>=.925 and p+2.69*se<=.975
    return tag,hit,fail


def check_coverage(records):
    tag,hit,fail = ledger()
    params = json.loads(Path("validation/poly_recovery/manifest.json").read_text())["truth"]["GRM"]
    true = np.c_[params["discrimination"],params["thresholds"]].ravel()
    for i in (0,1250,2500,3750):
        case = records[f"rep_{i}"]
        assert tag[i].tobytes().hex()==case["meta"]["fingerprint"][:8] and not fail[i]
        for k in ("parameters","cov","SE","boundary","score"):
            assert case["stage"][k]==case["python"][k], (i,k)
        assert np.array_equal(abs(true-case["stage"]["parameters"])<=1.96*np.array(case["stage"]["SE"]),hit[i])


def people(d):
    a = np.loadtxt(d/"people",delimiter=",")
    b = np.genfromtxt(d/"paired.csv",delimiter=",",skip_header=1)
    assert a.shape==(len(b),8) and b.shape[1]==6
    results = {}
    for j,(method,col) in enumerate(zip(("EAP","SD","MAP","MLE","WLE_mirt","WLE_grid"),(0,1,2,4,6,6))):
        x,y = a[:,col],b[:,j]
        match = np.flatnonzero(np.isfinite(x)&np.isfinite(y))
        diff = abs(x[match]-y[match])
        result = dict(Python=int(np.isfinite(x).sum()),R=int(np.isfinite(y).sum()),paired=len(diff))
        if len(diff):
            i = int(match[diff.argmax()])
            result.update(max=float(diff.max()),mean=float(diff.mean()),row=i,x=float(x[i]),y=float(y[i]),
                          over_001=int((diff>.001).sum()))
        results[method] = result
    return results


def compare(case):
    p,r = case["python"],case["reference"]
    assert r["data"]==case["meta"]["source"] and r["ok"] and p["converged"] and r["code"]==0
    assert r["mirt"]=="1.48" and "4.6.1" in r["R"]
    assert p["boundary"]==r["boundary"]
    q = p["diagnostics"]
    dif = dict(point=max(abs(np.subtract(p["parameters"],r["parameters"]))),
               score=max(abs(np.subtract(p["score"],r["score"]))),
               objective=abs(q["Amaç"]-r["objective"]),ll=abs(q["LogLik"]-r["ll"]))
    passed = max(dif[k] for k in ("point","objective","ll"))<=.001
    for fit in (p,r):
        assert (fit["SE"] is None)==(fit["cov"] is None)==bool(fit["boundary"])
    if not r["boundary"]:
        ref = np.array(r["SE"])
        delta = abs(np.subtract(p["cov"],r["cov"]))
        err = abs(p["SE"]-ref)
        dif.update(se=err.max(),se_relative=(err/ref).max(),cov_abs=delta.max(),
                   cov_scaled=(delta/np.outer(ref,ref)).max())
        passed = passed and np.all(err<=1e-5+.001*ref) and dif["cov_scaled"]<=.001
    return dict(**dif,passed=bool(passed))


def collect(root):
    records = {}
    for m in sorted(root.glob("*/meta.json")):
        d = m.parent
        case = {f.stem:json.loads(f.read_text(encoding="utf8")) for f in d.glob("*.json")}
        assert case["meta"]["source"]==sha((d/"x").read_bytes())
        case["people"] = people(d)
        case["streams"] = {f:sha((d/f).read_bytes()) for f in ("people","paired.csv")}
        case["delta"] = compare(case)
        records[d.name] = case
    assert sorted(c["meta"]["index"] for c in records.values())==list(range(43))
    check_coverage(records)
    return records


def pack(records):
    OUT.mkdir(exist_ok=True)
    for start in range(0,43,5):
        block = {n:r for n,r in records.items() if start<=r["meta"]["index"]<start+5}
        raw = json.dumps(block,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
        (OUT/f"points_{start:02}.b64").write_bytes(base64.encodebytes(zlib.compress(raw,9)))


def unpack():
    return {n:c for file in sorted(OUT.glob("points_*.b64"))
            for n,c in json.loads(zlib.decompress(base64.b64decode(file.read_bytes()))).items()}


def summary(records):
    for a,b in [(0,17),(17,39),(39,43)]:
        rows = [c for c in records.values() if a<=c["meta"]["index"]<b]
        print(a,b,sum(c["delta"]["passed"] for c in rows),"pass")
        print({k:"%.5g"%max(c["delta"].get(k,0) for c in rows) for k in
               ("point","ll","objective","score","se","se_relative","cov_abs","cov_scaled")})
    for n,c in records.items():
        if not c["delta"]["passed"]:
            print(n,c["delta"])
    for k in next(iter(records.values()))["people"]:
        rows = [c["people"][k] for c in records.values()]
        print(k,sum(r["paired"] for r in rows),max(r.get("max",0) for r in rows),sum(r.get("over_001",0) for r in rows))
    print("CPU",sum(r["python"]["cpu"] for r in records.values()),
          sum(r["reference"]["seconds"][k] for r in records.values() for k in ("user.self","sys.self")))


if __name__=="__main__":
    freezes()
    if len(sys.argv)>1:
        pack(collect(Path(sys.argv[1])))
    data = unpack()
    check_coverage(data)
    summary(data)
