"""Run each unresolved regression in its own R process; archive failures before failing CI."""
import hashlib,json,pathlib,subprocess,urllib.request
out=pathlib.Path("verification-output");out.mkdir(exist_ok=True)
blob="1ff42ae138b70197c4f57556f3f0a5cc320b011b"
try:
    request=urllib.request.Request("https://api.github.com/repos/philchalmers/mirt/git/blobs/"+blob,headers={"Accept":"application/vnd.github.raw+json"})
    data=urllib.request.urlopen(request,timeout=30).read()
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==blob
    pathlib.Path("pinned_fscores.R").write_bytes(data)
except Exception as e:
    (out/"source_failure.json").write_text(json.dumps({"error":str(e),"blob":blob}))
results={}
for case in ("U3","U4","U5"):
    with (out/(case+".log")).open("w") as log:
        run=subprocess.run(["Rscript","verify_direct_source.R",case],stdout=log,stderr=subprocess.STDOUT)
    result=out/(case+".json")
    if not result.exists():
        result.write_text(json.dumps({"id":case,"passed":False,"error":"R process failed before result emission; see individual log","returncode":run.returncode}))
    results[case]={"returncode":run.returncode,"result":json.loads(result.read_text())}
(out/"summary.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results))
raise SystemExit(0 if all(x["returncode"]==0 and x["result"].get("passed") is True for x in results.values()) else 1)
