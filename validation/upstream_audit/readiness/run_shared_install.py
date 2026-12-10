"""One source-patched mirt installation; only U3/U4; independent processes and archived outcomes."""
import hashlib,json,pathlib,subprocess,tarfile,urllib.request
out=pathlib.Path("verification-output");out.mkdir(exist_ok=True)
blob="1ff42ae138b70197c4f57556f3f0a5cc320b011b"
ready=False
try:
    upstream_commit="e9cb414d8bc283b47e9c1eec5ad509f3ef9f8ad4"
    archive=pathlib.Path("mirt-upstream.tar.gz")
    urllib.request.urlretrieve("https://codeload.github.com/philchalmers/mirt/tar.gz/"+upstream_commit,archive)
    with tarfile.open(archive) as t:
        for member in t.getmembers():
            assert not pathlib.PurePosixPath(member.name).is_absolute() and ".." not in pathlib.PurePosixPath(member.name).parts
        t.extractall("package-source",filter="data")
    package=pathlib.Path("package-source")/("mirt-"+upstream_commit)
    assert (package/"DESCRIPTION").read_bytes()==pathlib.Path("pinned_mirt_DESCRIPTION").read_bytes(),"upstream DESCRIPTION differs from dependency manifest"
    src=package/"R/fscores.internal.R"
    raw=src.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob,"package source differs from verified pin"
    text=raw.decode()
    original=text
    before=("ret <- fscores(newmod, rotate=rotate, Target=Target, full.scores=TRUE, mixture=mixture,\n"
            "                               method=method, quadpts=quadpts, verbose=verbose, full.scores.SE=TRUE,\n"
            "                               response.pattern=NULL, return.acov=return.acov, theta_lim=theta_lim,")
    after=before.replace("response.pattern=NULL,","response.pattern=NULL, expected.info=expected.info,")
    assert text.count(before)==1 and text.count(after)==0
    text=text.replace(before,after)
    assert text.count(after)==1
    assert text.replace(after,before)==original
    # Only U3 differs between the two installations from this same source tree.
    base_lib=pathlib.Path("baseline-lib");base_lib.mkdir(exist_ok=True)
    (out/"unpatched_fscores.R").write_text(original)
    with (out/"baseline_install.log").open("w") as log:
        baseline=subprocess.run(["R","CMD","INSTALL","--library="+str(base_lib.resolve()),str(package)],stdout=log,stderr=subprocess.STDOUT)
    assert baseline.returncode==0,"same-source baseline installation failed"
    src.write_text(text)
    (out/"patched_fscores.R").write_text(text)
    lib=pathlib.Path("patched-lib");lib.mkdir(exist_ok=True)
    with (out/"install.log").open("w") as log:
        result=subprocess.run(["R","CMD","INSTALL","--library="+str(lib.resolve()),str(package)],stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode==0,"shared patched package installation failed"
    ready=True
    (out/"installation.json").write_text(json.dumps({"upstream_commit":upstream_commit,"source_blob":blob,"patched_source_sha256":hashlib.sha256(text.encode()).hexdigest(),"installations":2,"comparison":"same exact upstream commit; only U3 forwarding differs","passed":True}))
except Exception as e:
    (out/"installation.json").write_text(json.dumps({"passed":False,"error":str(e)}))
results={}
for case in ("U3",):
    results[case]={}
    for phase in ("baseline","patched"):
        result=out/(case+"_"+phase+".json")
        if not ready:
            result.write_text(json.dumps({"passed":False,"error":"shared installation prerequisite failed"}))
            results[case][phase]={"returncode":1}
            continue
        with (out/(case+"_"+phase+".log")).open("w") as log:
            run=subprocess.run(["Rscript","verify_installed_source.R",case,phase],stdout=log,stderr=subprocess.STDOUT)
        if not result.exists():
            result.write_text(json.dumps({"passed":False,"error":"R process failed before result emission; see log"}))
        results[case][phase]={"returncode":run.returncode,"result":json.loads(result.read_text())}
(out/"shared_summary.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results))
raise SystemExit(0 if ready and all(v["returncode"]==0 and v["result"].get("passed") is True for c in results.values() for v in c.values()) else 1)
