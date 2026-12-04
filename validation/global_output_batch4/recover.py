"""Download original raw artifact and restore omitted authorized synthetic inputs. No numerical reruns."""
import base64,hashlib,io,json,os,sys,urllib.request,zipfile,zlib
from pathlib import Path
import pandas as pd
root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
request=urllib.request.Request("https://api.github.com/repos/Tatung40/psikoanaliz/actions/artifacts/15826996709/zip",headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
with urllib.request.urlopen(request,timeout=60)as response:data=response.read()
with zipfile.ZipFile(io.BytesIO(data))as z:
 for name in z.namelist():
  target=root/name
  if target.resolve().is_relative_to(root.resolve())and not name.endswith("/"):
   target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
for case in ("1PL_fixed","2PL"):
 p=root/case/"R_covariance.json"
 if p.exists():p.rename(p.with_name("R_covariance_attempt1.json"))
for case in ("1PL_fixed","1PL_common","2PL"):
 src=Path("tests/fixtures/irt_b10")/("data_irt2pl_ok.csv"if case=="2PL"else "data_irt1pl_ok.csv")
 pd.read_csv(src).to_csv(root/case/"data.csv",index=False)
e=json.loads(Path("validation/evidence/r_polytomous.json").read_text());case=next(c for c in e["cases"]if c["model"]=="NRM")
raw=zlib.decompress(base64.b64decode(case["R_raw"]["zlib_base64"]));d=zlib.decompress(base64.b64decode(case["data"]["zlib_base64"]))
assert hashlib.sha256(raw).hexdigest()==case["R_raw"]["sha256"]and hashlib.sha256(d).hexdigest()==case["data"]["sha256"]
(root/"NRM/data.csv").write_bytes(d);pd.DataFrame({"theta":json.loads(raw)["eap"]}).to_csv(root/"NRM/scores.csv",index=False)
(root/"RECOVERY.json").write_text(json.dumps(dict(original_artifact=15826996709,original_run=47306145698,cached_native_information=True,repeated_successful_R_calls=0,repeat_R_profiles=["1PL_fixed","2PL"],item_calibrations=0,Monte_Carlo=0)))
