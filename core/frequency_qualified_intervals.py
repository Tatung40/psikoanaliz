"""Registered paired-frequency bootstrap intervals; numerical and coverage scopes are separate."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/global_output_closure/MASTER_FREQUENCY_CONFIRMATION_EVIDENCE.json","validation/global_output_closure/MASTER_FREQUENCY_PILOT_EVIDENCE.json","validation/global_output_closure/MASTER_FREQUENCY_PROTOCOL.json","validation/global_output_closure/MASTER_FREQUENCY_CONFIRMATION_START.json")
KERNEL_BLOBS={"core/equating_ctt.py":"cb7df16a81e4fd8e621d076eb1c3600fb4dc5e17","core/equating_shared_uncertainty.py":"cc24ba1a0eaf4796101f5bfb09db70f5a1bc89ad","validation/mega_scientific_closure/see_kernel.py":"d086907e815c4749ea5edf72ea59d041a6158b07"}
WARNING="GA yalnız beyan edilen ortak popülasyon, N ve yöntem için noktasaldır; eşzamanlı bant veya genel popülasyon garantisi değildir. Popülasyon ve örnekleme varsayımları örneklemden doğrulanamaz."
def fingerprint():
 from core.equating_shared_uncertainty import _fingerprint
 return (*_fingerprint(),*(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(ROOT/"core/frequency_qualified_intervals.py",*(ROOT/x for x in ASSETS),*(ROOT/x for x in KERNEL_BLOBS))))
def population():
 i,j=np.indices((8,8));p=2+(3*i+5*j+i*j)%7
 return pd.DataFrame(p/p.sum(),index=pd.Index(range(8),name="X"),columns=pd.Index(range(8),name="Y"))
def _proof(kind,N):
 if (kind,N)not in(("linear",300),("linear",1000),("equipercentile",1000)):raise ValueError("Bu yöntem/N için GA kapsama kapıları geçilmedi (WITHHELD).")
 try:
  p=json.loads((ROOT/ASSETS[0]).read_text());s=p["summary"];v=s["profiles"]["SG_"+kind+"_N"+str(N)]
  pilot=json.loads((ROOT/ASSETS[1]).read_text())
  assert s["source"]=="1d983b9ab15fd84cba9ef2075be2ec9fa8b08f07"and s["complete"]and s["R_per_N"]==32000 and s["independent_study_clusters"]==64000
  assert v["passed"]and v["dataset_clusters"]==32000 and v["refusals"]==0 and len(v["endpoints"])==8
  assert all(e["passed"]and all(e["gates"].values())and e["score"]==k and .93<=e["coverage"]<=.97 and e["MCSE"]<=.004 and abs(e["bias"])+2.576*e["MCSE_bias"]<=.05 for k,e in enumerate(v["endpoints"]))
  assert pilot["passed"] and pilot["profiles"]["SG_"+kind]["passed"] and all(pilot["profiles"]["SG_"+kind]["gates"].values())
  for path,sha in KERNEL_BLOBS.items():
   from validation.source_reversal import original_bytes
   b=original_bytes(ROOT,path);assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==sha
 except(OSError,KeyError,ValueError,AssertionError)as exc:raise ValueError("GA için bağımsız sayısal/kapsama kanıtı eksik veya başarısız.")from exc
 return v
def _intervals(xy,kind,point,bootstrap,*,declared=False):
 if declared is not True:raise ValueError("Beyan edilen ortak popülasyon ve bağımsız aynı-kişi çiftleri açıkça onaylanmalıdır.")
 a=np.asarray(xy,float)
 if a.shape!=(8,8)or not np.isfinite(a).all()or np.any(a<0)or np.any(a!=np.floor(a)):raise ValueError("GA yalnız 0–7 puanlı kayıtlı ortak frekans tablosunda kullanılabilir.")
 N=int(a.sum());_proof(kind,N)
 point=np.asarray(point,float);se=np.asarray(bootstrap["SEE"],float)
 if point.shape!=(8,)or se.shape!=(8,)or not np.isfinite(point).all()or not np.isfinite(se).all()or np.any(se<=0)or bootstrap["reps"]!=64:raise ValueError("Sonlu nokta ve kayıtlı 64-tekrarlı pozitif SEE gerekli.")
 return dict(lower=point-1.959963984540054*se,upper=point+1.959963984540054*se,metadata={"GA_kapsamı":WARNING,"GA_popülasyon":"P(X=i,Y=j) ∝ 2+(3i+5j+ij) mod 7; i,j=0…7; bağımsız örneklenen kişi çiftleri","GA_N":N,"GA_yöntem":"SG "+kind+"; 64-tekrarlı bootstrap SD; noktasal normal aralık","GA_doğrulama":"Bu yöntem/N için 32000 bağımsız veri kümesi; sekiz puanın kayıtlı kapsama, MCSE, yanlılık ve ret kapıları geçti. Altı tasarımın tümü geçmedi.","GA_uyarı":WARNING,"GA_durum":"SCOPED CERTIFIED / registered pointwise coverage; not generic"})
def compute(xy,kind,*,declared=False,seed=None):
 # Validate scope before bootstrap; a saved independently drawn seed makes replay exact.
 a=np.asarray(xy,float)
 if declared is not True:raise ValueError("Popülasyon beyanı açıkça onaylanmalıdır.")
 if a.shape!=(8,8)or not np.isfinite(a).all()or np.any(a<0)or np.any(a!=np.floor(a)):raise ValueError("Geçerli 8×8 tam sayı frekansları gerekli.")
 _proof(kind,int(a.sum()))
 if not isinstance(seed,int)or isinstance(seed,bool)or not 0<=seed<2**128:raise ValueError("Veriden bağımsız üretilmiş, kaydedilen bootstrap seed gerekli.")
 from core.equating_ctt import single_group
 from core.equating_shared_uncertainty import bootstrap_frequency_see
 r=single_group(a,kind,None);boot=bootstrap_frequency_see("SG",kind,xy=a,seed=seed)
 ci=_intervals(a,kind,r["yx"],boot,declared=declared)
 return dict(equating=r,bootstrap=boot,**ci)
