"""Pointwise EG-linear intervals under four explicitly declared population designs."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PROOF="validation/global_output_closure/MASTER_EG_COVERAGE_EVIDENCE.json"
PROFILES={"ctt_eg":"A: X 0–20, Y 0–25","ctt_eg_unequal":"B: X/Y 0–20"}
def fingerprint():
 return tuple(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()for p in ("core/equating_intervals.py",PROOF,"validation/equating/fixtures/ctt_eg.csv","validation/equating/fixtures/ctt_eg_unequal.csv"))
def population(profile):
 if profile not in PROFILES:raise ValueError("Kapsama kanıtı olmayan popülasyon.")
 d=pd.read_csv(ROOT/"validation/equating/fixtures"/(profile+".csv"));ky=25 if profile=="ctt_eg"else 20
 fx=np.bincount(d.loc[d.form=="X","score"].to_numpy(int),minlength=21);fy=np.bincount(d.loc[d.form=="Y","score"].to_numpy(int),minlength=ky+1)
 return pd.DataFrame({"Puan":np.arange(max(len(fx),len(fy))),"P(X)":np.pad(fx/fx.sum(),(0,max(len(fx),len(fy))-len(fx))),"P(Y)":np.pad(fy/fy.sum(),(0,max(len(fx),len(fy))-len(fy)))})
def intervals(fx,fy,profile,independent_population=False):
 from core.equating_uncertainty import eg_linear_see
 from core.equating_ctt import equate_groups
 if independent_population is not True:raise ValueError("Bağımsız örneklemler ve beyan edilen popülasyon dağılımları açıkça onaylanmalıdır.")
 population(profile) # actual registered population, never inferred from sample frequencies
 p=json.loads((ROOT/PROOF).read_text())
 if not p["passed"]or not p["required_all84_endpoints"]or len(p["cells"])!=4 or not all(c["passed"]and len(c["endpoints"])==21 and all(e["passed"]for e in c["endpoints"])for c in p["cells"]):raise ValueError("Kapsama kanıtı eksik veya başarısız.")
 fx=np.asarray(fx);fy=np.asarray(fy)
 if fx.shape!=(21,)or fy.shape!=((26,)if profile=="ctt_eg"else(21,))or fx.sum()!=fy.sum()or fx.sum()not in(300,1000):raise ValueError("GA yalnız kayıtlı N300/1000 bağımsız eşit-N, X/Y puan aralığı ve popülasyon profillerinde kullanılabilir.")
 se=eg_linear_see(fx,fy);point=np.asarray(equate_groups(fx,fy,"linear",None)["yx"])
 return dict(lower=point-1.959963984540054*se,upper=point+1.959963984540054*se,metadata={"GA_kapsamı":"Noktasal %95; yalnız açıkça beyan edilen iki ayrık popülasyondan bağımsız, eşit-N300/1000 örneklemler; tüm21 X puanı. Eşzamanlı bant/genel popülasyon garantisi değildir.","GA_popülasyon":profile,"GA_bağımsız_örneklemler":True,"GA_doğrulama":"4 tasarım ×4300 bağımsız veri çifti; bütün84 uçnokta ön kayıtlı kapıları geçti","GA_uyarı":"Popülasyon dağılımı ve örneklem bağımsızlığı gözlenen puanlardan doğrulanamaz; kullanıcının açık varsayımıdır."})
