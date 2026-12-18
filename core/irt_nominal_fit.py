"""Nominal-safe grouped deviance. No ordinal category sums/pooling or p-values."""
import json
from pathlib import Path
import numpy as np,pandas as pd
def nominal_g2(responses,theta,probability,*,group_bins=10):
 """Nominal McKinley-Mills grouped G2; no category pooling, df or p-value."""
 x=np.asarray(responses,float);theta=np.asarray(theta,float).reshape(-1)
 if x.ndim!=2 or len(theta)!=len(x)or not np.isfinite(theta).all()or not isinstance(group_bins,int)or group_bins<2:raise ValueError("Geçerli yanıtlar ve sabit gruplama puanları gerekli.")
 observed=np.isfinite(x)
 if np.any(np.isinf(x))or np.any(x[observed]!=np.floor(x[observed])):raise ValueError("Geçersiz kategori kodu")
 order=np.argsort(theta,kind="stable");x=x[order];theta=theta[order];tables=[];stats=[]
 for i in range(x.shape[1]):
  use=np.isfinite(x[:,i]);values=x[use,i].astype(int);z=theta[use];n=len(z)
  if n<group_bins*2:raise ValueError("Gruplama için gözlenen yanıt sayısı yetersiz.")
  groups=np.repeat(np.arange(group_bins),n//group_bins);rem=n%group_bins
  groups=np.r_[np.zeros(rem//2,int),groups,np.full(rem-rem//2,group_bins-1,int)]
  total=0.;rows=[]
  for j in range(group_bins):
   g=groups==j;count=int(g.sum())
   if count<=1:continue
   center=float(z[g].mean());p=np.asarray(probability(np.array([[center]])),float)[0,i]
   if not np.isfinite(p).all()or np.any(p<=0)or abs(p.sum()-1)>1e-10:raise ValueError("Geçersiz nominal olasılıklar; kırpma uygulanmadı.")
   if np.any(values[g]<0)or np.any(values[g]>=len(p)):raise ValueError("Kategori aralığı geçersiz")
   O=np.bincount(values[g],minlength=len(p));E=count*p;positive=O>0
   total+=float(2*np.sum(O[positive]*np.log(O[positive]/E[positive])))
   rows.append(dict(group=j+1,N=count,Observed=O.tolist(),Expected=E.tolist(),theta=center))
  stats.append(total);tables.append(rows)
 return np.asarray(stats),tables

def nominal_x2(responses,theta,probability,*,group_bins=10):
 """Grouped Pearson/score statistic at supplied scores and fixed probabilities.

 Uses the nominal G2 grouping, without ordinal pooling or recalibration.
 This is the simple grouped multinomial statistic, not the efficient
 nuisance-adjusted NRM score test. No df, p-value or fit decision is returned.
 """
 _,tables=nominal_g2(responses,theta,probability,group_bins=group_bins)
 stats=[]
 for item in tables:
  total=0.
  for row in item:
   O=np.asarray(row["Observed"],float);E=np.asarray(row["Expected"],float)
   if not np.isfinite(E).all() or np.any(E<=0):raise ValueError("Invalid expected counts.")
   total+=float(np.sum((O-E)**2/E))
  if not np.isfinite(total):raise ValueError("Nonfinite nominal X2.")
  stats.append(total)
 return np.asarray(stats),tables


def itemfit_table(outcome,responses,*,item_names=None):
 fit=outcome.fit;x=np.asarray(responses,float)
 if outcome.model!="NRM"or not fit.converged:raise ValueError("Yakınsamış NRM sonucu gerekli.")
 if x.shape!=(300,8)or outcome.n_categories!=4 or not np.isfinite(x).all():raise ValueError("Nominal G² bu sürümde eksiksiz N300/J8/C4 profiliyle sınırlı.")
 proof=json.loads((Path(__file__).resolve().parents[1]/"validation/global_output_batch4/EVIDENCE.json").read_text())
 if not proof["nominal"]["complete"]["passed"]:raise ValueError("Nominal sayısal referans doğrulanmadı.")
 from core.irt_binary_persons import binary_person_abilities
 theta=binary_person_abilities(outcome,x)["Yetenek (θ)"].to_numpy(float)
 stats,_=nominal_g2(x,theta,fit.model.probability)
 names=list(map(str,item_names))if item_names is not None else list(map(str,fit.coef().index))
 if len(names)!=x.shape[1]:raise ValueError("Madde adları eşleşmiyor.")
 return pd.DataFrame({"Madde":names,"Nominal G²":stats,"Gruplama":"EAP; 10 eşit büyüklüklü θ grubu","Not":"Betimsel nominal G²; χ² p değeri ve uyum kararı doğrulanmadı."})

def export_bundle(table):
 import io,zipfile
 from reports.irt_b14_report import safe_frame
 frame=safe_frame(table);xb=io.BytesIO()
 with pd.ExcelWriter(xb,engine="openpyxl")as writer:frame.to_excel(writer,sheet_name="Nominal_G2",index=False)
 zb=io.BytesIO()
 with zipfile.ZipFile(zb,"w",zipfile.ZIP_DEFLATED)as z:
  z.writestr("Nominal_G2.csv",frame.to_csv(index=False).encode("utf-8-sig"))
  z.writestr("Nominal_G2.xlsx",xb.getvalue())
  z.writestr("KAPSAM.txt","Betimsel nominal G²; p/uyum kararı doğrulanmadı. Sabit puanlarla sayısal referans, kalibrasyon veya Tip-I/güç sertifikası değildir.")
 return xb.getvalue(),zb.getvalue()
