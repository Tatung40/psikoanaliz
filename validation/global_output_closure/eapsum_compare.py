"""New ordinal score-posterior comparisons, zero calibration."""
import io,json,sys,time
from pathlib import Path
from importlib.metadata import version
import mirt,numpy as np,pandas as pd
from mirt.models import GradedResponseModel,PartialCreditModel,GeneralizedPartialCredit
def run(folder):
 root=Path(folder);source=Path(__file__).parent
 archive=json.loads((source/"ORIGINAL_EVIDENCE.json").read_text());files=archive["files"]
 report=dict(versions={p:version(p)for p in ("mirt","numpy","scipy","pandas")},R=json.loads((root/"R_EAPsum_report.json").read_text()),item_calibrations=0,Monte_Carlo=0,models={});saved={}
 for name,cls in dict(GRM=GradedResponseModel,PCM=PartialCreditModel,GPCM=GeneralizedPartialCredit).items():
  params={k:np.asarray(v,float)for k,v in json.loads(files[name+"/parameters.json"]).items()}
  x=pd.read_csv(io.StringIO(files[name+"/responses.csv"])).to_numpy(float)[:34];obj=cls(n_items=x.shape[1],n_categories=4)
  if name=="PCM":assert np.array_equal(params.pop("discrimination"),np.ones(x.shape[1]))
  obj.set_parameters(**params);obj._is_fitted=True
  z=mirt.fscores(obj,x,method="EAPsum",n_quadpts=241,person_ids=list(range(34)));fine=mirt.fscores(obj,x,method="EAPsum",n_quadpts=481)
  t=np.asarray(z.theta).ravel();se=np.asarray(z.standard_error).ravel();ref=pd.read_csv(root/name/"R_EAPsum.csv")
  assert list(z.person_ids)==list(range(34))and np.array_equal(ref.row,np.arange(1,35))and np.array_equal(ref["sum"],x.sum(1))
  td=abs(t-ref.theta.to_numpy());sd=abs(se-ref.uncertainty.to_numpy())
  delta=float(max(np.max(abs(t-np.asarray(fine.theta).ravel())),np.max(abs(se-np.asarray(fine.standard_error).ravel()))))
  same=all(np.unique(t[x.sum(1)==score]).size==1 for score in np.unique(x.sum(1)))
  rec=dict(theta_max=float(td.max()),posterior_SD_max=float(sd.max()),Python_quadrature_delta=delta,R_quadrature_delta=report["R"]["models"][name]["quadrature_delta"],same_sum_same_score=same,rows=34)
  rec["passed"]=bool(np.isfinite(t).all()and np.isfinite(se).all()and(se>0).all()and(td<=1e-3).all()and(sd<=1e-5+1e-3*abs(ref.uncertainty.to_numpy())).all()and delta<=1e-6 and rec["R_quadrature_delta"]<=1e-6 and same)
  report["models"][name]=rec
  saved[name+"/R_EAPsum.csv"]=(root/name/"R_EAPsum.csv").read_text()
  saved[name+"/Python_EAPsum.csv"]=pd.DataFrame(dict(row=np.arange(1,35),theta=t,uncertainty=se)).to_csv(index=False)
 evidence=dict(report=report,files=saved)
 (root/"EAPSUM_EVIDENCE.json").write_text(json.dumps(evidence,allow_nan=False))
 print("EAPSUM_ARCHIVE="+json.dumps(evidence,allow_nan=False))
if __name__=="__main__":run(sys.argv[1])
