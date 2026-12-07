"""Preregistered independent dataset-pair frequency sampling; never item calibration."""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"validation-output/master/eg";OUT.mkdir(parents=True,exist_ok=True)
def population(fixture):
 d=pd.read_csv(ROOT/"validation/equating/fixtures"/(fixture+".csv"));ky=25 if fixture=="ctt_eg"else 20
 fx=np.bincount(d.loc[d.form=="X","score"].to_numpy(int),minlength=21);fy=np.bincount(d.loc[d.form=="Y","score"].to_numpy(int),minlength=ky+1)
 return fx/fx.sum(),fy/fy.sum()
def evaluate(fx,fy):
 def moments(f):
  n=f.sum(1);x=np.arange(f.shape[1]);m=f@x/n;z=x[None,:]-m[:,None];v=(f*z*z).sum(1)/(n-1)
  return n,m,v,(f*z**3).sum(1)/n/v**1.5,(f*z**4).sum(1)/n/v**2
 nx,mx,vx,sx,kx=moments(fx);ny,my,vy,sy,ky=moments(fy);z=(np.arange(21)[None,:]-mx[:,None])/np.sqrt(vx[:,None])
 point=my[:,None]+np.sqrt(vy[:,None])*z
 var=vy[:,None]*(1/nx[:,None]+1/ny[:,None]+(sx/nx+sy/ny)[:,None]*z+((kx-1)/(4*nx)+(ky-1)/(4*ny))[:,None]*z*z)
 return point,np.sqrt(var)
def generate(R,stream):
 cells=[];raw=[]
 for fixture in ("ctt_eg","ctt_eg_unequal"):
  px,py=population(fixture);xx=np.arange(len(px));yy=np.arange(len(py));mx=px@xx;my=py@yy;vx=px@((xx-mx)**2);vy=py@((yy-my)**2)
  truth=my+np.sqrt(vy/vx)*(np.arange(21)-mx)
  for N in (300,1000):
   ci=len(cells);fx=[];fy=[]
   for rep in range(R):
    rng=np.random.default_rng(np.random.SeedSequence([20261206,701,stream,ci,rep]));fx.append(rng.multinomial(N,px));fy.append(rng.multinomial(N,py))
   fx=np.array(fx);fy=np.array(fy);point,se=evaluate(fx,fy)
   cells.append(dict(cell=ci,fixture=fixture,N=N,truth=truth,fx=fx,fy=fy,point=point,SEE=se))
 return cells
if __name__=="__main__":
 start=time.process_time();cells=generate(32,0);payload=[]
 from core.equating_uncertainty import eg_linear_see
 for c in cells:
  for rep in range(32):
   np.testing.assert_allclose(c["SEE"][rep],eg_linear_see(c["fx"][rep],c["fy"][rep]),atol=1e-12,rtol=0)
   payload.append(dict(cell=c["cell"],rep=rep,fx=c["fx"][rep].tolist(),fy=c["fy"][rep].tolist(),point=c["point"][rep].tolist(),SEE=c["SEE"][rep].tolist()))
 (OUT/"PILOT_INPUT.json").write_text(json.dumps(payload));(OUT/"PILOT_TIMING.json").write_text(json.dumps(dict(Python_CPU=time.process_time()-start,dataset_pairs=128,calibrations=0,bootstrap=0)))
