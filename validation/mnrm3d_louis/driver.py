"""Single resource-capped, no-fit evaluation; raw aggregate evidence before verdict."""
import json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
from validation.mnrm3d_louis.native import chart
OUT=Path("validation-output/mnrm3d_louis");OUT.mkdir(parents=True,exist_ok=True)
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")
def read(n):return json.loads((OUT/n).read_text())
def process(kind,cap,cmd):
 before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.monotonic()
 def limit():resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1))
 result=dict(cap_CPU_seconds=cap,returncode=-1)
 try:
  p=subprocess.run(cmd,preexec_fn=limit,timeout=cap*2+60);result["returncode"]=p.returncode
 except subprocess.TimeoutExpired:result["timeout"]=True
 finally:
  after=resource.getrusage(resource.RUSAGE_CHILDREN);result.update(CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.monotonic()-start)
  save(kind+"_EXECUTION.json",result)
 return result
def run():
 n=process("NATIVE",300,[sys.executable,"validation/mnrm3d_louis/native.py"])
 if n["returncode"]!=0 or not read("Python.json").get("preflight"):return 1
 r=process("R",max(1,int(900-n["CPU_seconds"])),["Rscript","validation/global_output_closure/third_nominal_partial_reference.R",str(OUT),"NRM"])
 return int(r["returncode"]!=0 or not read("R_INFORMATION.json").get("passed_preflight"))
def compare():
 result=dict(passed=False,original_status_changes=0,new_calibrations=0,Monte_Carlo=0,scope="Reference-category-3 frozen-point numerical evidence only; old reference-0 interior FAIL preserved.")
 try:
  p=read("Python.json");r=read("R_INFORMATION.json");nr=read("NATIVE_EXECUTION.json");rr=read("R_EXECUTION.json")
  assert p["preflight"] and r["passed_preflight"] and nr["returncode"]==rr["returncode"]==0
  cpu=nr["CPU_seconds"]+rr["CPU_seconds"];assert cpu<=900
  A=np.asarray(p["covariance"]);R=np.asarray(r["covariance"]);B=chart();C=np.linalg.inv(B)
  H=np.asarray(r["information"])
  raw=read("R_RAW_HESSIANS.json");H1=np.asarray(raw["H"]);H2=np.asarray(raw["H2"])
  def compare_cov(a,b):
   ra=np.sqrt(np.diag(a));rb=np.sqrt(np.diag(b))
   se=float(max(abs(ra-rb)));cov=float(np.max(abs(a-b)/np.outer(rb,rb)))
   return dict(SE_gap=se,standardized_covariance_gap=cov,SE=bool(np.all(abs(ra-rb)<=1e-5+.001*abs(rb))),stdcov=cov<=.001)
  new=compare_cov(A,R);old=compare_cov(C@A@C.T,C@R@C.T)
  eo=np.linalg.eigvalsh(B.T@H@B);assert eo[0]>0
  scale=np.sqrt(abs(np.diag(B.T@H@B)))
  old_stability=float(np.max(abs(B.T@(H1-H2)@B)/np.outer(scale,scale)))
  prob=float(np.max(abs(np.asarray(p["probability"])-np.transpose(np.asarray(r["probability"]),(1,0,2)))))
  gates=dict(SE=new["SE"] and old["SE"],stdcov=new["stdcov"] and old["stdcov"],probability=prob<=1e-10,center=max(r["center_drift"],r["free_coordinate_center_gap"],max(abs(np.asarray(r["center"])-p["center"])))<=1e-12,Jacobian=r["Jacobian_gap"]<=1e-8,score=max(p["score_per_person"],r["score_per_person"])<=1e-5,conditioning=max(p["condition"],r["condition"],p["original_condition"],eo[-1]/eo[0])<=1e8,Richardson=max(p["information_stability"],r["information_stability"],p["original_information_stability"],old_stability)<=.001,likelihood=max(p["likelihood_identity"],r["likelihood_identity"])<=1e-6,contraction=max(p["acceleration_identity"],r["acceleration_identity"])<=1e-8)
  gates={k:bool(v) for k,v in gates.items()}
  result.update(native_louis=read("LOUIS_DIAGNOSTICS.json"),passed=all(gates.values()),gates=gates,new_chart=new,original_chart_backtransform=old,max_probability_gap=prob,original_R_condition=float(eo[-1]/eo[0]),original_R_stability=old_stability,CPU_seconds=cpu)
 except Exception as e:result["error"]=repr(e)
 save("COMPARISON.json",result);print("MNRM_LOUIS="+json.dumps(result),flush=True)
 return int(not result["passed"])
if __name__=="__main__":raise SystemExit(run() if sys.argv[1]=="run" else compare())
