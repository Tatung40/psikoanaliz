"""Single common-a correction; cached other fits and actual R postfit references."""
from pathlib import Path
import json,os,shutil,subprocess,sys
from validation.binary_methods.item_map import analyze
from validation.binary_methods.postfit_compare import run as compare_postfit

def run(source,out):
 source=Path(source);out=Path(out);shutil.copytree(source,out,dirs_exist_ok=True)
 # Retain all previous reports and original wrong-objective coefficients.
 backup=out/"attempt1";backup.mkdir(exist_ok=True)
 for p in (out/"1PL_common").glob("R*"):
  if p.is_file():shutil.copy2(p,backup/p.name)
 shutil.copy2(out/"report.json",out/"attempt1"/"report.json")
 report=json.loads((out/"report.json").read_text())
 script=Path(__file__).with_name("item_map.R")
 env=dict(os.environ,COMMON_ONLY="1")
 completed=subprocess.run(["Rscript",str(script),str(out.resolve())],capture_output=True,text=True,env=env,timeout=180)
 (out/"R_common_recovery_stdout.txt").write_text(completed.stdout);(out/"R_common_recovery_stderr.txt").write_text(completed.stderr)
 if completed.returncode:raise RuntimeError("common-a reference correction failed")
 report["R_calibration_counts"]=dict(first_attempt=0,dependency_recovery=3,common_prior_correction=1)
 report["Python_calibration_counts"]=dict(original_before_R_dependency_failure=3,recovery_with_metadata_checkpoint=3)
 report["MC"]=0
 analyze(out,report)
 completed=subprocess.run(["Rscript",str(Path(__file__).with_name("postfit_reference.R")),str(out.resolve())],capture_output=True,text=True,timeout=180)
 (out/"R_postfit_stdout.txt").write_text(completed.stdout);(out/"R_postfit_stderr.txt").write_text(completed.stderr)
 if completed.returncode:raise RuntimeError("actual R postfit API reference failed")
 compare_postfit(out)
if __name__=="__main__":run(sys.argv[1],sys.argv[2])
