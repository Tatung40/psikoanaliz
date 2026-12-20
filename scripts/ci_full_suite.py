"""CI-only full-collection partitioning. Never changes tests, marks, assertions or estimators."""
import argparse,contextlib,hashlib,io,json,os,resource,time,subprocess
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,indent=2)+"\n")
def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def collect():
 class Inventory:
  def pytest_collection_finish(self,session):self.ids=[x.nodeid for x in session.items]
 p=Inventory()
 with contextlib.redirect_stdout(io.StringIO()):
  code=pytest.main(["--collect-only","-q"],plugins=[p])
 if code!=0:raise RuntimeError("Default pytest collection failed: "+str(code))
 assert len(p.ids)==len(set(p.ids))and p.ids
 return p.ids
def partition(ids,weights,count):
 groups=defaultdict(list)
 for n in ids:groups[n.split("::")[0]].append(n)
 loads=[0.]*count;shards=[[]for _ in range(count)]
 costs={p:float(weights.get(p,max(1.,len(v))))for p,v in groups.items()}
 for path in sorted(groups,key=lambda p:(-costs[p],p)):
  k=min(range(count),key=lambda j:(loads[j],j));shards[k]+=groups[path];loads[k]+=costs[path]
 flat=[n for s in shards for n in s];assert Counter(flat)==Counter(ids)and all(shards)
 return shards,loads
def source_hashes(ids):
 return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()for p in sorted({n.split("::")[0]for n in ids})}
def expected_skips(ref,ids):
 known=set(ref["expected_skips"])
 assert known<=set(ids),"Baseline skipped tests were removed or renamed"
 policy=read(ROOT/"scripts/ci_skip_policy.json")
 additions={r["nodeid"]for r in policy["additional_skips"]}
 assert policy["baseline_expected_skips_unchanged"]==39
 assert additions=={"tests/test_4pl_batch_production.py::test_archived_D4_artifact_and_one_production_fit","tests/test_joint_pilot_infrastructure.py::test_real_windows_job_stops_tiny_non_scientific_cpu_loop","tests/test_joint_pilot_infrastructure.py::test_real_windows_job_accounts_and_kills_descendants"}
 assert not known&additions
 return sorted(known|(additions&set(ids)))
def bootstrap(args):
 ids=collect();ref=read(args.reference);observed="".join(b["outcomes"]for b in ref["blocks"])
 assert len(ids)>=len(observed)and len(observed)==2592 and observed.count("s")==39
 weights=defaultdict(float);start=datetime.fromisoformat(ref["pytest_started"].replace("Z","+00:00"));cursor=0
 for block in ref["blocks"]:
  end=datetime.fromisoformat(block["timestamp"].replace("Z","+00:00"));dt=(end-start).total_seconds();assert dt>=0
  for n in ids[cursor:cursor+len(block["outcomes"])]:weights[n.split("::")[0]]+=dt/len(block["outcomes"])
  cursor+=len(block["outcomes"]);assert int(100*cursor/len(ids))==block["percent"];start=end
 for n in ids[cursor:]:weights[n.split("::")[0]]+=12.
 reference=dict(schema=1,source_run=ref["source_run"],source_commit=ref["source_commit"],precision="Coarse72-result timing blocks, not measured per-test durations; no single-test attribution.",files=dict(weights),expected_skips=[ids[i]for i,x in enumerate(observed)if x=="s"],baseline_collection_count=len(ids),baseline_collection_sha256=digest(ids),baseline_test_source_hashes=source_hashes(ids),unobserved_tail_nodes=ids[cursor:],unobserved_tail_cost_seconds_per_test=12,scientific_budget_charged_seconds=0)
 write(args.output,reference)
 shards,loads=partition(ids,weights,6)
 print("CI_BOOTSTRAP="+json.dumps(dict(total=len(ids),expected_skips=len(reference["expected_skips"]),loads=loads,largest_files=sorted(weights.items(),key=lambda x:-x[1])[:12],unobserved_tail=ids[cursor:])))
def plan(args):
 ids=collect();ref=read(args.reference);shards,loads=partition(ids,ref["files"],args.shards)
 expected=expected_skips(ref,ids)
 out=dict(schema=1,all_nodeids=ids,inventory_sha256=digest(ids),test_source_hashes=source_hashes(ids),shards=shards,predicted_seconds=loads,expected_skips=expected,source=os.environ.get("GITHUB_SHA"),baseline_inventory_equal=ref["baseline_collection_sha256"]==digest(ids),baseline_sources_equal=ref["baseline_test_source_hashes"]==source_hashes(ids),scientific_budget_charged_seconds=0)
 # The infrastructure repair changes no test code or discovery configuration.
 if os.environ.get("CI_REQUIRE_BASELINE_EQUIVALENCE")=="1":
  assert out["baseline_inventory_equal"]and out["baseline_sources_equal"]
 write(args.output,out);print("CI_PLAN="+json.dumps({k:v for k,v in out.items()if k not in("all_nodeids","shards","test_source_hashes","expected_skips")}))
def run(args):
 plan=read(args.plan);selected=plan["shards"][args.index];reports={};start=time.monotonic();before=resource.getrusage(resource.RUSAGE_SELF);child=resource.getrusage(resource.RUSAGE_CHILDREN)
 class Selection:
  @pytest.hookimpl(trylast=True)
  def pytest_collection_modifyitems(self,session,config,items):
   assert [x.nodeid for x in items]==plan["all_nodeids"],"Shard default discovery differs from canonical full collection"
   assert source_hashes([x.nodeid for x in items])==plan["test_source_hashes"]
   chosen=set(selected);drop=[x for x in items if x.nodeid not in chosen];items[:]=[x for x in items if x.nodeid in chosen]
   assert {x.nodeid for x in items}==chosen
   config.hook.pytest_deselected(items=drop)
  def pytest_runtest_logreport(self,report):
   reports.setdefault(report.nodeid,{})[report.when]=dict(outcome=report.outcome,seconds=report.duration)
 code=int(pytest.main(["-q","-rs","--durations=25","--junitxml="+str(Path(args.output).with_suffix(".xml"))],plugins=[Selection()]))
 after=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
 cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+children.ru_utime+children.ru_stime-child.ru_utime-child.ru_stime
 out=dict(index=args.index,inventory_sha256=plan["inventory_sha256"],selected_nodeids=selected,reports=reports,exitcode=code,elapsed_seconds=time.monotonic()-start,CPU_seconds=cpu,scientific_budget_charged_seconds=0)
 write(args.output,out);print("CI_SHARD="+json.dumps({k:v for k,v in out.items()if k not in("selected_nodeids","reports")}));return code
def verify(args):
 plan=read(args.plan);assert plan["expected_skips"]==expected_skips(read(args.reference),plan["all_nodeids"]);paths=sorted(Path(args.results).rglob("shard-*.json"));rows=[read(p)for p in paths];assert len(rows)==len(plan["shards"])
 assert {r["index"]for r in rows}==set(range(len(rows)))
 covered=[];outcomes={};costs=[]
 for r in rows:
  assert r["exitcode"]==0 and r["inventory_sha256"]==plan["inventory_sha256"]
  assert r["selected_nodeids"]==plan["shards"][r["index"]]
  assert set(r["reports"])==set(r["selected_nodeids"]),"Omitted or extraneous executed tests"
  covered+=r["selected_nodeids"]
  for node,phases in r["reports"].items():
   values=[p["outcome"]for p in phases.values()]
   if "failed"in values:outcome="failed"
   elif "skipped"in values:outcome="skipped"
   else:
    assert phases.get("call",{}).get("outcome")=="passed";outcome="passed"
   assert node not in outcomes;outcomes[node]=outcome
  costs.append(dict(index=r["index"],CPU_seconds=r["CPU_seconds"],elapsed_seconds=r["elapsed_seconds"]))
 assert Counter(covered)==Counter(plan["all_nodeids"]),"Full inventory must execute exactly once"
 skipped=sorted(n for n,v in outcomes.items()if v=="skipped")
 assert skipped==plan["expected_skips"],"Skip inventory changed; no silent skip addition/removal"
 out=dict(inventory_sha256=plan["inventory_sha256"],total=len(covered),outcomes=dict(Counter(outcomes.values())),inventory_exactly_once=True,skip_inventory_unchanged=True,baseline_skip_count=len(read(args.reference)["expected_skips"]),dedicated_skip_ids=sorted(set(skipped)-set(read(args.reference)["expected_skips"])),dedicated_skips_count_as_pass=False,baseline_inventory_equal=plan["baseline_inventory_equal"],baseline_sources_equal=plan["baseline_sources_equal"],shards=costs,CPU_seconds=sum(r["CPU_seconds"]for r in rows),reused_CPU_seconds=sum(r.get("reused_CPU_seconds",0)for r in rows),source_runs=[r.get("source_run")for r in rows],retested_nodeids=[n for r in rows for n in r.get("retested_nodeids",[])],scientific_budget_charged_seconds=0)
 write(args.output,out);print("CI_FULL_EQUIVALENCE="+json.dumps(out))
class ReportCollector:
 def __init__(self,reports):self.reports=reports
 def pytest_runtest_logreport(self,report):self.reports.setdefault(report.nodeid,{})[report.when]=dict(outcome=report.outcome,seconds=report.duration)
def reuse(args):
 plan=read(args.plan);old=read(args.old_plan);row=read(args.old_result)
 assert old["source"]=="1d58115061bf263219f0ec1a88f527048fcc7fd2"
 assert old["all_nodeids"]==plan["all_nodeids"]and old["test_source_hashes"]==plan["test_source_hashes"]
 assert row["exitcode"]==0 and row["inventory_sha256"]==plan["inventory_sha256"]and row["index"]==args.index
 assert row["selected_nodeids"]==plan["shards"][args.index]
 assert set(row["reports"])==set(row["selected_nodeids"])
 subprocess.run(["git","fetch","--no-tags","--depth=1","origin",old["source"]],check=True,capture_output=True)
 changed=subprocess.check_output(["git","diff","--name-only",old["source"],"HEAD"],text=True).splitlines()
 allowed={"scripts/ci_full_suite.py","scripts/ci_timing_blocks.json","scripts/ci_timing_reference.json",".github/workflows/ci-shard-inventory.yml",".github/workflows/pytest.yml","docs/CI_SHARDING.md"}
 assert set(changed)<=allowed,"Cached tests cannot certify changed production/test/dependency sources"
 skipped=[n for n,p in row["reports"].items()if any(v["outcome"]=="skipped"for v in p.values())]
 retest=sorted(set(skipped)-set(plan["expected_skips"]))
 assert set(retest)<={"tests/test_raschpy_mfrm.py::test_tam_engine_files_untouched"}
 original_cost=row["CPU_seconds"];start=time.monotonic();cpu=time.process_time();child=resource.getrusage(resource.RUSAGE_CHILDREN);reports={}
 if retest:
  code=int(pytest.main(["-q","-rs","--junitxml="+str(Path(args.output).with_suffix(".xml")),*retest],plugins=[ReportCollector(reports)]))
  assert code==0 and set(reports)==set(retest)
  assert all(p.get("call",{}).get("outcome")=="passed"and all(v["outcome"]=="passed"for v in p.values())for p in reports.values())
  row["reports"].update(reports)
 children=resource.getrusage(resource.RUSAGE_CHILDREN)
 row.update(CPU_seconds=time.process_time()-cpu+children.ru_utime+children.ru_stime-child.ru_utime-child.ru_stime,elapsed_seconds=time.monotonic()-start,reused_CPU_seconds=original_cost,source_run=47987922583,source_head="9340a479693428e4a44362eb68ae7131f51b1e8d",source_equivalence_diff=changed,retested_nodeids=retest,current_source=os.environ.get("GITHUB_SHA"))
 write(args.output,row);print("CI_CACHED_SHARD="+json.dumps({k:v for k,v in row.items()if k not in("reports","selected_nodeids")}))
def selftest():
 manager=pytest.PytestPluginManager();manager.register(ReportCollector({})) # actual hookspec validation, no test execution
 ids=["a.py::a","a.py::b","b.py::a","c.py::a"];shards,loads=partition(ids,{"a.py":8,"b.py":5,"c.py":3},2)
 assert Counter(n for s in shards for n in s)==Counter(ids)
 assert any(set(s)=={"a.py::a","a.py::b"}for s in shards)
 assert max(loads)==8 and min(loads)==8
 assert expected_skips({"expected_skips":["a"]},["a","b"])==["a"]
 try:expected_skips({"expected_skips":["a"]},["b"])
 except AssertionError:pass
 else:raise AssertionError("Removing a baseline-skipped test must fail")
 print("CI_PARTITION_SELFTEST=PASS")
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("command",choices=["bootstrap","plan","run","verify","reuse","selftest"]);p.add_argument("--reference",default="scripts/ci_timing_reference.json");p.add_argument("--output",default="ci-output/PLAN.json");p.add_argument("--plan",default="ci-output/PLAN.json");p.add_argument("--results",default="ci-results");p.add_argument("--old-plan");p.add_argument("--old-result");p.add_argument("--index",type=int,default=0);p.add_argument("--shards",type=int,default=6);a=p.parse_args()
 if a.command=="selftest":selftest()
 else:
  code=globals()[a.command](a)
  if code:raise SystemExit(code)
