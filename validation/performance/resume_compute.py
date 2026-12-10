"""Inspect preserved failed result and highest measured existing profile; never rerun successful paths."""
import json,pathlib
p=pathlib.Path("prior-compute")
results=json.loads((p/"compute_results.json").read_text())
failed=results["IRT_2PL_likelihood_gradient"]
print("ARCHIVED IRT EXCEPTION:",failed.get("error"),flush=True)
print(failed.get("traceback",""),flush=True)
assert failed.get("passed") is False
report={"IRT_failure":failed,"passed_paths":[k for k,v in results.items() if v.get("passed")],
        "fix":"Bind IRT parameters explicitly; prior late-bound start was overwritten with a timer float."}
for path in sorted(p.glob("CTT_item_statistics*profile.txt")):
    print("EXISTING HIGHEST-COST KERNEL PROFILE:",path.name,flush=True)
    print(path.read_text(),flush=True)
out=pathlib.Path("performance-output");out.mkdir(exist_ok=True)
(out/"prior_failure_adjudication.json").write_text(json.dumps(report,indent=2)+"\n")
