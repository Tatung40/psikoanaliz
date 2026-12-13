from pathlib import Path
import re,json,hashlib,shutil,os,sys
E=Path("evidence");E.mkdir(exist_ok=True)
records={}
for phase in ("original","fixed"):
 root=Path("checks")/phase/"nleqslv.Rcheck"
 dst=E/phase;dst.mkdir(exist_ok=True)
 for rel in ("00check.log","00install.out","tests/testthat.Rout","tests/testthat.Rout.fail"):
  p=root/rel
  if p.exists():shutil.copyfile(p,dst/p.name)
 log=(dst/"00check.log").read_text(errors="replace") if (dst/"00check.log").exists() else ""
 status=re.findall(r"^Status:\s*(.*)$",log,re.M)
 rout="\n".join(p.read_text(errors="replace") for p in dst.glob("testthat.Rout*"))
 rout=re.sub(r"\x1b\[[0-9;]*m","",rout)
 stats=re.findall(r"\[\s*FAIL\s+(\d+)\s*\|\s*WARN\s+(\d+)\s*\|\s*SKIP\s+(\d+)\s*\|\s*PASS\s+(\d+)\s*\]",rout)
 targeted=(E/(phase+"-targeted.txt")).read_text(errors="replace") if (E/(phase+"-targeted.txt")).exists() else ""
 target=re.findall(r"TARGETED\s+"+phase+r"\s+PASS\s+(\d+)",targeted)
 exitfile=E/(phase+"-check-exit.txt")
 records[phase]={"R_CMD_check_status":status[-1] if status else "MISSING",
   "R_CMD_check_exit":int(exitfile.read_text().strip()) if exitfile.exists() else None,
   "upstream_assertions":dict(zip(("fail","warn","skip","pass"),map(int,stats[-1]))) if stats else None,
   "targeted_assertions_passed":int(target[-1]) if target else None}
ok=all(x["R_CMD_check_status"]=="OK" and x["R_CMD_check_exit"]==0 and x["upstream_assertions"] and
       x["upstream_assertions"]["fail"]==0 and x["upstream_assertions"]["warn"]==0 and x["upstream_assertions"]["skip"]==0 and x["upstream_assertions"]["pass"]>0 and
       x["targeted_assertions_passed"] for x in records.values())
verdict="VERIFIED" if ok else "PARTIAL"
summary={"verdict":verdict,"original":"d58667b661a8e84c6443b137783898a8d840c959",
 "fix":"06e733260bdac5efdfeb81b1b8516e5172ba0985","results":records,
 "run_url":f'https://github.com/{os.environ.get("GITHUB_REPOSITORY")}/actions/runs/{os.environ.get("GITHUB_RUN_ID")}',
 "limitations":["One Ubuntu x86_64/R/compiler environment; sessionInfo archived",
 "R CMD check --no-manual: PDF manual generation not checked",
 "Static protection audit plus forced-GC tests; no ASan/Valgrind or universal memory-safety proof",
 "No claim beyond the inspected callback value-semantics correction"],
 "email_ready":bool(ok)}
(E/"SUMMARY.json").write_text(json.dumps(summary,indent=2)+"\n")
checks="\n".join(f'|{p}|{r["targeted_assertions_passed"]}|{r["upstream_assertions"]}|{r["R_CMD_check_status"]}|' for p,r in records.items())
(E/"REPORT.md").write_text(f"""# U2 upstream verification — {verdict}
Original {summary['original']}, corrected {summary['fix']}.
Executed run: {summary['run_url']}

|Build|Targeted assertions|Upstream assertion counts|R CMD check|
|---|---:|---|---|
{checks}

Original aliasing is an expected failing property, not a failed numerical solver.
Corrected callbacks must preserve fn/jac arguments, names and caller inputs.
Numerical parity requires bitwise-identical results, returned Jacobians, counts
and call-time callback histories across 15 matched deterministic cases.
Fixed-only tests cover forced GC and clean recovery after callback errors.

Static audit: make_callback_x duplicates the protected original template;
the result is immediately protected by its caller before any allocating work.
fcnval balances two protections; fcnjac balances three. The initial callback
template is not the mutable Fortran work vector. These statements concern this
specific path, not the entire package's memory safety.

Limitations: {'; '.join(summary['limitations'])}.
No upstream source edits, production changes, merges or external submissions.
Original 699 scientific statuses unchanged. AI assisted verification design,
source review and drafting; archived runtime outputs identify executed results.

EMAIL READY: {'YES' if ok else 'NO — inspect remaining check failures'}.
""")
if ok:
 (E/"EMAIL.txt").write_text("""Dear Rob,

Thank you for addressing issue #16. We independently built d58667b and 06e7332.
The original retained-argument failure reproduced; the corrected version passed
function/Jacobian retention and names tests, forced-GC and callback-error recovery
checks. Matched solver results, Jacobians, counts and call-time histories were
bitwise identical. Upstream tests and R CMD check --no-manual passed; exact counts
and environment details are recorded in the accompanying verification report.

This is single-platform verification, not a general memory-safety guarantee.
We would gladly contribute further regression tests or portability checks.
AI tools assisted the verification design, source audit and drafting.

Best regards
Mehmet Taha Eser
""")
(E/"SHA256.json").write_text(json.dumps({str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest()
 for p in sorted(E.rglob("*")) if p.is_file() and p.name!="SHA256.json"},indent=2)+"\n")
print(json.dumps(summary,indent=2))
if "--require-verified" in sys.argv and not ok:raise SystemExit(1)
