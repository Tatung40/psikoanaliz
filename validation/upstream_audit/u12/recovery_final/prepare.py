"""Exact pinned-source amendments. Creates research candidates and byte-exact reversals."""
from pathlib import Path
import difflib, hashlib, json, subprocess, shutil
ROOT=Path(__file__).resolve().parent
OUT=Path("evidence"); OUT.mkdir(exist_ok=True)
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def sub(s,a,b):
    assert s.count(a)==1, (a[:120],s.count(a))
    return s.replace(a,b)
def record(name,original,candidate,path):
    (OUT/(name+".original")).write_text(original)
    (OUT/(name+".candidate")).write_text(candidate)
    diff="".join(difflib.unified_diff(original.splitlines(True),candidate.splitlines(True),
                                     fromfile=path,tofile=path))
    (OUT/(name+".diff")).write_text(diff)
    assert original!=candidate
    return {"original_sha256":sha(original),"candidate_sha256":sha(candidate),"path":path}
helper=(ROOT/"ratio.h").read_text()
fhelper=(ROOT/"ratio.f").read_text()
rpath=Path("rsrc/src/appl/lbfgsb.c")
r=rpath.read_text()
assert sha(r)=="bc7317b9e98c2eb947468ee4578bb2db117460dfcc101fb131879a27197e8748"
tmp=OUT/"v4base"; (tmp/"src/appl").mkdir(parents=True,exist_ok=True)
(tmp/"src/appl/lbfgsb.c").write_text(r)
subprocess.run(["patch","--batch","--fuzz=0","-p0","-i",str((ROOT/"status_v4.diff").resolve())],
               cwd=tmp,check=True)
rv=(tmp/"src/appl/lbfgsb.c").read_text()
rv=sub(rv,"static void active(int,",helper+"\nstatic void active(int,")
rv=sub(rv,"\tp = gamm - *dx + theta;\n\tq = gamm - *dx + gamm + *dp;\n\tr__ = p / q;",
"""\tp = gamm - *dx + theta;
\tif (!u12_case1_ratio(theta,gamm,*dx,*dp,*stx,*stp,p,&r__)) {
\t    q = gamm - *dx + gamm + *dp;
\t    r__ = p / q;
\t}""")
rv=sub(rv,"-gdold > tol * ddum) {","u12_gain_exceeds(-gdold,tol,ddum)) {")
manifest={"R":record("R_A_v4",r,rv,"src/appl/lbfgsb.c")}
(OUT/"R.candidate.c").write_text(rv)
# Forced branch is a separate test build, never the candidate patch.
point='L777:\n/*     Test for termination. */\n'
forced="""    if (stp == 0. && accepted_warning[0] != '\\0') {
        Rprintf("U12_FORCED_POST_WARNING_PGTOL\\n");
        *pgtol = sbgnrm;
    }
"""
(OUT/"R.forced.c").write_text(sub(rv,point,point+forced))
fpath=Path("lb3/src/lbfgsb.f"); f=fpath.read_text()
assert subprocess.check_output(["git","-C","lb3","hash-object","src/lbfgsb.f"],text=True).strip()=="3ec02f061080afb6641393ac357b7db2548480a1"
fv=sub(f,"      double precision gamma,p,q,r,s,sgnd,stpc,stpf,stpq,theta",
         "      logical u12ratio\n      double precision gamma,p,q,r,s,sgnd,stpc,stpf,stpq,theta")
fv=sub(fv,"      implicit none\n      integer          lsave(4)","      implicit none\n      logical u12gain\n      integer          lsave(4)")
fv=sub(fv,"         p = (gamma - dx) + theta\n         q = ((gamma - dx) + gamma) + dp\n         r = p/q",
"""         p = (gamma - dx) + theta
         if (.not.u12ratio(theta,gamma,dx,dp,stx,stp,p,r)) then
           q = ((gamma - dx) + gamma) + dp
           r = p/q
         endif""")
marker="      if ((fold - f) .le. tol*ddum) then\n"
fv=sub(fv,marker,marker+"""         if (stp.eq.0d0.and.f.eq.fold.and.
     +       icsave.ge.23.and.icsave.le.26.and.
     +       u12gain(-gdold,tol,ddum)) then
           itask=icsave
           goto 999
         endif
""")
fv+="\n"+fhelper
manifest["Fortran"]=record("lb3_Fortran_A_v4",f,fv,"src/lbfgsb.f")
(OUT/"lb3.Fortran.candidate.f").write_text(fv)
fp=" 777  continue\n\nc     Test for termination.\n"
assert fv.count(fp)==1
(OUT/"lb3.Fortran.forced.f").write_text(sub(fv,fp,fp+"""      if (stp.eq.0d0.and.icsave.ge.23.and.icsave.le.26) then
        pgtol=sbgnrm
        print *, 'U12_FORCED_FORTRAN_PGTOL'
      endif
"""))
cpath=Path("lb3/src/lbfgsb_cpp.cpp"); c=cpath.read_text()
assert subprocess.check_output(["git","-C","lb3","hash-object","src/lbfgsb_cpp.cpp"],text=True).strip()=="886ab2063603302379db8efd52c81da2b15e8d24"
cv=sub(c,"namespace lbfgsb3c_cpp {",helper+"\nnamespace lbfgsb3c_cpp {")
cv=sub(cv,"  double p = (gamma - dx) + theta;\n  double q = ((gamma - dx) + gamma) + dp;\n  double r = p / q;",
"""  double p = (gamma - dx) + theta;
  double r;
  if (!u12_case1_ratio(theta,gamma,dx,dp,stx,stp,p,&r)) {
    double q = ((gamma - dx) + gamma) + dp;
    r = p / q;
  }""")
marker="    if ((fold - f) <= tol * ddum) {\n"
cv=sub(cv,marker,marker+"""      if (stp == 0. && f == fold && icsave >= 23 && icsave <= 26 &&
          u12_gain_exceeds(-gdold,tol,ddum)) {
        itask = icsave;
        return kSave;
      }
""")
# Preserve maxit (function-evaluation count) first, then allow the engine to
# check PGTOL/warning before zero-step x-tolerance can report success.
cv=sub(cv,"int n, double rtol, double atol, int trace, const Printer *pr) {\n  if (maxit < fncount)",
          "int n, double rtol, double atol, int trace, const Printer *pr,\n             bool zeroWarning) {\n  if (maxit < fncount)")
cv=sub(cv,"  if (xConverged(lastx, x, n, rtol, atol)) {",
          "  if (!zeroWarning && xConverged(lastx, x, n, rtol, atol)) {")
cv=sub(cv,"      itask2 = newXStop(maxit, fncount[0], lastx.data(), x, n, rtol, atol,\n                        trace, pr);",
"""      const bool zeroWarning = icsave >= 23 && icsave <= 26 &&
          dsave[13] == 0. && *Fmin == dsave[1] &&
          u12_gain_exceeds(-dsave[14],dsave[2],
                          dmax3(fabs(dsave[1]),fabs(*Fmin),1.));
      itask2 = newXStop(maxit, fncount[0], lastx.data(), x, n, rtol, atol,
                         trace, pr, zeroWarning);""")
manifest["C++_and_shared_driver"]=record("lb3_Cpp_driver_A_v4",c,cv,"src/lbfgsb_cpp.cpp")
(OUT/"lb3.Cpp.candidate.cpp").write_text(cv)
point="  Step newX() {\n"
(OUT/"lb3.Cpp.forced.cpp").write_text(sub(cv,point,point+"""    if (stp == 0. && icsave >= 23 && icsave <= 26) {
      sbgnrm = pgtol;
      say(pr, "U12_FORCED_CPP_PGTOL\\n");
    }
"""))
# The Fortran and C++ candidate patches must reverse byte-exactly.
for key,name in (("R","R_A_v4"),("Fortran","lb3_Fortran_A_v4"),
                 ("C++_and_shared_driver","lb3_Cpp_driver_A_v4")):
    d=manifest[key]
    patchfile=OUT/(name+".diff")
    temp=OUT/("reverse_"+name)
    (temp/d["path"]).parent.mkdir(parents=True,exist_ok=True)
    (temp/d["path"]).write_text((OUT/(name+".candidate")).read_text())
    subprocess.run(["patch","--batch","--fuzz=0","-R","-p0","-i",str(patchfile.resolve())],cwd=temp,check=True)
    assert sha((temp/d["path"]).read_text())==d["original_sha256"]
(OUT/"MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest,indent=2))
