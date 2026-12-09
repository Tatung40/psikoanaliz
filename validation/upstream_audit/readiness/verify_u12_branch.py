"""New synthetic branch coverage, NOT another optimizer build/battery or trigger-portability claim."""
import hashlib, json, pathlib, shutil, subprocess, urllib.request
root = pathlib.Path(__file__).resolve().parent
patch = (root.parent / "u12/submission/lbfgsb_warning_status.diff").read_text()
added = "\n".join(l[1:] for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
assert "sbgnrm > *pgtol" in added and "goto L999" in added
# Retrieve immutable source by Git blob; independently verify its content address.
blob = "a1e53127128b21451273a4f15de7c8d3e2c3e20d"
req = urllib.request.Request(f"https://api.github.com/repos/wch/r-source/git/blobs/{blob}",
                             headers={"Accept":"application/vnd.github.raw+json"})
raw = urllib.request.urlopen(req, timeout=30).read()
assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest() == blob
src = raw.decode()
start = src.rindex("static void projgr(int n,")
end = src.index("} /* projgr */",start)+len("} /* projgr */")
projgr = src[start:end]
prefix = r"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#define max(a,b) ((a)>(b)?(a):(b))
#define F77_CALL(name) name
static void dcopy(int*n,double*x,int*ix,double*y,int*iy) {
    for(int i=0;i<*n;i++) y[i*(*iy)]=x[i*(*ix)];
}
"""
wrapper = r"""
static int branch(int scenario) {
    int n=1,info=0,iback=1,c__1=1,nbd[2]={0,2};
    double l[2]={0,0},u[2]={0,1},x[2]={0,.5},g[2]={0,-2};
    double t[2]={0,.4},r[2]={0,-3},value=.1,*f=&value,fold=.1;
    double gdold=-1,tol=1e-12,pg=1e-8,*pgtol=&pg,sbgnrm=-1,d__1,d__2,ddum;
    char task[60]="NEW_X",csave[60]="WARNING: ROUNDING ERRORS PREVENT PROGRESS";
    switch(scenario) {
    case 1: pg=.5; break;          /* equal PGTOL, all outer gates true */
    case 2: pg=.5-1e-8; break;     /* just failing PGTOL */
    case 3: g[1]=0; break;         /* stationary evaluated interior point */
    case 4: x[1]=1; break;         /* bound optimum, raw gradient -2 */
    case 5: info=1; break;
    case 6: iback=20; break;
    case 7: strcpy(csave,"CONVERGENCE"); break;
    case 8: value=.09; break;      /* real decrease */
    case 9: gdold=-tol; break;     /* predicted gain equals tolerance */
    case 10: value=.2; break;      /* worse trial restores previous state */
    case 11: strcpy(task,"FG_LNSRCH"); break;
    }
"""
tail = r"""
    assert(strncmp(task,"NEW_X",5)==0 || scenario==11);
    return 0;
L999:
    assert(strncmp(task,"WARN",4)==0);
    if(scenario==10) assert(x[1]==.4 && g[1]==-3 && *f==fold);
    else assert(x[1]==.5 && g[1]==-2 && *f==fold);
    return 51;
}
int main(void) {
    for(int s=0;s<12;s++) {
        int expect=(s==0||s==2||s==10)?51:0;
        assert(branch(s)==expect);
    }
    puts("12 exact-v3 decision cases passed");
    return 0;
}
"""
out = root / "verification-output"
out.mkdir(exist_ok=True)
cfile = out/"u12_branch.c"
cfile.write_text(prefix+projgr+wrapper+added+tail)
results = {}
for compiler in ("gcc","clang"):
    exe = shutil.which(compiler)
    assert exe, f"missing compiler: {compiler}"
    binary = out/f"u12_branch_{compiler}"
    subprocess.run([exe,"-std=c99","-O2","-Wall","-Wextra","-Werror",str(cfile),"-lm","-o",str(binary)],check=True)
    run = subprocess.run([str(binary)],check=True,text=True,capture_output=True)
    results[compiler] = run.stdout.strip()
report = dict(source_blob=blob,patch_sha256=hashlib.sha256(patch.encode()).hexdigest(),
              cases_per_compiler=12,results=results,
              scope="synthetic exact-patch decision/projgr coverage only; no optim trajectory, architecture or dcstep-trigger portability claim")
(out/"u12_branch.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
