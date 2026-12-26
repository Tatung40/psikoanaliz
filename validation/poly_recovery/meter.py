"""Single-use Windows supervisor. Run one interpreter at a time (no child fits)."""
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).parent
OUT=Path('validation-output/poly-resources')


def spent():
    return sum(json.loads(p.read_text())['charged'] for p in OUT.glob('*/*.cost'))


def run(name,cap,role='native'):
    remaining=3900-spent()
    if remaining < 3:
        raise SystemExit("budget exhausted")
    cap=min(remaining,cap)
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    cost=folder/(role+'.cost')
    def record(charged,**kw):
        return json.dumps(dict(charged=charged,cap=cap,**kw))+'\n'
    with cost.open('x') as f:
        f.write(record(cap,status='reserved'))
    if role in ('Rcorrect','Rordered','Rscore'):
        script=ROOT/('score.R' if role=='Rscore' else 'reference.R')
        cmd=[str(Path(shutil.which('Rscript')).parent/'x64/Rterm.exe'),'--vanilla','--slave',
             '-f',str(script),'--args',"validation-output/poly-recovery",role]
    else:
        # Direct process handle (avoid the Windows venv launcher).
        module='link' if role=='linkcheck' else role
        command=f'import site,runpy;site.addsitedir({str(Path(sys.prefix)/"Lib/site-packages")!r});runpy.run_module("validation.poly_recovery.{module}",run_name="__main__")'
        cmd=[sys._base_executable,'-B','-X','utf8','-c',command,"validation-output/poly-recovery"]
    start=time.monotonic()
    with (folder/(role+'.log')).open('xb') as log:
        p=subprocess.Popen(cmd,stdout=log,stderr=log)
        handle=w.HANDLE(int(p._handle))
        stamps=(c.c_uint64*4)()
        counters=(c.c_size_t*12)()
        peak=0
        timeout=False
        try:
            while True:
                done=p.poll() is not None
                if not c.windll.kernel32.GetProcessTimes(handle,*[c.byref(stamps,8*i) for i in range(4)]):
                    raise c.WinError()
                cpu=(stamps[2]+stamps[3])/1e7
                if c.windll.psapi.GetProcessMemoryInfo(handle,c.byref(counters),c.sizeof(counters)):
                    peak=max(peak,counters[1])
                if done:
                    break
                if cpu>=cap-1 or time.monotonic()-start>max(300,12*cap):
                    timeout=True
                    p.kill()
                    p.wait()
                else:
                    time.sleep(.1)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
        cost.write_text(record(cpu,cpu=cpu,wall=time.monotonic()-start,peak_MiB=peak/2**20,
                               timeout=timeout,exit=p.returncode))
        print(name,role,cost.read_text(),flush=True)
    return p.returncode==0


if __name__=='__main__':
    role=sys.argv[1]
    if role in ('Rcorrect','Rordered'):
        for idx,files in json.loads((ROOT/'retained.json').read_text()).items():
            d=Path('validation-output/poly-recovery')/idx
            for key,digest in files.items():
                assert hashlib.sha256((d/key).read_bytes()).hexdigest()==digest
    run(role,1500 if role in ('Rcorrect','Rordered') else 900 if role=='native' else 300,role)
