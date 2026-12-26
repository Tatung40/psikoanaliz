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
OUT=Path('validation-output/non-dif-35')


def check():
    base=json.loads((ROOT/'baseline.json').read_text())
    for name,expected in base['files'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
    for row in base['protected']:
        data=Path(row['path']).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==row['baseline_blob']


def spent():
    return sum(json.loads(p.read_text())['charged'] for p in OUT.glob('*/*.cost'))


def run(name,cap,role='native'):
    remaining=3600-spent()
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
    if role in ('R','integral','linkR'):
        script={'R':ROOT/'reference.R','integral':ROOT/'integral.R',
                'linkR':ROOT.parent/'mega_scientific_closure/link_reference.R'}[role]
        cmd=[str(Path(shutil.which('Rscript')).parent/'x64/Rterm.exe'),'--vanilla','--slave',
             '-f',str(script),'--args',str(folder)]
    else:
        # Direct process handle (avoid the Windows venv launcher).
        module='link' if role=='linkcheck' else role
        command=f'import site,runpy;site.addsitedir({str(Path(sys.prefix)/"Lib/site-packages")!r});runpy.run_module("validation.non_dif_35.{module}",run_name="__main__")'
        cmd=[sys._base_executable,'-B','-X','utf8','-c',command,str(folder)]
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
    check()
    for name in sys.argv[1:]:
        if name=='decimal':
            if not run(name,45):
                break
        elif name.startswith('R:'):
            run(name[2:],75 if name.startswith('R:C') and not name.startswith('R:C3') else 240,'R')
        else:
            run(name,180 if name.startswith('A') else 480 if name.startswith('B') else 120)
