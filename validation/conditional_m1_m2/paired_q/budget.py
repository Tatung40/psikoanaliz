"""One isolated Windows job per dataset, hard memory and aggregate CPU controls."""
import ctypes as C, subprocess,time
from ctypes import wintypes as W
api=C.WinDLL('kernel32',use_last_error=True)
def bind(name,rest,*args):
    f=getattr(api,name);f.argtypes=args;f.restype=rest;return f
H=C.c_void_p
D=C.c_uint32
create=bind('CreateJobObjectW',H,H,H)
assign=bind('AssignProcessToJobObject',D,H,H)
setjob=bind('SetInformationJobObject',D,H,D,H,D)
query=bind('QueryInformationJobObject',D,H,D,H,D,H)
close=bind('CloseHandle',D,H)
kill=bind('TerminateJobObject',D,H,D)
def check(ok):
    if not ok:raise C.WinError(C.get_last_error())
def bounded(cmd,remaining,wall):
    assert C.sizeof(H)==8 and 0<remaining<=5400 and 0<wall<=900
    start=time.monotonic()
    job=create(None,None);check(job)
    info=C.create_string_buffer(144)
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows x64
    C.c_int64.from_buffer(info,8).value=int(remaining*10**7)
    D.from_buffer(info,16).value=0x2000|0x200|0x4
    C.c_uint64.from_buffer(info,120).value=2**31
    child=None
    def usage():
        a=C.create_string_buffer(48)
        check(query(job,1,a,len(a),None))
        check(query(job,9,info,len(info),None))
        cpu=sum(C.c_int64.from_buffer(a,i).value for i in (0,8))*1e-7
        return cpu,time.monotonic()-start,C.c_uint64.from_buffer(info,136).value
    try:
        check(setjob(job,9,info,len(info)))
        child=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        check(assign(job,int(child._handle)))
        child.stdin.write(b'GO\n');child.stdin.close()
        while child.poll() is None:
            cpu,elapsed,rss=usage()
            if elapsed>=wall or cpu>=remaining or rss>=2**31:raise TimeoutError(usage())
            try:child.wait(timeout=min(.05,wall-elapsed))
            except subprocess.TimeoutExpired:pass
        result=usage()
        if child.returncode or result[0]>=remaining or result[1]>=wall or result[2]>=2**31:
            raise RuntimeError(child.returncode,result)
        return result
    finally:
        if child and child.poll() is None:
            kill(job,1);child.kill();child.wait()
        close(job)
if __name__=='__main__':
    import sys
    print(bounded([sys.executable,'-B','-c',"assert input()=='GO'"],30,30))
