"""Append-only durable ledger and Windows subtree watchdog (no pilot entry point)."""
import hashlib
import json
import math
import os
from pathlib import Path
import time


def encode(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode('utf-8')


class Ledger:
    """Exclusive OS lock; chained, fsynced JSONL; torn records fail closed, never truncate."""
    def __init__(self,path,context):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=open(str(path)+'.lock','a+b')
        try:
            if os.fstat(self.lock.fileno()).st_size==0: self.lock.write(b'0'); self.lock.flush()
            self.lock.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:
            self.lock.close(); raise
        self.events=[]; previous='0'*64
        try:
            if self.path.exists():
                for line in self.path.read_bytes().splitlines(keepends=True):
                    if not line.endswith(b'\n'): raise ValueError('Torn ledger; preserve and investigate, never truncate')
                    record=json.loads(line); digest=record.pop('digest')
                    if record['seq']!=len(self.events) or record['previous']!=previous or hashlib.sha256(encode(record)).hexdigest()!=digest: raise ValueError('Ledger chain mismatch')
                    self.events.append(record); previous=digest
            self.previous=previous
            if not self.events: self.append('CONTEXT',None,context)
            elif self.events[0]['data']!=context: raise ValueError('Resume context changed')
        except BaseException:
            self.close(); raise

    def append(self,kind,key,data):
        record=dict(seq=len(self.events),previous=self.previous,kind=kind,key=key,data=data,time_ns=time.time_ns())
        digest=hashlib.sha256(encode(record)).hexdigest()
        with open(self.path,'ab',buffering=0) as f:
            f.write(encode(dict(record,digest=digest))+b'\n'); os.fsync(f.fileno())
        self.events.append(record); self.previous=digest

    def state(self):
        attempts={}
        for e in self.events:
            if e['kind']=='START':
                if e['key'] in attempts: raise ValueError('Duplicate attempt; no replacement allowed')
                reserve=e['data']['reserved_cpu_seconds']
                if isinstance(reserve,bool) or not math.isfinite(reserve) or reserve<=0: raise ValueError('Invalid CPU reservation')
                attempts[e['key']]=dict(start=e['data'],result=None)
            elif e['kind']=='RESULT':
                if e['key'] not in attempts or attempts[e['key']]['result'] is not None: raise ValueError('Duplicate/orphan result')
                self.charge(e['data'],attempts[e['key']]['start']['reserved_cpu_seconds'])
                attempts[e['key']]['result']=e['data']
        return attempts

    def start(self,key,data):
        if key in self.state(): raise ValueError('Attempt already reserved; no redraw')
        reserve=data['reserved_cpu_seconds']
        if isinstance(reserve,bool) or not math.isfinite(reserve) or reserve<=0: raise ValueError('Invalid CPU reservation')
        self.append('START',key,data)

    def finish(self,key,data):
        state=self.state()
        if key not in state or state[key]['result'] is not None: raise ValueError('Attempt already terminal or absent')
        self.charge(data,state[key]['start']['reserved_cpu_seconds'])
        self.append('RESULT',key,data)

    @staticmethod
    def charge(data,reserve):
        measured=data['cpu_seconds']; charged=data.get('charged_cpu_seconds',measured)
        if measured is not None and (isinstance(measured,bool) or not math.isfinite(measured) or measured<0): raise ValueError('Invalid CPU accounting')
        if charged is None or not math.isfinite(charged) or charged<(reserve if measured is None else measured): raise ValueError('CPU under-accounting')
        if data.get('inference','WITHHELD')!='WITHHELD': raise ValueError('Inference release prohibited')
        return charged

    def recover_interrupted(self):
        for key,a in self.state().items():
            if a['result'] is None:
                self.finish(key,dict(status='INTERRUPTED',cpu_seconds=None,charged_cpu_seconds=a['start']['reserved_cpu_seconds'],cpu_basis='Conservative full reservation: measured process accounting unavailable after crash',contrasts=[],inference='WITHHELD'))

    def cpu_used(self):
        return sum(self.charge(a['result'],a['start']['reserved_cpu_seconds']) if a['result'] is not None else a['start']['reserved_cpu_seconds'] for a in self.state().values())

    def close(self):
        if not self.lock.closed: self.lock.close()  # OS releases lock even on parent death

    def __enter__(self): return self
    def __exit__(self,*args): self.close()


def watch(job,cpu_limit,wall_limit,clock=time.monotonic,parent_cpu=time.process_time,sleep=time.sleep,guard=.25):
    """Count subtree user+kernel and supervisor CPU; kill before either ceiling.

    Windows job enforces a kernel user-time limit in addition to monitoring total
    CPU. A single-core job affinity also bounds subtree CPU by elapsed wall time.
    The guard reserves shutdown/accounting time; a smaller execution allowance is
    not a changed scientific threshold. Exceptions always close/kill the subtree.
    """
    start=clock(); base=parent_cpu(); reason='COMPLETED'
    try:
        while job.active():
            wall=clock()-start; cpu=job.cpu_seconds()+parent_cpu()-base
            if cpu>=max(0,cpu_limit-guard): reason='CPU_TIMEOUT'; job.kill(); break
            if wall>=max(0,wall_limit-guard): reason='WALL_TIMEOUT'; job.kill(); break
            sleep(min(.02,max(.001,wall_limit-wall)))
        job.wait()
        child_cpu=job.cpu_seconds(); supervisor_cpu=parent_cpu()-base
        return dict(status=reason,exit_code=job.exit_code(),child_cpu_seconds=child_cpu,supervisor_cpu_seconds=supervisor_cpu,cpu_seconds=child_cpu+supervisor_cpu,wall_seconds=clock()-start,processes_spawned=job.total_processes() if hasattr(job,'total_processes') else None)
    finally: job.close()


class WindowsJob:
    """Create suspended, attach before any worker instruction, then resume.

    KILL_ON_JOB_CLOSE includes descendants. No breakaway permission is granted.
    Non-Windows execution is refused; tests inject a deterministic fake job.
    """
    def __init__(self,argv,cwd,log,cpu_limit):
        if os.name!='nt': raise RuntimeError('Scientific execution requires the registered local Windows job backend')
        import ctypes as C
        from ctypes import wintypes as W
        import subprocess,msvcrt
        self.C=C; self.k=C.WinDLL('kernel32',use_last_error=True)
        class BASIC(C.Structure):
            _fields_=[('process_time',C.c_longlong),('job_time',C.c_longlong),('flags',W.DWORD),('min_ws',C.c_size_t),('max_ws',C.c_size_t),('active_limit',W.DWORD),('affinity',C.c_size_t),('priority',W.DWORD),('scheduling',W.DWORD)]
        class IO(C.Structure): _fields_=[('v'+str(i),C.c_ulonglong) for i in range(6)]
        class EXT(C.Structure): _fields_=[('basic',BASIC),('io',IO),('pm',C.c_size_t),('jm',C.c_size_t),('pp',C.c_size_t),('pj',C.c_size_t)]
        class ACCOUNT(C.Structure): _fields_=[('user',C.c_longlong),('kernel',C.c_longlong),('period_user',C.c_longlong),('period_kernel',C.c_longlong),('faults',W.DWORD),('total',W.DWORD),('active',W.DWORD),('terminated',W.DWORD)]
        class STARTUP(C.Structure):
            _fields_=[('cb',W.DWORD),('reserved',W.LPWSTR),('desktop',W.LPWSTR),('title',W.LPWSTR),('x',W.DWORD),('y',W.DWORD),('xs',W.DWORD),('ys',W.DWORD),('xc',W.DWORD),('yc',W.DWORD),('fill',W.DWORD),('flags',W.DWORD),('show',W.WORD),('nreserved',W.WORD),('preserved',C.c_void_p),('stdin',W.HANDLE),('stdout',W.HANDLE),('stderr',W.HANDLE)]
        class PROCESS(C.Structure): _fields_=[('process',W.HANDLE),('thread',W.HANDLE),('pid',W.DWORD),('tid',W.DWORD)]
        signatures={
            'CreateJobObjectW':([C.c_void_p,W.LPCWSTR],W.HANDLE),
            'SetInformationJobObject':([W.HANDLE,C.c_int,C.c_void_p,W.DWORD],W.BOOL),
            'QueryInformationJobObject':([W.HANDLE,C.c_int,C.c_void_p,W.DWORD,C.c_void_p],W.BOOL),
            'GetCurrentProcess':([],W.HANDLE), 'GetProcessAffinityMask':([W.HANDLE,C.c_void_p,C.c_void_p],W.BOOL),
            'CreateProcessW':([W.LPCWSTR,W.LPWSTR,C.c_void_p,C.c_void_p,W.BOOL,W.DWORD,C.c_void_p,W.LPCWSTR,C.POINTER(STARTUP),C.POINTER(PROCESS)],W.BOOL),
            'AssignProcessToJobObject':([W.HANDLE,W.HANDLE],W.BOOL),'ResumeThread':([W.HANDLE],W.DWORD),
            'TerminateJobObject':([W.HANDLE,W.UINT],W.BOOL),'TerminateProcess':([W.HANDLE,W.UINT],W.BOOL),
            'GetExitCodeProcess':([W.HANDLE,C.POINTER(W.DWORD)],W.BOOL),'CloseHandle':([W.HANDLE],W.BOOL),
            'SetHandleInformation':([W.HANDLE,W.DWORD,W.DWORD],W.BOOL)}
        for name,(args,result) in signatures.items(): getattr(self.k,name).argtypes=args; getattr(self.k,name).restype=result
        self.ACCOUNT=ACCOUNT; self.job=self.k.CreateJobObjectW(None,None); self.process=None
        if not self.job: raise C.WinError(C.get_last_error())
        try:
            accessible=C.c_size_t(); system=C.c_size_t()
            if not self.k.GetProcessAffinityMask(self.k.GetCurrentProcess(),C.byref(accessible),C.byref(system)): raise C.WinError(C.get_last_error())
            limit=EXT(); limit.basic.flags=0x2000|0x10|0x4
            limit.basic.affinity=accessible.value & -accessible.value
            limit.basic.job_time=max(1,int(max(0,cpu_limit-.25)*1e7))
            if not self.k.SetInformationJobObject(self.job,9,C.byref(limit),C.sizeof(limit)): raise C.WinError(C.get_last_error())
            info=STARTUP(); info.cb=C.sizeof(info); info.flags=0x100; process=PROCESS()
            environment=os.environ.copy()
            for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'): environment[key]='1'
            environment['PYTHONUTF8']='1'
            block=C.create_unicode_buffer('\0'.join(k+'='+v for k,v in sorted(environment.items()))+'\0\0')
            with open(log,'ab',buffering=0) as output:
                handle=msvcrt.get_osfhandle(output.fileno())
                if not self.k.SetHandleInformation(handle,1,1): raise C.WinError(C.get_last_error())
                info.stdout=handle; info.stderr=handle
                command=C.create_unicode_buffer(subprocess.list2cmdline(argv))
                if not self.k.CreateProcessW(None,command,None,None,True,0x4|0x400,block,str(cwd),C.byref(info),C.byref(process)): raise C.WinError(C.get_last_error())
            self.process=process.process
            try:
                if not self.k.AssignProcessToJobObject(self.job,self.process): raise C.WinError(C.get_last_error())
                if self.k.ResumeThread(process.thread)==0xffffffff: raise C.WinError(C.get_last_error())
            except BaseException:
                self.k.TerminateProcess(self.process,1); raise
            finally: self.k.CloseHandle(process.thread)
        except BaseException: self.close(); raise

    def accounting(self):
        info=self.ACCOUNT()
        if not self.k.QueryInformationJobObject(self.job,1,self.C.byref(info),self.C.sizeof(info),None): raise self.C.WinError(self.C.get_last_error())
        return info
    def active(self): return self.accounting().active>0
    def total_processes(self): return self.accounting().total
    def cpu_seconds(self):
        a=self.accounting(); return (a.user+a.kernel)/1e7
    def kill(self): self.k.TerminateJobObject(self.job,1)
    def wait(self):
        while self.active(): time.sleep(.005)
    def exit_code(self):
        from ctypes import wintypes as W
        value=W.DWORD()
        if not self.k.GetExitCodeProcess(self.process,self.C.byref(value)): raise self.C.WinError(self.C.get_last_error())
        return value.value
    def close(self):
        if self.job: self.k.CloseHandle(self.job); self.job=None
        if self.process: self.k.CloseHandle(self.process); self.process=None
