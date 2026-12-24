"""Paired six-sentinel launcher. Run in research scratch, assertions mandatory."""
import sys
if not __debug__:raise RuntimeError("assertions required")
if len(sys.argv)>1 and sys.argv[1]=='worker':
    if input()!='GO':raise RuntimeError('job binding')
from cross import *
from budget import bounded
from python_audit import rss
from importlib import metadata
import datetime,traceback
manifest=ROOT/'continuation.json'
pins=[["paired_2dfadadd/manifest.json","206f027d5f5a58d130e8ecb9b0a2f7f0c953a51c117f7c980533cc0e61fd9d91"],["paired_2dfadadd/screen/attempts.jsonl","31e47776c9be11e17ae697f7bd223d9346d7a6aeff2d597a2c2a3bfcd4f29b54"],["retained responses (C order uint8)","e6a524891536e6f00ea679e971cae743522db71d3fb4f31aeb56af2f746ffb49"],["m1_3_1_h0/check.py","aaafdc4f3d65128c8d3974b9483927ee626726d888cca094fad7df6efa43035a"],["m1_3_1_h0/check.R","b4eba34a984f561315ba0c3de5e551c5bd0137a75b09f144de2e4c7c63d22516"],["m1_3_1_h0/result.json","b9571050256dd76e9ec164f80470c5e04c3cba8aca9b172bf31915ae6604f48b"],["m1_3_1_h0/point.bin","4900ed969e1c95be33e242edf749b8d2d8e1d4baf5dbb63856aa4602208d8c88"],["m1_3_1_h0/R.bin","3e79327105d00041a24eb4add074264f72126622c80b6ec855478c57e9d7c72a"]]
pins += [['paired_c11ea42a/screen/attempts.jsonl','d8a6c136356c6453d08d4dd05e6eb51b7409a89ffdfc6fe682a0f0bc833234cd'],
         ['paired_c11ea42a/continuation.json','86f877b3f874188fb69a47e8c7b2b98c5ead40b05c70844f00bae49ed210faf3'],
         ['retained_q/certificate.json','d2fda11d7f1576ffd1579fae3ef1567eb8bbe06a00347f9e0d663f570f51783d']]
def checkpoint():
    failed=list(map(json.loads,Path(pins[8][0]).read_bytes().splitlines()))
    assert [v['event'] for v in failed]==['link','retained_data','supplement','abort','stopped']
    assert all(v['id']=='3-1' for v in failed)
    for f,h in pins:
        if ' ' not in f:assert digest(f)==h,f
    prev=Path('paired_2dfadadd/screen')
    old=list(map(json.loads,(prev/'attempts.jsonl').read_bytes().splitlines()))
    assert [v['event'] for v in old]==['reserve','replay','call','fit','abort','stopped']
    assert old[3]['role']=='H0' and old[3]['id']=='3-1'
    co=old[3]['coefficients']
    assert co==old[4]['details']['coefficients']
    pointbytes=[]
    for g in groups:
        q=co[g]
        pointbytes.extend([q['mean'],q['var']])
        for v in q['items']:pointbytes.extend(v[k][0] for k in ('discrimination','difficulty','guessing'))
    assert np.array(pointbytes,'<f8').tobytes()==Path('m1_3_1_h0/point.bin').read_bytes()
    ary=np.stack([np.fromfile(prev/f'3-1.replay{i}','<i4') for i in range(1,4)])
    Y=(ary[:,:,None]>>np.arange(11,-1,-1))&1
    assert Y.shape==(3,1000,12) and hashlib.sha256(Y.astype('u1').tobytes()).hexdigest()==pins[2][1]
    return Y,old[4]['details']
out=ROOT/'screen'
ledger=out/'attempts.jsonl'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def groupdigest(root,ext):
    H=hashlib.sha256()
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower() in ext:
            H.update(p.relative_to(root).as_posix().encode()+b'\0'+bytes.fromhex(digest(p)))
    return H.hexdigest()
def identity():
    assert sys.version_info[:3]==(3,12,14)
    assert all(os.environ[k]=='1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'])
    corepins={"joint_dif_cache.py":"cf1a3856958cb37346e3ba1024988360934a1ee0","joint_dif_physical.py":"e557afc2335b92180e2ba1e74544c1279eea32b4","python_mirt_dif.py":"3defab0a4eb535626c31a82db4b126e022d086dd"}
    for f,h in corepins.items():
        v=(ROOT/'core'/f).read_text(encoding='utf8').encode()
        assert hashlib.sha1(b'blob '+str(len(v)).encode()+b'\0'+v).hexdigest()==h
    paths=[*ROOT.glob('*.py'),*ROOT.glob('*.R'),ROOT/'stream.c',ROOT/'stream.dll',*list((ROOT/'core').glob('*.py')),
           *[Path(f) for f in 'stage_a.py stage_a.R fisher.py archive_cert.py archive_jet.py python_audit.py audit.R direct.dll direct.c stage_py.bin stage_r.bin'.split()],
           Path(sys.executable),R,Path(sys.base_prefix)/'python312.dll']
    seeds={};seen=set()
    for rep in range(1,4):
        for K in (3,4):
            v=[seed(K,rep,g,i) for g in range(1,4) for i in range(1,1001)]
            assert not seen.intersection(v) and len(set(v))==3000
            seen.update(v)
            seeds[f'{K}-{rep}']=hashlib.sha256(b''.join(v)).hexdigest()
    versions={k:metadata.version(k) for k in ['numpy','scipy','mirt','pandas']}
    assert versions['mirt']=='1.2.0'
    packages={}
    for k in versions:
        path=Path(metadata.distribution(k).locate_file(k))
        assert path.is_dir()
        packages[k]=groupdigest(path,{'.py','.pyd','.dll','.json'})
    for k in ['numpy','scipy']:
        path=Path(metadata.distribution(k).locate_file(k+'.libs'))
        if path.exists():packages[k+'.libs']=groupdigest(path,{'.dll'})
    packages['R']=groupdigest(R.parent,{'.dll','.exe'})
    packages['R_mirt']=groupdigest(Path(os.environ['R_LIBS_USER'])/'mirt',{'.dll','.rdb','.rdx','.rds'})
    result=subprocess.check_output([R,'--vanilla','-e','cat(as.character(getRversion()),as.character(packageVersion("mirt")))'],text=True)
    assert result=='4.6.1 1.48'
    checkpoint()
    original=json.loads(Path(pins[0][0]).read_bytes())
    assert original['seeds']==seeds and original['packages']==packages and original['runtime']==[sys.version,result,versions]
    return dict(protocol='41b97d511ec1a3a56a11c7f6516a1080b10e48a8',pins=pins,prior_cpu_debit=4000,prior_wall_debit=1150,first_dataset_wall_debit=650,seeds=seeds,
        runtime=[sys.version,result,versions],packages=packages,hashes={str(p.resolve()):digest(p) for p in paths})
def write(event,**x):
    row=json.dumps(dict(event=event,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        manifest=digest(manifest),**x),default=lambda y:y.tolist() if hasattr(y,'tolist') else str(y),
        sort_keys=True,allow_nan=False).encode()+b'\n'
    with ledger.open('ab',buffering=0) as h:
        if h.write(row)!=len(row):raise IOError('ledger')
        os.fsync(h.fileno())
def records():
    return [json.loads(v) for v in ledger.read_text().splitlines()]
def worker(K,r):
    id=f'{K}-{r}'
    assert records()[-1]['event']==('link' if id=='3-1' else 'reserve') and records()[-1]['id']==id
    for p,h in json.loads(manifest.read_bytes())['hashes'].items():assert digest(p)==h
    if id=='3-1':Y,prior=checkpoint()
    else:Y=draw(K,r,out/(id+'.replay'))
    assert Y.shape==(3,1000,12)
    pilot=Y[:,:100*K]
    assert np.all(pilot.max(1)==1) and np.all(pilot.min(1)==0)
    write('retained_data' if id=='3-1' else 'replay',id=id,sha256=hashlib.sha256(Y.astype('u1').tobytes()).hexdigest())
    for role in ('H0','H1'):
        if id=='3-1' and role=='H0':
            rec=dict(prior,retained=True)
            try:
                p=point(K,pilot,rec['coefficients'],role)
                assert rec['converged'] and rec['parameters']==44 and p.feasible() and not p.boundary_diagnostics()['computational_walls']
                assert abs(rec['native'][0]-rec['loglik'])<=1e-5
                for scheme in ['native','common']:
                    assert rec[scheme][1]<=1e-5
                    assert all(rec[scheme+'_'+label]['regular'] for label in ('own','embedded','residual'))
                rec['outcome']=geometry(p,Y,role,rec)
                write('supplement',id=id,role=role,details=rec)
                ev=verify(K,Y,role,rec)
                assert rec['outcome']=='complete'
                cert=json.loads(Path('retained_q/certificate.json').read_bytes())
                for proof in [cert['python'],cert['R']]:
                    match(I(*proof['Q']),I(*rec['certificate']['Q']))
                    match(I(*proof['tail']),I(*rec['tail']))
                write('verified',id=id,role=role,outcome=rec['outcome'],evidence=ev)
            except BaseException:
                write('abort',id=id,role=role,details=rec,reason=traceback.format_exc())
                raise
            continue
        rec={}
        write('call',id=id,role=role)
        t=time.process_time();u=time.monotonic()
        try:
            result=fit(K,pilot,role)
            write('fit',id=id,role=role,cpu=time.process_time()-t,wall=time.monotonic()-u,peak=rss(),
                   converged=bool(result.converged),iterations=int(result.n_iterations),
                   coefficients=coefficients_from_fit(result))
            p=check(K,pilot,role,rec,result)
            rec['outcome']=p if isinstance(p,str) else geometry(p,Y,role,rec)
            write('candidate',id=id,role=role,cpu=time.process_time()-t,wall=time.monotonic()-u,peak=rss(),details=rec)
            if r==1 or (rec['outcome']=='complete' and not any(
                    v['event']=='verified' and v['role']==role and v['id'][0]==str(K) and
                    v['outcome']=='complete' for v in records())):
                verified=verify(K,Y,role,rec)
                write('verified',id=id,role=role,outcome=rec['outcome'],evidence=verified)
        except BaseException:
            write('abort',id=id,role=role,details=rec,reason=traceback.format_exc())
            raise
def main():
    if sys.argv[1]=='worker':return worker(*map(int,sys.argv[2:]))
    if sys.argv[1]=='freeze':
        data=identity()
        with manifest.open('x',encoding='utf8') as f:
            json.dump(data,f,sort_keys=True,indent=1)
            f.flush();os.fsync(f.fileno())
        print(digest(manifest));return
    assert sys.argv[1]=='screen' and sys.argv[2]==digest(manifest) and identity()==json.loads(manifest.read_bytes())
    assert not out.exists()
    out.mkdir()
    start=time.monotonic();charge=4000
    for r in range(1,4):
        for K in [3,4]:
            id=f'{K}-{r}'
            assert not ledger.exists() or not any(v['id']==id for v in records())
            remaining=5400-charge-time.process_time()
            wall=min(250 if id=='3-1' else 900,9650-(time.monotonic()-start))
            if min(remaining,wall)<=0:raise TimeoutError()
            write('link' if id=='3-1' else 'reserve',parent=pins[8][1],id=id,seed=json.loads(manifest.read_bytes())['seeds'][id])
            try:
                cpu,elapsed,rss0=bounded([sys.executable,'-B','-X','utf8',__file__,'worker',str(K),str(r)],remaining,wall)
            except BaseException:
                write('stopped',id=id,reason=traceback.format_exc())
                raise
            charge+=cpu
            write('terminal',id=id,cpu=cpu,wall=elapsed,peak=rss0)
            print(id,cpu,elapsed,rss0,flush=True)
if __name__=='__main__':main()
