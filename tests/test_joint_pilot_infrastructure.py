"""Infrastructure tests only: deterministic toy inputs, no scientific pilot draw."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from validation.python_mirt_dif_joint.pilot_diagnostics import item_terms, PhysicalLikelihood, diagnose
from validation.python_mirt_dif_joint.pilot_runtime import Ledger, watch, WindowsJob
from validation.python_mirt_dif_joint import pilot_runner as P
from validation.python_mirt_dif_joint.pilot_summary import clopper_pearson, summarize


def registered():
    return json.loads((P.HERE/'INFERENCE_PILOT_PROTOCOL.json').read_text()),json.loads((P.HERE/'GENERATOR_MANIFEST.json').read_text())


def test_seed_mapping_and_fixed_schedule_without_draws():
    protocol,manifest=registered(); attempts=list(P.schedule(protocol))
    assert len(attempts)==len(set(attempts))==4500
    assert sum(m=='RSM' for m,c,r in attempts)==700
    for model,cell,rep in [('1PL','N1',0),('GPCM','P2',99),('RSM','N6',19)]:
        a=P.seed_children(model,cell,rep); b=P.seed_children(model,cell,rep)
        assert len(a)==3 and [s.spawn_key for s in a]==[(0,),(1,),(2,)]
        assert a[0].entropy==[20261220,305,P.MODEL_IDS[model],P.CELL_IDS[cell],rep]
        assert all(np.array_equal(x.generate_state(4),y.generate_state(4)) for x,y in zip(a,b))
    with pytest.raises(ValueError): P.seed_children('NRM','N1',0)
    with pytest.raises(ValueError): P.seed_children('1PL','N1',100)


@pytest.mark.parametrize('model',['1PL','2PL','GRM','PCM','GPCM','RSM'])
def test_generator_uses_exact_manifest_and_three_children_with_fake_rng(model):
    _,manifest=registered(); manifest=copy.deepcopy(manifest)
    spec=manifest['models'][model]['cell_transformations']['N1']
    for truth in spec['latent_truth'].values(): truth['N']=2  # toy fixture only, never mutate the committed manifest
    calls=[]
    class FakeRNG:
        def __init__(self,seed): calls.append(seed.spawn_key)
        def normal(self,mean,sd,size): return np.full(size,mean)
        def random(self,size): return np.full(size,.5)
    a=P.generate(manifest,model,'N1',0,rng_factory=FakeRNG)
    b=P.generate(manifest,model,'N1',0,rng_factory=FakeRNG)
    assert calls==[(0,),(1,),(2,)]*2
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert a[0].shape==(6,len(manifest['models'][model]['item_order']))
    assert a[1].tolist()==['R']*2+['F0']*2+['F1']*2


@pytest.mark.parametrize('model',['1PL','2PL','GRM','PCM','GPCM'])
def test_analytic_item_derivatives_against_independent_central_differences(model):
    theta=np.array([-1.2,.1,1.4]); p=dict(a=1.2,b=.3,thresholds=[-1.,.1,1.3],steps=[-.8,.2,.9])
    prob,der,dt=item_terms(model,p,theta)
    names=['a','b'] if model in ('1PL','2PL') else ['a',0,1,2]
    field='thresholds' if model=='GRM' else 'steps'
    assert np.allclose(prob.sum(axis=1),1.)
    for name,analytic in zip(names,der):
        for h in (1e-5,5e-6):
            a=copy.deepcopy(p); b=copy.deepcopy(p)
            if isinstance(name,str): a[name]+=h; b[name]-=h
            else: a[field][name]+=h; b[field][name]-=h
            numeric=(item_terms(model,a,theta)[0]-item_terms(model,b,theta)[0])/(2*h)
            assert np.max(abs(numeric-analytic))<1e-8
    h=1e-5
    assert np.max(abs((item_terms(model,p,theta+h)[0]-item_terms(model,p,theta-h)[0])/(2*h)-dt))<1e-8


@pytest.mark.parametrize('model',['1PL','2PL','GRM','PCM','GPCM'])
def test_native_likelihood_full_latent_and_item_score_fd(model):
    p=dict(item='A',a=1. if model in ('1PL','PCM') else 1.2,b=.3,thresholds=[-1.,.1,1.3],steps=[-.8,.2,.9])
    if model in ('1PL','2PL'): p={k:v for k,v in p.items() if k not in ('thresholds','steps')}; y=np.array([[0,1],[1,0],[1,1],[0,0]])
    else: y=np.array([[0,1],[2,3],[1,2],[3,0]])
    groups=[(g,y,[dict(p,item='A'),dict(p,item='B')],mu,var) for g,mu,var in [('reference',0,1),('F0',-.3,1.3),('F1',.4,.8)]]
    L=PhysicalLikelihood(model,groups,{1} if model not in ('1PL','PCM') else set(),{1})
    _,analytic=L(L.x)
    for step in (1e-5,5e-6):
        for i in range(len(L.x)):
            a=L.x.copy(); b=L.x.copy(); a[i]+=step; b[i]-=step
            assert abs((L(a)[0]-L(b)[0])/(2*step)-analytic[i])/L.n<1e-5


def test_dedicated_rsm_score_fd_without_fitting_or_drawing():
    from core.python_mirt_dif_rsm import RSMLikelihood
    y=np.tile(np.arange(4)[:,None],(3,3)); g=np.repeat(['reference','F0','F1'],4)
    L=RSMLikelihood(y,g,['reference','F0','F1'],{2},4)
    x=L.start(); x[L.lat['F0'][0]]=.2; x[L.lat['F0'][1]]=1.1
    _,score=L(x)
    for step in (1e-5,5e-6):
        for i in range(len(x)):
            a=x.copy();b=x.copy();a[i]+=step;b[i]-=step
            assert abs((L(a)[0]-L(b)[0])/(2*step)-score[i])/L.n<1e-5


def test_diagnostic_refuses_bounds_bad_information_and_nonstationarity():
    class Quadratic:
        n=10; bounds=np.array([[-1.,1.],[-1.,1.]])
        def __call__(self,x): return -float(x@x),-2*x
    d=diagnose(Quadratic(),np.zeros(2)); assert d['eligible'] and d['lambda_min']>0 and d['condition']<=1e8
    assert not diagnose(Quadratic(),np.array([1.,0.]))['eligible']
    assert not diagnose(Quadratic(),np.array([.2,0.]))['eligible']
    class NegativeInformation(Quadratic):
        def __call__(self,x): return float(x@x),2*x
    assert not diagnose(NegativeInformation(),np.zeros(2))['eligible']


def test_tail_probabilities_are_stable_without_clipping():
    for model in ('1PL','2PL','GRM','PCM','GPCM'):
        p=dict(a=5.,b=3.,thresholds=[-3.,0.,3.],steps=[-3.,0.,3.])
        prob,der,dt=item_terms(model,p,np.array([-14.,0.,14.]))
        assert np.isfinite(prob).all() and (prob>0).all()
        assert np.allclose(prob.sum(axis=1),1.,rtol=0,atol=1e-12)
        assert all(np.isfinite(d).all() for d in der) and np.isfinite(dt).all()


class FakeClock:
    def __init__(self): self.t=0.
    def __call__(self): return self.t
    def sleep(self,s): self.t+=s


class FakeJob:
    def __init__(self,clock,finish=100,rate=1.): self.clock=clock;self.finish=finish;self.rate=rate;self.killed=False;self.closed=False
    def active(self): return not self.killed and self.clock.t<self.finish
    def cpu_seconds(self): return self.clock.t*self.rate
    def kill(self): self.killed=True
    def wait(self): pass
    def exit_code(self): return 1 if self.killed else 0
    def close(self): self.closed=True


@pytest.mark.parametrize('rate,cpu,wall,reason',[(2.,1.,10.,'CPU_TIMEOUT'),(.01,10.,1.,'WALL_TIMEOUT')])
def test_watchdog_forces_stop_not_cooperative_cancellation(rate,cpu,wall,reason):
    clock=FakeClock(); job=FakeJob(clock,rate=rate)
    result=watch(job,cpu,wall,clock=clock,parent_cpu=lambda:0.,sleep=clock.sleep)
    assert job.killed and job.closed and result['status']==reason
    assert result['cpu_seconds']<=cpu and result['wall_seconds']<=wall


def test_ledger_append_only_resume_no_redraw_and_torn_record_refusal(tmp_path):
    path=tmp_path/'ledger.jsonl'; context={'sha':'toy','inference':'WITHHELD'}
    with Ledger(path,context) as ledger:
        ledger.start('1PL/N1/000',{'reserved_cpu_seconds':900})
        ledger.finish('1PL/N1/000',{'status':'EXCEPTION','cpu_seconds':.2,'error':'retained','inference':'WITHHELD'})
        ledger.start('1PL/N1/001',{'reserved_cpu_seconds':900})
    original=path.read_bytes()
    with Ledger(path,context) as ledger:
        ledger.recover_interrupted(); assert ledger.state()['1PL/N1/001']['result']['status']=='INTERRUPTED'
        assert ledger.state()['1PL/N1/001']['result']['cpu_seconds'] is None
        assert ledger.cpu_used()==900.2
        with pytest.raises(ValueError): ledger.start('1PL/N1/000',{})
        before=len(ledger.events); ledger.recover_interrupted(); assert len(ledger.events)==before
    assert path.read_bytes().startswith(original)
    with open(path,'ab') as f: f.write(b'{"torn":')
    with pytest.raises(ValueError,match='Torn'): Ledger(path,context)
    assert path.read_bytes().endswith(b'{"torn":')


def test_exclusive_ledger_writer_and_resume_context(tmp_path):
    path=tmp_path/'ledger'
    with Ledger(path,{'sha':'a'}):
        with pytest.raises(OSError): Ledger(path,{'sha':'a'})
    with pytest.raises(ValueError,match='context'): Ledger(path,{'sha':'b'})


def test_ledger_rejects_cpu_under_accounting_and_inference_release(tmp_path):
    with Ledger(tmp_path/'ledger',{'sha':'toy'}) as ledger:
        ledger.start('1PL/N1/000',{'reserved_cpu_seconds':900})
        for bad in [dict(cpu_seconds=-1),dict(cpu_seconds=None,charged_cpu_seconds=899),dict(cpu_seconds=.5,charged_cpu_seconds=.1),dict(cpu_seconds=.1,inference=True)]:
            with pytest.raises(ValueError): ledger.finish('1PL/N1/000',dict(status='EXCEPTION',**bad))
        assert ledger.state()['1PL/N1/000']['result'] is None


def test_scheduler_resume_keeps_every_failure_and_global_cpu_stop(tmp_path):
    protocol,manifest=registered(); protocol=copy.deepcopy(protocol)
    protocol['scope']['models']=['1PL'];protocol['cells']={'N1':protocol['cells']['N1']};protocol['replications']=4
    statuses=['SUCCESS','REFUSED','EXCEPTION','WALL_TIMEOUT']; launched=[]
    def factory(argv,cwd,log,cpu):
        task_path=Path(argv[argv.index('--worker')+1]); task=json.loads(task_path.read_text()); rep=task['rep'];launched.append(rep)
        P.write_new(task_path.parent/'result.json',{'status':statuses[rep],'contrasts':[],'inference':'WITHHELD'})
        return rep
    def watcher(rep,cpu,wall):
        return dict(status='WALL_TIMEOUT' if rep==3 else 'COMPLETED',cpu_seconds=.01,child_cpu_seconds=.01,supervisor_cpu_seconds=0.,wall_seconds=.01,exit_code=0)
    context={'sha':'toy','inference':'WITHHELD'}
    P.run_attempts(protocol,manifest,context,tmp_path,job_factory=factory,watcher=watcher)
    P.run_attempts(protocol,manifest,context,tmp_path,job_factory=factory,watcher=watcher)
    assert launched==[0,1,2,3]
    with Ledger(tmp_path/'attempts.jsonl',context) as ledger:
        states=ledger.state(); assert [a['result']['status'] for a in states.values()]==statuses
        report=summarize(protocol,manifest,states)
        assert all(r['attempted']==4 and r['refused']==4 and r['raw_rejections']==0 and r['inference']=='WITHHELD' for r in report['contrasts'])
    protocol['budget']['aggregate_cpu_hours']=.5/3600
    P.run_attempts(protocol,manifest,context,tmp_path/'capped',job_factory=factory,watcher=watcher)
    assert launched==[0,1,2,3]  # no budget means no launch or draw


def test_watchdog_infrastructure_error_stops_all_further_attempts(tmp_path):
    protocol,manifest=registered();protocol=copy.deepcopy(protocol)
    protocol['scope']['models']=['1PL'];protocol['cells']={'N1':protocol['cells']['N1']};protocol['replications']=3
    def fail(*a,**kw): raise RuntimeError('No enforceable job backend')
    context={'sha':'toy'}
    P.run_attempts(protocol,manifest,context,tmp_path,job_factory=fail)
    with Ledger(tmp_path/'attempts.jsonl',context) as ledger:
        assert len(ledger.state())==1
        result=next(iter(ledger.state().values()))['result']
        assert result['status']=='INFRASTRUCTURE_EXCEPTION' and result['cpu_seconds'] is None
        assert result['charged_cpu_seconds']==900


def test_timeout_refuses_even_a_worker_partial_p_value(tmp_path):
    protocol,manifest=registered(); protocol=copy.deepcopy(protocol)
    protocol['scope']['models']=['1PL'];protocol['cells']={'N1':protocol['cells']['N1']};protocol['replications']=1
    def factory(argv,cwd,log,cpu):
        task=Path(argv[argv.index('--worker')+1])
        P.write_new(task.parent/'result.json',dict(status='SUCCESS',inference='WITHHELD',contrasts=[dict(Decision='WITHHELD',p_uncertified=None,Holm_uncertified=None,pilot_p=.01,pilot_Holm=.02,refused=False)]))
        return object()
    def watcher(*a): return dict(status='WALL_TIMEOUT',cpu_seconds=.01,child_cpu_seconds=.01,supervisor_cpu_seconds=0.,wall_seconds=.1,exit_code=1)
    context={'sha':'toy'};P.run_attempts(protocol,manifest,context,tmp_path,job_factory=factory,watcher=watcher)
    with Ledger(tmp_path/'attempts.jsonl',context) as ledger:
        result=next(iter(ledger.state().values()))['result'];row=result['contrasts'][0]
        assert result['status']=='WALL_TIMEOUT' and row['refused'] and row['pilot_p'] is None and row['pilot_Holm'] is None
    raw=json.loads((tmp_path/'1PL/N1/000/result.json').read_text())
    assert raw['contrasts'][0]['pilot_p']==.01  # original worker artifact retained, not overwritten


def test_remaining_global_cpu_allowance_is_passed_to_watchdog(tmp_path):
    protocol,manifest=registered(); protocol=copy.deepcopy(protocol)
    protocol['scope']['models']=['1PL']; protocol['cells']={'N1':protocol['cells']['N1']};protocol['replications']=3
    protocol['budget']['aggregate_cpu_hours']=2./3600
    seen=[]
    def factory(*args): return object()
    def watcher(job,cpu,wall):
        seen.append((cpu,wall)); return dict(status='CPU_TIMEOUT',cpu_seconds=cpu-.25,child_cpu_seconds=cpu-.25,supervisor_cpu_seconds=0.,wall_seconds=.01,exit_code=1)
    P.run_attempts(protocol,manifest,{'sha':'toy'},tmp_path,job_factory=factory,watcher=watcher)
    assert len(seen)==1 and seen[0]==(2.,2.)


def test_summary_export_is_append_only_and_no_inference_release(tmp_path):
    protocol,manifest=registered(); context={'sha':'toy'}
    with Ledger(tmp_path/'attempts.jsonl',context) as ledger:
        ledger.start('1PL/N1/000',dict(reserved_cpu_seconds=900))
        ledger.finish('1PL/N1/000',dict(status='EXCEPTION',error='fixture failure',contrasts=[],cpu_seconds=.1,inference='WITHHELD'))
    path=P.export_summary(protocol,manifest,context,tmp_path); before=path.read_bytes()
    assert P.export_summary(protocol,manifest,context,tmp_path)==path and path.read_bytes()==before
    report=json.loads(before)
    assert report['inference']=='WITHHELD' and not report['certified']
    assert all(r['refused']==1 and r['raw_rejections']==0 for r in report['contrasts'] if r['model']=='1PL' and r['cell']=='N1')


def test_CP_and_summary_use_attempts_not_successful_fit_denominator():
    assert clopper_pearson(0,0)==[None,None]
    assert clopper_pearson(0,100)[0]==0 and clopper_pearson(100,100)[1]==1
    assert abs(clopper_pearson(0,100)[1]-.0362166926451764)<1e-12
    with pytest.raises(ValueError): clopper_pearson(2,1)


@pytest.mark.parametrize('refusal_reason',['ACTIVE_BOUND','NONCONVERGED','INVALID_INFORMATION_OR_STATIONARITY'])
def test_worker_refusal_keeps_planned_holm_and_never_releases_public_inference(tmp_path,monkeypatch,refusal_reason):
    from core import python_mirt_dif as dif
    protocol,manifest=registered(); model='1PL';cell='N1';rep=0;entry=manifest['models'][model]
    directory=tmp_path/model/cell/'000';directory.mkdir(parents=True)
    context={'sha':P.subprocess.check_output(['git','rev-parse','HEAD'],cwd=P.ROOT,text=True).strip(),'source_hashes':{}}
    task={'model':model,'cell':cell,'rep':rep,'context':context}
    P.write_new(directory/'task.json',task)
    monkeypatch.setattr(P,'validate_worker_task',lambda *args:None)  # fitting path stub; receipt gate tested separately
    y=np.tile([[0]*12,[1]*12],(3,1)); groups=np.repeat(manifest['generator_group_labels'],2)
    monkeypatch.setattr(P,'generate',lambda *a:(y,groups,np.zeros(6)))
    designs=dif.joint_design(entry['item_order'],entry['anchors'],entry['studied_items'],('Uniform',),manifest['group_order'])
    cache={}; rows=[]
    for d in designs:
        for desc in (d['H1'],d['H0']):
            key=(d['scope'],tuple(desc[0]),tuple(desc[1]))
            failed=len(key[0])==3 and key[2]==('M7',)
            cache[key]=SimpleNamespace(log_likelihood=-100+3.912023005428146*len(desc[1]),n_parameters=10+(len(d['scope'])-1)*len(desc[1]),converged=not(failed and refusal_reason=='NONCONVERGED'),key=key)
        h1=cache[(d['scope'],tuple(d['H1'][0]),tuple(d['H1'][1]))];h0=cache[(d['scope'],tuple(d['H0'][0]),tuple(d['H0'][1]))]
        rows.append(dict(Contrast='Omnibus' if len(d['scope'])==3 else 'Pairwise',Groups=' | '.join(d['scope']),Family='Uniform',Item=d['item'],
                         LR=2*(h1.log_likelihood-h0.log_likelihood),df=h1.n_parameters-h0.n_parameters,LogLik_H1=h1.log_likelihood,LogLik_H0=h0.log_likelihood,
                         p_uncertified=np.nan,Holm_uncertified=np.nan,Decision='WITHHELD'))
    import pandas as pd
    monkeypatch.setattr(dif,'analyze_joint',lambda *a,**kw:dict(fits=cache,tables={'DIF':pd.DataFrame(rows)}))
    def diagnostic(model,fit,key,y,labels,items):
        failed=len(key[0])==3 and key[2]==('M7',)
        d=dict(eligible=not failed,feasible=True,active_bound=failed and refusal_reason=='ACTIVE_BOUND',reason=refusal_reason if failed else 'REGULAR',kkt=0.,lambda_min=1.,condition=2.)
        physical=[(g,y,entry['reference_items'],0.,1.) for g in manifest['group_order']]
        return d,physical
    monkeypatch.setattr(P,'fit_diagnostics',diagnostic)
    with Ledger(tmp_path/'attempts.jsonl',context) as ledger:
        ledger.start('1PL/N1/000',dict(task=task,reserved_cpu_seconds=900))
        P.worker(directory/'task.json')
    result=json.loads((directory/'result.json').read_text())
    assert result['status']=='REFUSED' and result['inference']=='WITHHELD'
    omnibus=[r for r in result['contrasts'] if r['Contrast']=='Omnibus']
    assert len(omnibus)==2 and omnibus[0]['refused'] and omnibus[0]['pilot_p'] is None
    assert abs(omnibus[1]['pilot_p']-.02)<1e-12 and abs(omnibus[1]['pilot_Holm']-.04)<1e-12
    assert all(r['Decision']=='WITHHELD' and r['p_uncertified'] is None and r['Holm_uncertified'] is None for r in result['contrasts'])


def test_preflight_rejects_uncommitted_runner_before_any_draw():
    # This root is a deterministic missing Git context, not a scientific execution.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        with pytest.raises(Exception): P.preflight(root=Path(directory))


def test_cli_without_execute_cannot_generate(monkeypatch):
    monkeypatch.setattr(sys,'argv',['pilot_runner'])
    monkeypatch.setattr(P,'generate',lambda *a,**k: pytest.fail('No draw permitted'))
    with pytest.raises(SystemExit): P.main()


def test_campaign_output_change_cannot_restart_seeds_or_cpu_allowance(tmp_path):
    context=dict(protocol_sha256='a'*64,manifest_sha256='b'*64)
    P.register_campaign(tmp_path,context,tmp_path/'first')
    path=tmp_path/'validation-output/joint_dif_pilot/CAMPAIGN.json'; original=path.read_bytes()
    P.register_campaign(tmp_path,context,tmp_path/'first')
    assert path.read_bytes()==original
    with pytest.raises(ValueError,match='cannot redraw'): P.register_campaign(tmp_path,context,tmp_path/'replacement')
    assert path.read_bytes()==original


def test_private_worker_refuses_missing_source_receipt_before_generator(tmp_path,monkeypatch):
    directory=tmp_path/'1PL'/'N1'/'000'; directory.mkdir(parents=True)
    task=dict(model='1PL',cell='N1',rep=0,context={'source_hashes':{}})
    P.write_new(directory/'task.json',task)
    monkeypatch.setattr(P,'generate',lambda *a,**k:pytest.fail('Receipt failure must not draw'))
    P.worker(directory/'task.json')
    record=json.loads((directory/'result.json').read_text())
    assert record['status']=='EXCEPTION' and 'source receipt' in record['error'] and record['inference']=='WITHHELD'


def test_preflight_committed_sources_versions_and_exact_ci_gate(tmp_path,monkeypatch):
    import types
    protocol,manifest=registered(); sha='a'*40
    paths=list(P.CRITICAL_SOURCES)
    committed={}
    for path in paths:
        raw=(P.ROOT/path).read_bytes().replace(b'\r\n',b'\n'); target=tmp_path/path; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(raw); committed[sha+':'+path]=raw
    actual_check=P.subprocess.check_output
    def fake_check(argv,**kwargs):
        if argv[1:]==['rev-parse','HEAD']: return sha.encode()
        if argv[1]=='show' and argv[2] in committed: return committed[argv[2]]
        return actual_check(argv,cwd=P.ROOT)
    monkeypatch.setattr(P,'subprocess',types.SimpleNamespace(check_output=fake_check,run=lambda *a,**kw:types.SimpleNamespace(stdout='EXACT_R_OK')))
    monkeypatch.setattr(P,'os',types.SimpleNamespace(name='nt',environ={}))
    monkeypatch.setattr(P,'platform',types.SimpleNamespace(python_version=lambda:'3.12.14'))
    versions={'numpy':'2.5.5','scipy':'1.18.1','mirt':'1.2.0'}
    monkeypatch.setattr(P,'importlib',types.SimpleNamespace(metadata=types.SimpleNamespace(version=versions.__getitem__)))
    runs=[dict(name=n,id=i,status='completed',conclusion='success') for i,n in enumerate(('archived-audit','pytest','pytest-pr-shard-b','actual-production-replay'))]
    fetch=lambda url:dict(total_count=len(runs),check_runs=runs)
    _,_,context=P.preflight(tmp_path,ci_fetch=fetch,rscript='fake-exact-R')
    assert context['sha']==sha and context['inference']=='WITHHELD'
    runs[0]['conclusion']='failure'
    with pytest.raises(ValueError,match='CI'): P.preflight(tmp_path,ci_fetch=fetch,rscript='fake-exact-R')
    runs[0]['conclusion']='success'
    workflow='.github/workflows/python-mirt-dif-joint-reference.yml'; pin=committed[sha+':'+workflow]
    without_selection=pin.replace(b' tests/test_joint_pilot_infrastructure.py',b'')
    committed[sha+':'+workflow]=without_selection; (tmp_path/workflow).write_bytes(without_selection)
    with pytest.raises(ValueError,match='not selected'): P.preflight(tmp_path,ci_fetch=fetch,rscript='fake-exact-R')
    committed[sha+':'+workflow]=pin; (tmp_path/workflow).write_bytes(pin)
    (tmp_path/paths[0]).write_bytes(b'changed')
    with pytest.raises(ValueError,match='Uncommitted'): P.preflight(tmp_path,ci_fetch=fetch,rscript='fake-exact-R')


@pytest.mark.skipif(os.name!='nt',reason='Registered job backend is Windows only; fake-job tests run on every platform')
def test_real_windows_job_stops_tiny_non_scientific_cpu_loop(tmp_path):
    job=WindowsJob([sys.executable,'-c','while True: pass'],tmp_path,tmp_path/'log.txt',.75)
    result=watch(job,.75,.5)
    assert result['exit_code']!=0 and result['wall_seconds']<2. and result['cpu_seconds']<1.


@pytest.mark.skipif(os.name!='nt',reason='Windows subtree enforcement smoke test')
def test_real_windows_job_accounts_and_kills_descendants(tmp_path):
    script="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c','while True: pass']);time.sleep(10)"
    job=WindowsJob([sys.executable,'-c',script],tmp_path,tmp_path/'descendants.log',3.)
    result=watch(job,3.,2.)
    assert result['processes_spawned']>=2 and result['status']=='WALL_TIMEOUT'
    assert result['wall_seconds']<4. and result['cpu_seconds']<3.
