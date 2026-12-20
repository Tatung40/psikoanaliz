"""Registered pilot infrastructure. Nothing draws without explicit --execute and CI preflight."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import traceback
import urllib.request

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from scipy.stats import chi2

from core.joint_dif_inference import planned_holm
from validation.python_mirt_dif_joint.pilot_diagnostics import PhysicalLikelihood, diagnose, item_terms
from validation.python_mirt_dif_joint.pilot_runtime import Ledger, WindowsJob, watch, encode

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
MODEL_IDS={'1PL':1,'2PL':2,'GRM':3,'PCM':4,'GPCM':5,'RSM':6}
CELL_IDS={'N1':1,'N2':2,'N3':3,'N4':4,'N5':5,'N6':6,'P1':7,'P2':8}
CRITICAL_SOURCES=['validation/python_mirt_dif_joint/'+n for n in ('INFERENCE_PILOT_PROTOCOL.json','GENERATOR_MANIFEST.json','generator_manifest.py','pilot_runner.py','pilot_runtime.py','pilot_diagnostics.py','pilot_summary.py')]+['core/python_mirt_dif.py','core/python_mirt_dif_rsm.py','core/joint_dif_inference.py']
CRITICAL_SOURCES+=['.github/workflows/python-mirt-dif-joint-reference.yml','tests/pr_suite.txt','tests/test_joint_pilot_infrastructure.py','tests/test_joint_ci_selection.py']


def safe(value):
    if isinstance(value,dict): return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [safe(v) for v in value]
    if isinstance(value,(np.integer,)): return int(value)
    if isinstance(value,(float,np.floating)): return float(value) if math.isfinite(value) else None
    if isinstance(value,np.bool_): return bool(value)
    return value


def write_new(path,value):
    """Exclusive creation: never replace an earlier artifact."""
    with open(path,'xb') as f:
        f.write(encode(safe(value))+b'\n'); f.flush(); os.fsync(f.fileno())


def schedule(protocol):
    for model in protocol['scope']['models']:
        for cell,spec in protocol['cells'].items():
            if model not in spec.get('models',protocol['scope']['models']): continue
            for rep in range(protocol['replications']): yield model,cell,rep


def seed_children(model,cell,rep):
    if model not in MODEL_IDS or cell not in CELL_IDS or isinstance(rep,bool) or not isinstance(rep,int) or not 0<=rep<100: raise ValueError('Unregistered attempt')
    return np.random.SeedSequence([20261220,305,MODEL_IDS[model],CELL_IDS[cell],rep]).spawn(3)


def generate(manifest,model,cell,rep,rng_factory=np.random.default_rng):
    """One latent draw and one uniform vector per item/group; no retry path."""
    entry=manifest['models'][model]; spec=entry['cell_transformations'][cell]
    ys=[]; labels=[]; thetas=[]
    for group,emitted,seed in zip(manifest['group_order'],manifest['generator_group_labels'],seed_children(model,cell,rep)):
        rng=rng_factory(seed); truth=spec['latent_truth'][group]; n=truth['N']
        theta=rng.normal(truth['mean'],np.sqrt(truth['variance']),size=n); cols=[]
        for p in spec['group_items'][group]:
            if model=='RSM':
                k=np.arange(len(entry['category_codes'])); cumulative=np.r_[0.,np.cumsum(spec['global_steps'])]
                eta=theta[:,None]*k-p['b']*k-cumulative
                prob=np.exp(eta-logsumexp(eta,axis=1,keepdims=True))
            else: prob=item_terms(model,p,theta)[0]
            if not np.isfinite(prob).all() or (prob<0).any() or not np.allclose(prob.sum(axis=1),1.,rtol=0,atol=1e-12): raise ValueError('Invalid DGM probability')
            u=rng.random(n); cols.append((u[:,None]>=np.cumsum(prob,axis=1)[:,:-1]).sum(axis=1))
        ys.append(np.column_stack(cols)); labels.extend([emitted]*n); thetas.append(theta)
    return np.vstack(ys),np.asarray(labels),np.concatenate(thetas)


def preflight(root=ROOT,ci_fetch=None,rscript=None,r_library=None):
    protocol_path='validation/python_mirt_dif_joint/INFERENCE_PILOT_PROTOCOL.json'
    manifest_path='validation/python_mirt_dif_joint/GENERATOR_MANIFEST.json'
    git=lambda *args: subprocess.check_output(['git',*args],cwd=root)
    sha=git('rev-parse','HEAD').decode().strip()
    paths=CRITICAL_SOURCES
    hashes={}
    for name in paths:
        committed=git('show',sha+':'+name)  # uncommitted runner is not executable evidence
        if (Path(root)/name).read_bytes().replace(b'\r\n',b'\n')!=committed: raise ValueError('Uncommitted source: '+name)
        hashes[name]=hashlib.sha256(committed).hexdigest()
    protocol=json.loads(git('show',sha+':'+protocol_path)); manifest=json.loads(git('show',sha+':'+manifest_path))
    if hashes[protocol_path]!=manifest['protocol_sha256']: raise ValueError('Protocol/manifest mismatch')
    workflow=git('show',sha+':.github/workflows/python-mirt-dif-joint-reference.yml').decode()
    audit=workflow.split('  archived-audit:',1)[1].split('  paired:',1)[0]
    command=next(line.split('run:',1)[1].strip() for line in audit.splitlines() if 'run: python -m pytest ' in line)
    if 'tests/test_joint_pilot_infrastructure.py' not in shlex.split(command) or 'tests/test_joint_pilot_infrastructure.py' not in git('show',sha+':tests/pr_suite.txt').decode().splitlines(): raise ValueError('Pilot infrastructure tests not selected by exact-SHA CI')
    for name,pin in manifest['sources'].items():
        raw=git('show',manifest['source_commit']+':'+name)
        if hashlib.sha256(raw).hexdigest()!=pin['sha256'] or hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=pin['git_blob_sha1']: raise ValueError('Source blob mismatch: '+name)
    expected=protocol['environment']; actual={'python':platform.python_version()}
    for key,package in [('numpy','numpy'),('scipy','scipy'),('python_mirt','mirt')]: actual[key]=importlib.metadata.version(package)
    if any(actual[k]!=expected[k] for k in actual): raise ValueError('Exact environment mismatch: '+repr(actual))
    if os.name!='nt': raise RuntimeError('Registered scientific execution is local Windows only')
    if not rscript: raise ValueError('Exact R executable required')
    env=os.environ.copy()
    if r_library: env['R_LIBS_USER']=str(r_library)
    r=subprocess.run([str(rscript),'-e','stopifnot(getRversion()=="4.6.1",as.character(packageVersion("mirt"))=="1.48");cat("EXACT_R_OK")'],env=env,capture_output=True,text=True,timeout=30,check=True)
    if 'EXACT_R_OK' not in r.stdout: raise ValueError('R version assertion failed')
    if ci_fetch is None:
        def ci_fetch(url):
            with urllib.request.urlopen(url,timeout=30) as response: return json.load(response)
    checks=ci_fetch('https://api.github.com/repos/Tatung40/psikoanaliz/commits/'+sha+'/check-runs?per_page=100')
    runs=checks['check_runs']
    if checks['total_count']>len(runs) or not runs: raise ValueError('Incomplete CI receipt')
    required={'archived-audit','pytest','pytest-pr-shard-b','actual-production-replay'}
    if not required<={x['name'] for x in runs if x['status']=='completed' and x['conclusion']=='success'}: raise ValueError('Required exact-SHA CI not green')
    if any(x['status']!='completed' or x['conclusion'] not in ('success','skipped','neutral') for x in runs): raise ValueError('CI pending/failed')
    for name in ('mirt.estimation.base','mirt.multigroup.latent'):
        module=__import__(name,fromlist=['x']); hashes[name]=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    context=dict(sha=sha,source_hashes=hashes,runtime=actual,protocol_sha256=hashes[protocol_path],manifest_sha256=hashes[manifest_path],inference='WITHHELD',
                 ci_receipt=[dict(name=x['name'],id=x.get('id'),conclusion=x['conclusion']) for x in runs])
    return protocol,manifest,context


def planned_contrasts(protocol,manifest,model):
    entry=manifest['models'][model]; groups=manifest['group_order']; out=[]
    scopes=[groups]+[[a,b] for i,a in enumerate(groups) for b in groups[i+1:]]
    for scope in scopes:
        contrast='Omnibus' if len(scope)==3 else 'Pairwise'
        for family in protocol['families'][model]:
            for item in entry['studied_items']:
                out.append(dict(Contrast=contrast,Groups=' | '.join(scope),Family=family,Item=item,
                                id='|'.join([contrast,','.join(scope),family,item]),planned_m=2 if contrast=='Omnibus' else 6))
    return out


def fit_diagnostics(model,fit,cache_key,y,labels,items):
    scope,free_s,free_t=cache_key
    if model=='RSM':
        class Adapter:
            def __init__(self,L):
                self.L=L; self.n=L.n
                self.bounds=np.array([[(-np.inf if lo is None else lo),(np.inf if hi is None else hi)] for lo,hi in L.bounds])
            def __call__(self,x): return self.L(x)
        return diagnose(Adapter(fit.likelihood),fit.x),None
    from core.python_mirt_dif import _active_bounds
    groups=[]
    for i,original in enumerate(scope):
        label='reference' if i==0 else original
        gi=fit.group_labels.index(label); m=fit.model.get_group_model(gi); ps=[]
        for j,name in enumerate(items):
            q=m.get_item_parameters(j); p=dict(item=name,a=float(np.atleast_1d(q['discrimination'])[0]))
            field='difficulty' if model in ('1PL','2PL') else 'thresholds' if model=='GRM' else 'steps'
            value=np.asarray(q[field],float).ravel(); p['b' if field=='difficulty' else field]=float(value[0]) if field=='difficulty' else value.tolist(); ps.append(p)
        d=fit.latent_distributions[gi]
        groups.append((label,y[labels==original],ps,float(d.mean[0]),float(d.cov[0,0])))
    L=PhysicalLikelihood(model,groups,{items.index(i) for i in free_s},{items.index(i) for i in free_t})
    result=diagnose(L,L.x)
    if _active_bounds(fit): result.update(active_bound=True,eligible=False,reason='ACTIVE_BOUND_OR_LATENT_FLOOR')
    result['native_mapping_error']=abs(result['loglik']-fit.log_likelihood)
    if result['native_mapping_error']>1e-5: result.update(eligible=False,reason='OUR_BUG_NATIVE_MAPPING')
    return result,groups


def validate_worker_task(task,out):
    context=task['context']
    if not set(CRITICAL_SOURCES)<=set(context['source_hashes']): raise ValueError('Incomplete preflight source receipt')
    required={'archived-audit','pytest','pytest-pr-shard-b','actual-production-replay'}
    if not required<={r['name'] for r in context.get('ci_receipt',[]) if r['conclusion']=='success'}: raise ValueError('Missing preflight CI receipt')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=context['sha']: raise ValueError('Worker source commit changed')
    for name,sha in context['source_hashes'].items():
        if name.startswith('mirt.'):
            actual=Path(__import__(name,fromlist=['x']).__file__).read_bytes()
        else:
            actual=(ROOT/name).read_bytes().replace(b'\r\n',b'\n')
            if actual!=subprocess.check_output(['git','show',context['sha']+':'+name],cwd=ROOT): raise ValueError('Worker source is not committed: '+name)
        if hashlib.sha256(actual).hexdigest()!=sha: raise ValueError('Worker source hash changed: '+name)
    # Reservation is read-only; the supervisor owns the writer lock.
    events=[json.loads(line) for line in (out.parents[2]/'attempts.jsonl').read_bytes().splitlines()]
    key=f"{task['model']}/{task['cell']}/{task['rep']:03d}"
    starts=[e for e in events if e['kind']=='START' and e['key']==key]
    if len(starts)!=1 or starts[0]['data']['task']!=task or any(e['kind']=='RESULT' and e['key']==key for e in events): raise ValueError('No live parent reservation; refusing draw')


def worker(task_file):
    """Private process target. Parent reserves ledger entry before this can draw."""
    task=json.loads(Path(task_file).read_text()); out=Path(task_file).parent
    manifest=json.loads((ROOT/'validation/python_mirt_dif_joint/GENERATOR_MANIFEST.json').read_text())
    protocol=json.loads((ROOT/'validation/python_mirt_dif_joint/INFERENCE_PILOT_PROTOCOL.json').read_text())
    model,cell,rep=task['model'],task['cell'],task['rep']; entry=manifest['models'][model]; spec=entry['cell_transformations'][cell]
    partial=[]; fit_records=[]
    try:
        validate_worker_task(task,out)
        y,groups,theta=generate(manifest,model,cell,rep)
        canonical_groups=np.asarray([manifest['source_group_mapping'][g] for g in groups])
        # Synthetic data only; exclusive creation forbids overwriting a prior attempt.
        with open(out/'generated.npz','xb') as f: np.savez_compressed(f,y=y,groups=groups,theta=theta)
        data=pd.DataFrame(y,columns=entry['item_order']); data['G']=groups
        from core.python_mirt_dif import analyze_joint
        result=analyze_joint(data,items=entry['item_order'],group='G',levels=manifest['generator_group_labels'],model=model,
                             anchors=spec['anchors'],studied=entry['studied_items'],families=protocol['families'][model])
        diagnostics={}
        for key,fit in result['fits'].items():
            scope=key[0]; normalized_key=(key[0],(),key[1]) if model=='RSM' else key
            try:
                d,physical=fit_diagnostics(model,fit,normalized_key,y,canonical_groups,entry['item_order'])
                d['converged']=bool(fit.converged)
                if not fit.converged: d.update(eligible=False,reason='NONCONVERGED')
                bias=[]
                # Omnibus stays on the registered reference metric. Pairwise bias
                # is not imputed from a different fixed-slope estimand.
                if len(scope)==3 and d['feasible'] and fit.converged:
                    if model=='RSM':
                        for i,k in enumerate(fit.keys):
                            if k[0]=='b':
                                j=k[1]
                                for g in scope if k[2]=='*' else [k[2]]:
                                    bias.append(dict(group=g,parameter=list(k),error=float(fit.x[i]-spec['group_items'][g][j]['b'])))
                            elif k[0]=='tau': bias.append(dict(parameter=list(k),error=float(fit.x[i]-entry['global_steps'][k[1]-1])))
                            elif k[0]=='mu': bias.append(dict(group=k[1],parameter='mean',error=float(fit.x[i]-spec['latent_truth'][k[1]]['mean'])))
                            elif k[0]=='sd': bias.append(dict(group=k[1],parameter='variance',error=float(fit.x[i]**2-spec['latent_truth'][k[1]]['variance'])))
                    else:
                        for g,_,ps,mu,var in physical:
                            for j,p in enumerate(ps):
                                for field in ('a','b','thresholds','steps'):
                                    if field in p:
                                        bias.append(dict(group=g,item=p['item'],parameter=field,error=(np.asarray(p[field])-np.asarray(spec['group_items'][g][j][field])).tolist()))
                            bias.extend([dict(group=g,parameter='mean',error=mu-spec['latent_truth'][g]['mean']),dict(group=g,parameter='variance',error=var-spec['latent_truth'][g]['variance'])])
                record=dict(key=key,loglik=fit.log_likelihood,parameters=fit.n_parameters,diagnostics=d,bias=bias,
                            bias_scope='Omnibus registered metric only; pairwise estimand bias not imputed')
            except Exception as error:
                record=dict(key=key,diagnostics=dict(eligible=False,reason='DIAGNOSTIC_EXCEPTION',error=repr(error)),traceback=traceback.format_exc())
            fit_records.append(safe(record)); diagnostics[key]=record['diagnostics']
            with open(out/'fit_progress.jsonl','ab',buffering=0) as f: f.write(encode(safe(record))+b'\n'); os.fsync(f.fileno())
        def find(scope,free,inter,loglik):
            if model=='RSM': return diagnostics[(scope,tuple(inter))]
            return diagnostics[(scope,tuple(free),tuple(inter))]
        from core.python_mirt_dif import joint_design
        designs=joint_design(entry['item_order'],spec['anchors'],entry['studied_items'],('Uniform',) if model=='RSM' else protocol['families'][model],manifest['group_order'])
        for row,design in zip(result['tables']['DIF'].to_dict('records'),designs):
            h1=find(design['scope'],*design['H1'],row['LogLik_H1']); h0=find(design['scope'],*design['H0'],row['LogLik_H0'])
            width=1 if model in ('1PL','2PL','RSM') or row['Family']=='Nonuniform' else len(entry['category_codes'])-1
            if row['Family']=='Omnibus': width=2 if model=='2PL' else len(entry['category_codes'])
            expected_df=(len(design['scope'])-1)*width
            valid_lr=bool(np.isfinite(row['LR']) and row['LR']>=0 and row['df']==expected_df)
            regular=bool(h1.get('eligible') and h0.get('eligible') and valid_lr)
            row.update(pilot_p=float(chi2.sf(row['LR'],row['df'])) if regular else None,pilot_Holm=None,Decision='WITHHELD',
                       inference='WITHHELD',refused=not regular,bound=bool(h1.get('active_bound') or h0.get('active_bound')),
                       expected_df=expected_df,primary_failure=None if regular else 'INVALID_LR_DF' if not valid_lr else h1.get('reason') if not h1.get('eligible') else h0.get('reason'),H1_diagnostics=h1,H0_diagnostics=h0)
            partial.append(safe(row))
        for contrast in ('Omnibus','Pairwise'):
            for family in protocol['families'][model]:
                selected=[r for r in partial if r['Contrast']==contrast and r['Family']==family]
                adjusted=planned_holm([np.nan if r['pilot_p'] is None else r['pilot_p'] for r in selected],2 if contrast=='Omnibus' else 6)
                for row,p in zip(selected,adjusted): row['pilot_Holm']=float(p) if np.isfinite(p) else None
        write_new(out/'result.json',dict(status='REFUSED' if any(r['refused'] for r in partial) else 'SUCCESS',contrasts=partial,fits=fit_records,inference='WITHHELD'))
    except BaseException as error:
        write_new(out/'result.json',dict(status='EXCEPTION',error=repr(error),traceback=traceback.format_exc(),contrasts=partial,fits=fit_records,inference='WITHHELD'))


def run_attempts(protocol,manifest,context,output,job_factory=WindowsJob,watcher=watch):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    cap=protocol['budget']['aggregate_cpu_hours']*3600
    with Ledger(output/'attempts.jsonl',context) as ledger:
        ledger.recover_interrupted()
        for model,cell,rep in schedule(protocol):
            key=f'{model}/{cell}/{rep:03d}'
            if key in ledger.state(): continue
            remaining=cap-ledger.cpu_used()
            if remaining<=1.:
                if ledger.events[-1]['kind']!='BUDGET_STOP': ledger.append('BUDGET_STOP',None,dict(remaining_cpu_seconds=remaining))
                break
            cpu=min(protocol['budget']['cpu_seconds_per_replication'],remaining)
            wall=min(protocol['budget']['wall_seconds_per_replication'],cpu)
            directory=output/model/cell/f'{rep:03d}'
            if directory.exists(): raise ValueError('Unledgered existing attempt directory; preserve and investigate')
            directory.mkdir(parents=True)
            task=dict(model=model,cell=cell,rep=rep,seed_entropy=[20261220,305,MODEL_IDS[model],CELL_IDS[cell],rep],context=context)
            ledger.start(key,dict(reserved_cpu_seconds=cpu,task=task,artifact_directory=str(directory)))
            parent_start=time.process_time()
            try:
                write_new(directory/'task.json',task)
                job=job_factory([sys.executable,'-X','utf8','-m','validation.python_mirt_dif_joint.pilot_runner','--worker',str((directory/'task.json').resolve()),'--execute'],ROOT,directory/'worker.log',cpu)
                stats=watcher(job,cpu,wall)
                if (directory/'result.json').exists(): result=json.loads((directory/'result.json').read_text())
                else: result=dict(status='EXCEPTION',reason='Worker exited without result',contrasts=[],inference='WITHHELD')
                if result.get('inference')!='WITHHELD' or any(r.get('Decision')!='WITHHELD' or r.get('p_uncertified') is not None or r.get('Holm_uncertified') is not None for r in result.get('contrasts',[])):
                    raise ValueError('Worker attempted inference release; original result artifact retained')
                if stats['status']!='COMPLETED' or stats['exit_code']!=0:
                    result['status']=stats['status'] if stats['status']!='COMPLETED' else 'EXCEPTION'
                    for row in result.get('contrasts',[]): row.update(pilot_p=None,pilot_Holm=None,refused=True,primary_failure=result['status'])
                measured=stats['child_cpu_seconds']+time.process_time()-parent_start
                result.update(stats=stats,cpu_seconds=measured,charged_cpu_seconds=max(measured,min(cpu,measured+.25)),
                              cpu_basis='Subtree user+kernel plus supervisor; extra .25s conservative shutdown/bookkeeping reservation')
                if measured>cpu or stats['wall_seconds']>wall:
                    result.update(status='BUDGET_VIOLATION',reason='Host exceeded enforced allowance; stop campaign and investigate')
                    for row in result.get('contrasts',[]): row.update(pilot_p=None,pilot_Holm=None,refused=True,primary_failure='BUDGET_VIOLATION')
                result['artifact_directory']=str(directory)
            except BaseException as error:
                result=dict(status='INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'INFRASTRUCTURE_EXCEPTION',error=repr(error),traceback=traceback.format_exc(),contrasts=[],cpu_seconds=None,charged_cpu_seconds=cpu,
                            cpu_basis='Conservative reservation after watchdog/launch failure',inference='WITHHELD',artifact_directory=str(directory))
            ledger.finish(key,safe(result))
            if result['status'] in ('INTERRUPTED','INFRASTRUCTURE_EXCEPTION','BUDGET_VIOLATION'): break
            if ledger.cpu_used()>=cap: ledger.append('BUDGET_STOP',None,dict(cpu_seconds=ledger.cpu_used())); break


def register_campaign(root,context,output):
    """One output ledger for the registered protocol/manifest in this workspace.

    Changing --output must not silently redraw already reserved seeds or restart
    the aggregate CPU allowance. Registry is immutable and created before draws.
    """
    registry=Path(root)/'validation-output'/'joint_dif_pilot'/'CAMPAIGN.json'
    registry.parent.mkdir(parents=True,exist_ok=True)
    value=dict(protocol_sha256=context['protocol_sha256'],manifest_sha256=context['manifest_sha256'],
               output=os.path.normcase(str(Path(output).resolve())),inference='WITHHELD')
    try: write_new(registry,value)
    except FileExistsError:
        if json.loads(registry.read_text())!=value: raise ValueError('Campaign already registered; output/contract change cannot redraw seeds or reset budget')
    return value


def export_summary(protocol,manifest,context,output):
    """Immutable ledger-digest snapshot; repeat export never rewrites a report."""
    from validation.python_mirt_dif_joint.pilot_summary import summarize
    output=Path(output)
    if not (output/'attempts.jsonl').exists(): raise ValueError('No attempt ledger to summarize')
    with Ledger(output/'attempts.jsonl',context) as ledger:
        report=summarize(protocol,manifest,ledger.state())
        report.update(ledger_digest=ledger.previous,source_sha=context['sha'],charged_CPU_seconds=ledger.cpu_used())
        path=output/('summary-'+ledger.previous+'.json')
        try: write_new(path,report)
        except FileExistsError:
            if path.read_bytes()!=encode(safe(report))+b'\n': raise ValueError('Existing summary disagrees; preserve and investigate')
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true'); parser.add_argument('--worker',type=Path)
    parser.add_argument('--output',type=Path); parser.add_argument('--rscript',type=Path); parser.add_argument('--r-library',type=Path)
    args=parser.parse_args()
    if not args.execute: parser.error('No draw: explicit --execute and exact-SHA CI preflight required')
    if args.worker: return worker(args.worker)
    if args.output is None: parser.error('--output required')
    protocol,manifest,context=preflight(rscript=args.rscript,r_library=args.r_library)
    register_campaign(ROOT,context,args.output)
    run_attempts(protocol,manifest,context,args.output)
    export_summary(protocol,manifest,context,args.output)


if __name__=='__main__': main()
