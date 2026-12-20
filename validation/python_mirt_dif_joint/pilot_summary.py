"""Deterministic pilot reports. Public inference remains withheld for every row."""
from collections import Counter
from scipy.stats import beta
import json
import numpy as np


def bias_summary(results):
    buckets={}
    for result in results:
        for fit in (result or {}).get('fits',[]):
            for b in fit.get('bias',[]):
                for component,value in enumerate(np.atleast_1d(b['error'])):
                    if not np.isfinite(value): continue
                    identity=json.dumps(dict(fit_key=fit['key'],group=b.get('group'),item=b.get('item'),parameter=b['parameter'],component=component),sort_keys=True)
                    buckets.setdefault(identity,[]).append(float(value))
    return [dict(identity=json.loads(key),N=len(values),mean_bias=float(np.mean(values))) for key,values in sorted(buckets.items())]


def clopper_pearson(rejections,attempted,alpha=.05):
    if not isinstance(rejections,int) or not isinstance(attempted,int) or not 0<=rejections<=attempted or not 0<alpha<1: raise ValueError('Invalid binomial counts')
    if attempted==0: return [None,None]
    return [0. if rejections==0 else float(beta.ppf(alpha/2,rejections,attempted-rejections+1)),
            1. if rejections==attempted else float(beta.ppf(1-alpha/2,rejections+1,attempted-rejections))]


def summarize(protocol,manifest,attempts):
    """No pooling of dependent contrasts. Missing results are refusals, not deletions."""
    from validation.python_mirt_dif_joint.pilot_runner import planned_contrasts
    rows=[]
    for model in protocol['scope']['models']:
        for cell,spec in protocol['cells'].items():
            if model not in spec.get('models',protocol['scope']['models']): continue
            relevant=[a for key,a in attempts.items() if key.startswith(model+'/'+cell+'/')]
            results=[a['result'] for a in relevant]; n=len(results)
            for contrast in planned_contrasts(protocol,manifest,model):
                raw=[]; holm=[]; reasons=Counter(); refused=bound=completed=0; all_diag=[]; bias=[]
                for result in results:
                    record=next((r for r in (result or {}).get('contrasts',[]) if all(r[k]==contrast[k] for k in ('Contrast','Groups','Family','Item'))),None)
                    if record is None:
                        refused+=1; raw.append(False); holm.append(False)
                        reasons['INTERRUPTED' if result is None else 'MISSING_CONTRAST: '+str(result.get('reason',result.get('error',result['status'])))]+=1
                        continue
                    completed+=bool(record.get('Converged',not record['refused'])); refused+=bool(record['refused']); bound+=bool(record['bound'])
                    raw.append(not record['refused'] and record.get('pilot_p') is not None and record['pilot_p']<.05)
                    holm.append(not record['refused'] and record.get('pilot_Holm') is not None and record['pilot_Holm']<.05)
                    if record.get('primary_failure'): reasons[record['primary_failure']]+=1
                    all_diag.extend([record.get('H1_diagnostics',{}),record.get('H0_diagnostics',{})])
                    bias.extend(b for f in result.get('fits',[]) for b in f.get('bias',[]))
                is_false=cell=='P1' and contrast['Family'] in ('Uniform','Location','Omnibus') and 'F1' in contrast['Groups'] or cell=='P2' and contrast['Family'] in ('Omnibus','Nonuniform') and 'F1' in contrast['Groups']
                label='ROBUSTNESS_STRESS_NOT_TYPE_I' if cell=='N6' else 'POWER' if is_false else 'NOT_PURE_UNIFORM_POWER' if cell=='P2' and contrast['Family']=='Uniform' and 'F1' in contrast['Groups'] else 'SIZE'
                def extrema(name,method):
                    values=[d[name] for d in all_diag if isinstance(d.get(name),(int,float))]
                    return method(values) if values else None
                cpu=sum(r['cpu_seconds'] for r in results if r is not None and r.get('cpu_seconds') is not None)
                unknown_cpu=sum(r is None or r.get('cpu_seconds') is None for r in results)
                charged_cpu=sum(r.get('charged_cpu_seconds',r.get('cpu_seconds',0.)) for r in results if r is not None)
                rows.append(dict(model=model,cell=cell,**contrast,planned_attempts=protocol['replications'],attempted=n,completed=completed,
                    refused=refused,bound=bound,unattempted=protocol['replications']-n,raw_rejections=int(sum(raw)),holm_rejections=int(sum(holm)),
                    raw_rate=sum(raw)/n if n else None,holm_rate=sum(holm)/n if n else None,
                    raw_planned_rate=sum(raw)/protocol['replications'],holm_planned_rate=sum(holm)/protocol['replications'],
                    raw_CP95=clopper_pearson(int(sum(raw)),n),holm_CP95=clopper_pearson(int(sum(holm)),n),
                    interpretation=label,max_KKT=extrema('kkt',max),min_lambda=extrema('lambda_min',min),max_condition=extrema('condition',max),
                    CPU_seconds=cpu,CPU_unknown_attempts=unknown_cpu,charged_CPU_seconds=charged_cpu,CPU_scope='Measured CPU only; missing accounting remains unknown, conservative charges separate; shared across contrast rows',
                    bias_records=bias,bias_summary=bias_summary(results),bias_scope='Finite feasible converged omnibus fits only, separated by fit specification and parameter; not pooled across H0/H1',
                    R_discrepancies=None,R_status='NOT_EXECUTED_BY_PHASE_B_RUNNER',failure_counts=dict(reasons),
                    primary_failure=reasons.most_common(1)[0][0] if reasons else None,inference='WITHHELD',decision='WITHHELD'))
    # Familywise events have independent replications as denominator, not tests.
    families=[]
    for model in protocol['scope']['models']:
        for cell in protocol['cells']:
            for contrast in ('Omnibus','Pairwise'):
                for family in protocol['families'][model]:
                    selected=[a['result'] for key,a in attempts.items() if key.startswith(model+'/'+cell+'/')]
                    if not any(r['model']==model and r['cell']==cell for r in rows): continue
                    events=[]
                    for result in selected:
                        events.append(any(not r['refused'] and r.get('pilot_Holm') is not None and r['pilot_Holm']<.05
                                          for r in (result or {}).get('contrasts',[]) if r['Contrast']==contrast and r['Family']==family))
                    k=int(sum(events)); n=len(events)
                    families.append(dict(model=model,cell=cell,contrast=contrast,family=family,attempted=n,Holm_any_rejections=k,
                                         rate=k/n if n else None,CP95=clopper_pearson(k,n),inference='WITHHELD'))
    return dict(inference='WITHHELD',certified=False,contrasts=rows,familywise=families,
                discrepancy_classes=['OUR_BUG','R_BUG_CONFIRMED','R_BUG_CANDIDATE','ESTIMAND_DIFFERENCE','NUMERICAL','UNRESOLVED'])
