"""Immutable V2 diagnostics and guarded production receipt construction.

No optimizer or production R invocation is introduced. Identity is not
evidence of globality; missing or failed diagnostics remain fail-closed.
"""
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import os
from uuid import uuid4

import numpy as np
from core.joint_dif_cache import exact_key,point_key,detached

SCHEMA = 'joint_dif_receipt/2'
MODEL_M = {'3PL': 12, '4PL': 24}
PROTOCOL_SHA256 = '6b0de9c81a819125904b9b010467acb18746120d37f8c1d2396acb6f4a88f7ee'
AMENDMENT_SHA256 = '5ae6c0b1de268b55e073b12609006fb76d120ee2bae3ea9312b3fb9a5722bb0a'
ROOT = Path(__file__).resolve().parents[1]
UNAVAILABLE = 'Bu veri ve model koşullarında güvenilir p-değeri hesaplanamadı.'


def canonical(value):
    """Lossless typed identity; object arrays never hash memory addresses."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            content = canonical(value.tolist())
        else:
            content = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return {'array_dtype': value.dtype.str, 'shape': list(value.shape), 'content': content}
    if isinstance(value, np.generic):
        return canonical(np.asarray(value))
    if isinstance(value, bytes):
        return {'bytes_hex': value.hex()}
    if isinstance(value, dict):
        if any(not isinstance(k,str) for k in value):
            raise ValueError('Identity maps require explicit string keys')
        return {k: canonical(v) for k,v in sorted(value.items())}
    if isinstance(value, (tuple,list)):
        return [canonical(v) for v in value]
    if value is None or type(value) in (str,bool,int):
        return value
    if type(value) is float and np.isfinite(value):
        return value
    raise ValueError('Nonfinite or unsupported identity value')


def packed(value):
    return json.dumps(canonical(value),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(packed(value)).hexdigest()


def input_identity(responses,groups,*,item_order,original_levels,category_labels,
                   reference_group,anchor_map,equality_map,bounds_spec,quadrature,
                   original_responses=None,original_group_vector=None):
    """Hash the consumed arrays and original semantic ordering, without rounding."""
    y=np.asarray(responses);g=np.asarray(groups)
    if y.ndim!=2 or g.ndim!=1 or len(g)!=len(y) or y.shape[1]!=len(item_order):
        raise ValueError('Response/group/item dimensions differ')
    if not np.isfinite(y).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Complete binary responses required')
    q=dict(quadrature)
    nodes=q.pop('nodes');weights=q.pop('weights')
    if not np.isfinite(nodes).all() or not np.isfinite(weights).all():
        raise ValueError('Nonfinite quadrature arrays')
    q.update(nodes_hash=digest(np.asarray(nodes)),weights_hash=digest(np.asarray(weights)))
    return dict(data_sha256=digest(y),group_vector_sha256=digest(g),item_order=list(item_order),
                original_data_sha256=digest(y if original_responses is None else original_responses),
                original_group_vector_sha256=digest(g if original_group_vector is None else original_group_vector),
                original_levels=list(original_levels),category_labels=list(category_labels),
                reference_group=reference_group,anchor_map=anchor_map,equality_map=equality_map,
                bounds_spec=bounds_spec,quadrature=q)


_ENGINE_CACHE = None


def engine_identity(*,reuse=True):
    """Factual identity, not a parity certificate or an optimizer acceptance flag."""
    import mirt
    import scipy
    import pandas
    global _ENGINE_CACHE
    files = ['core/joint_dif_receipt.py','core/joint_dif_physical.py','core/joint_dif_cache.py','core/joint_dif_parity.py',
             'core/python_mirt_dif.py','core/joint_dif_boundary.py','core/joint_dif_inference.py',
             'validation/boundary_cone/POINTWISE_BOUND_PROTOCOL_V2.md',
             'validation/boundary_cone/POINTWISE_BOUND_PROTOCOL_V2_AMENDMENT_1.md',
             'validation/boundary_cone/v2_parity.py','validation/boundary_cone/v2_parity.R',
             '.github/workflows/python-mirt-dif-joint-reference.yml','requirements.txt']
    raw = [(p,(ROOT/p).read_bytes()) for p in files if (ROOT/p).exists()]
    library = Path(mirt.__file__).parent
    raw.extend(('mirt/'+p.relative_to(library).as_posix(),p.read_bytes()) for p in sorted(library.rglob('*.py')))
    records={p:importlib.metadata.distribution(p).read_text('RECORD') or '' for p in ('mirt','numpy','scipy','pandas')}
    runtime=dict(python=platform.python_version(),python_build=' '.join(platform.python_build()),
                 numpy=np.__version__,scipy=scipy.__version__,mirt=mirt.__version__,
                 pandas=pandas.__version__,platform=platform.platform())
    # Re-read exact bytes and the complete source roster even on a warm hit.
    # File mtimes, sizes and digest equality alone are never cache authority.
    from core.joint_dif_parity import MANIFEST, verify_manifest
    manifest_bytes=MANIFEST.read_bytes() if MANIFEST.exists() else b''
    key=exact_key((raw,records,runtime,manifest_bytes))
    if reuse and _ENGINE_CACHE is not None and key==_ENGINE_CACHE[0]:return json.loads(_ENGINE_CACHE[1])
    sources = {p:hashlib.sha256(b).hexdigest() for p,b in raw}
    if sources['validation/boundary_cone/POINTWISE_BOUND_PROTOCOL_V2.md'] != PROTOCOL_SHA256:
        raise ValueError('Frozen V2 protocol differs')
    if sources['validation/boundary_cone/POINTWISE_BOUND_PROTOCOL_V2_AMENDMENT_1.md'] != AMENDMENT_SHA256:
        raise ValueError('Frozen V2 amendment differs')
    result=dict(**runtime,package_records={p:hashlib.sha256(b.encode()).hexdigest() for p,b in records.items()},source_sha256=sources,parity_manifest_id=None)
    result['parity_manifest_id']=verify_manifest(result)
    _ENGINE_CACHE=(key,json.dumps(result,sort_keys=True,ensure_ascii=False))
    return result


@dataclass(frozen=True,slots=True)
class Receipt:
    """Immutable bytes and original digest; decoded documents are detached copies."""
    _payload: bytes
    receipt_id: str

    @property
    def document(self):
        return json.loads(self._payload)

    @property
    def fit_binding(self):
        return self.document['fit_binding']


REQUIRED_INPUTS = {'data_sha256','group_vector_sha256','original_levels','category_labels',
                   'reference_group','anchor_map','equality_map','bounds_spec','quadrature'}
REQUIRED_FIT = {'coefficient_hash_physical','latent_hash','loglik','n_parameters','converged',
                'iterations','feasible','computational_walls','genuine_faces','optimizer_termination','start_policy'}
REQUIRED_ENGINE = {'python','python_build','numpy','scipy','mirt','pandas','platform','source_sha256','parity_manifest_id'}
DIAGNOSTIC_FIELDS = ('native_loglik_recalculated','common_loglik_python','native_mapping_error',
                     'kkt_physical_per_person','lambda_min_native','condition_native',
                     'lambda_min_native_coarse','condition_native_coarse','stability_native',
                     'lambda_min_common','condition_common','lambda_min_common_coarse','condition_common_coarse',
                     'lambda_min_residual','condition_residual','lambda_min_residual_coarse',
                     'condition_residual_coarse','residual_dimension')


def binding_context(*,call_id,hypothesis,contrast,inputs,engine,fit,pair_binding,information_binding=None):
    if not isinstance(call_id,str) or not call_id or hypothesis not in ('H0','H1'):
        raise ValueError('Missing call identity or hypothesis')
    if not REQUIRED_INPUTS <= inputs.keys() or not REQUIRED_FIT <= fit.keys():
        raise ValueError('Incomplete same-call fit identity')
    if not REQUIRED_ENGINE <= engine.keys():
        raise ValueError('Incomplete engine identity')
    if contrast.get('model') not in MODEL_M or contrast.get('m') != MODEL_M[contrast['model']]:
        raise ValueError('Fixed nuisance dimension differs')
    d=contrast.get('d')
    if isinstance(d,bool) or not isinstance(d,(int,np.integer)) or d<=0:
        raise ValueError('Invalid stored parameter-count difference')
    if not {'model','family','scope','item','groups','d','m'} <= contrast.keys():
        raise ValueError('Incomplete contrast roster')
    if not {'scheme','n_quadpts','nodes_hash','weights_hash','theta_limits'} <= inputs['quadrature'].keys():
        raise ValueError('Incomplete quadrature identity')
    if any(k in fit for k in ('GLOBAL','accepted_optimum')):
        raise ValueError('Globality cannot be represented by a factual optimizer flag')
    return dict(call_id=call_id,hypothesis=hypothesis,contrast=contrast,inputs=inputs,
                engine=engine,fit=fit,pair_binding=pair_binding,information_binding=information_binding)


def make_receipt(context,diagnostics):
    """Missing diagnostics stay None. Construction does not authorize inference."""
    context=binding_context(**context)
    values={name:diagnostics.get(name) for name in DIAGNOSTIC_FIELDS}
    values.update({k:v for k,v in diagnostics.items() if k not in values})
    body=dict(schema=SCHEMA,**canonical(context),fit_binding=digest(context),diagnostics=values)
    raw=packed(body)
    return Receipt(raw,hashlib.sha256(raw).hexdigest())


def verify_binding(receipt,expected):
    """No public p/Holm is produced by integrity verification."""
    try:
        if not isinstance(receipt,Receipt) or hashlib.sha256(receipt._payload).hexdigest()!=receipt.receipt_id:
            return False,'RECEIPT_INTEGRITY'
        doc=receipt.document;current=binding_context(**expected)
        if doc.get('schema')!=SCHEMA or doc.get('fit_binding')!=digest(current):
            return False,'SAME_CALL_FIT_BINDING'
        if any(doc[k]!=canonical(current[k]) for k in current):
            return False,'RECEIPT_CONTEXT'
        return True,''
    except (ValueError,KeyError,TypeError,AttributeError):
        return False,'INCOMPLETE_RECEIPT'


def new_call_id():
    """Operational identity only; never a response-generation seed."""
    return uuid4().hex


def production_activation_requested():
    """Deployment guard.  The current free Render service leaves this unset."""
    return os.environ.get('ESER_JOINT_DIF_V2_ACTIVE', '').strip() == '1'


def public_inference(receipt):
    """A standalone receipt never bypasses the family-aware dispatcher."""
    return dict(p=None,Holm=None,Explanation=UNAVAILABLE)


def point_identity(point):
    """Includes original data bytes and latent variances, not reconstructed sd^2."""
    return digest(dict(model=point.model,scope=point.scope,items=point.names,
                       data=point.originals,keys=point.keys,x=point.x,
                       latent=point.latent_sources,n_quadpts=point.n_quadpts,bounds=point.bounds))


def _rss():
    """Read-only process peak RSS, with explicit platform units."""
    import sys
    if sys.platform=='win32':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in (
                'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        c=Counters();c.cb=ctypes.sizeof(c)
        handle=ctypes.windll.kernel32.GetCurrentProcess
        handle.restype=wintypes.HANDLE
        fn=ctypes.windll.psapi.GetProcessMemoryInfo;fn.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
        if not fn(handle(),ctypes.byref(c),c.cb):raise OSError('Peak RSS unavailable')
        return int(c.PeakWorkingSetSize)
    import resource
    n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(n if sys.platform=='darwin' else n*1024)


class DiagnosticSession:
    """Fresh per-analysis diagnostics; never issues its own parity certificate."""
    def __init__(self,*,call_id=None,reuse=True):
        import time
        from core.joint_dif_physical import InformationSession
        self.start_cpu=time.process_time();self.start_wall=time.perf_counter();self.initial_peak=_rss()
        self.call_id=new_call_id() if call_id is None else call_id
        self.reuse=reuse;self.engine=engine_identity(reuse=reuse);self.source_key=_ENGINE_CACHE[0]
        self.identity=(exact_key(self.engine),self.source_key)
        self.info=InformationSession(self.call_id,identity=(self.engine,self.source_key),reuse=reuse)
        self._fit_cache={};self._evaluations={}

    def evaluate(self,point,scheme,x=None,*,hypothesis):
        from core.joint_dif_physical import readonly
        x=point.x if x is None else x
        key=(self.call_id,self.identity,hypothesis,scheme,point_key(point),exact_key(np.asarray(x)))
        if not self.reuse or key not in self._evaluations:
            ll,g=point.value_score(x,scheme);self._evaluations[key]=(ll,readonly(g))
        return self._evaluations[key]

    def fit_diagnostics(self,point,*,hypothesis='PHYSICAL_POINT'):
        from core.joint_dif_physical import information_metrics,physical_kkt
        key=(self.call_id,self.identity,hypothesis,point_key(point))
        if not self.reuse or key not in self._fit_cache:
            bounds=point.boundary_diagnostics();r=dict(point_identity=point_identity(point),**bounds)
            for scheme in ('native','common'):
                if not point.feasible():raise ValueError('Infeasible physical point')
                ll,g=self.evaluate(point,scheme,hypothesis=hypothesis);k=physical_kkt(point.x,g,point.bounds,point.n)
                matrices=self.info.information(point,scheme)
                r[scheme]=dict(loglik=ll,kkt=k['kkt_physical_per_person'],matrices=matrices,metrics=information_metrics(matrices))
            self._fit_cache[key]=r
        return detached(self._fit_cache[key])

    def costs(self,model):
        import time
        peak=_rss();cpu=time.process_time()-self.start_cpu;wall=time.perf_counter()-self.start_wall
        limit=15 if model=='3PL' else 40 if model=='4PL' else 0
        return dict(receipt_cpu_seconds=cpu,receipt_wall_seconds=wall,peak_RSS_bytes=peak,
                    incremental_peak_RSS_bytes=max(0,peak-self.initial_peak),
                    engineering_limits_met=bool(cpu<=limit and peak<=400*1024**2 and peak-self.initial_peak<=96*1024**2),
                    total_fit_wall_not_measured=True,render_half_CPU_not_measured=True)


def pair_receipts(h0,h1,*,family,item,facts0,facts1,context,session):
    """Compute actual diagnostics at supplied current points, without any fit.

    facts carry only the real optimizer's reported logLik/count/convergence and
    termination/start descriptors. They cannot override computed diagnostics.
    The future public adapter must pass the original analysis inputs in context.
    """
    from core.joint_dif_physical import embedded_h0_chart,efficient_residual,information_metrics
    if engine_identity(reuse=session.reuse)!=session.engine or _ENGINE_CACHE[0]!=session.source_key:
        raise ValueError('Source/runtime changed during diagnostic call')
    chart=embedded_h0_chart(h0,h1,family,item);d=chart['d'];m=chart['m']
    if facts1['n_parameters']-facts0['n_parameters']!=d:raise ValueError('Stored parameter counts differ')
    LR=2*(facts1['loglik']-facts0['loglik'])
    if not np.isfinite(LR) or LR<0:raise ValueError('Finite signed nonnegative LR required; never clipped')
    # Require original semantic order/context, rather than filling it from a receipt.
    required={'responses','groups','item_order','original_levels','canonical_levels','category_labels','anchor_map'}
    if not required<=context.keys():raise ValueError('Original analysis context missing')
    y=np.asarray(context['responses']);groups=np.asarray(context['groups'])
    if tuple(context['item_order'])!=h0.names or len(context['original_levels'])!=len(context['canonical_levels']):
        raise ValueError('Original item/level ordering differs')
    level_map=dict(zip(context['canonical_levels'],context['original_levels']))
    for gi,g in enumerate(h0.scope):
        subset=y[groups==level_map[g]]
        if subset.dtype!=h0.originals[gi].dtype or subset.shape!=h0.originals[gi].shape or subset.tobytes()!=h0.originals[gi].tobytes():
            raise ValueError('Original response/group context does not match fit')
    pair_id=digest(dict(h0=point_identity(h0),h1=point_identity(h1),family=family,item=item,context=context,
                        call_id=session.call_id,engine=session.engine,chart=chart['transform']))
    embedded_id=digest(dict(keys=h1.keys,x=chart['embedded'],h0=point_identity(h0),chart=chart['transform']))
    residual={};residual_errors=[]
    for scheme in ('native','common'):
        a=session.evaluate(h0,scheme,hypothesis='H0')[0];b=session.evaluate(h1,scheme,chart['embedded'],hypothesis='H1_AT_EMBEDDED_H0')[0]
        if abs(a-b)>1e-5:raise ValueError('Embedded H0 objective differs')
        matrices=session.info.assemble(h1,session.info.group_blocks(h0,scheme))
        try:residual[scheme]=efficient_residual(matrices,chart)
        except (ValueError,np.linalg.LinAlgError) as exc:residual_errors.append(scheme+': '+str(exc))
    all_residual= len(residual)==2
    receipts=[]
    for hypothesis,p,facts in [('H0',h0,facts0),('H1',h1,facts1)]:
        r=session.fit_diagnostics(p,hypothesis=hypothesis);n,c=r['native'],r['common'];q=p.quadrature_arrays()
        original_quad=dict(scheme='native',n_quadpts=p.n_quadpts,nodes=np.stack([v[0] for v in q]),weights=np.stack([v[1] for v in q]),
                           log_weights_hash=digest(np.stack([v[2] for v in q])),theta_limits=None,common_scheme='moving_GH201')
        equality=dict(free_slopes=p.free_slopes,free_intercepts=p.free_intercepts,shared_asymptotes=True,reference_fixed=True)
        inputs=input_identity(y,groups,item_order=p.names,original_levels=context['original_levels'],category_labels=context['category_labels'],
            reference_group=level_map[p.scope[0]],anchor_map=context['anchor_map'],equality_map=equality,
            bounds_spec={'item':{'a':[.1,5],'b':[-6,6],'g':[0,.5],'u':[.5,1]},'latent':'mean finite; sd>0; native ridge refusal'},quadrature=original_quad)
        inputs.update(canonical_levels=list(context['canonical_levels']),scope=list(p.scope),common_quadrature_hash=digest(p.quadrature_arrays(scheme='common')))
        fit=dict(coefficient_hash_physical=digest(p.x[[i for i,k in enumerate(p.keys) if k[0] not in ('mu','sd')]]),
                 latent_hash=digest(p.latent_sources),loglik=float(facts['loglik']),n_parameters=int(facts['n_parameters']),
                 converged=bool(facts['converged']),iterations=int(facts['iterations']),feasible=r['feasible'],
                 computational_walls=r['computational_walls'],genuine_faces=r['genuine_faces'],
                 optimizer_termination=facts['optimizer_termination'],start_policy=facts['start_policy'])
        if fit['n_parameters']!=p.n_parameters:raise ValueError('Stored fit dimension differs')
        diagnostics=dict(native_loglik_recalculated=n['loglik'],common_loglik_python=c['loglik'],native_mapping_error=abs(n['loglik']-fit['loglik']),
            kkt_physical_per_person=n['kkt'],kkt_common_per_person=c['kkt'],score_scale='physical',
            lambda_min_native=n['metrics']['lambda_min'],condition_native=n['metrics']['condition'],
            lambda_min_native_coarse=n['metrics']['lambda_min_coarse'],condition_native_coarse=n['metrics']['condition_coarse'],
            stability_native=n['metrics']['stability'],
            lambda_min_common=c['metrics']['lambda_min'],condition_common=c['metrics']['condition'],
            lambda_min_common_coarse=c['metrics']['lambda_min_coarse'],condition_common_coarse=c['metrics']['condition_coarse'],
            stability_common=c['metrics']['stability'],
            lambda_min_residual=min(v['metrics']['lambda_min'] for v in residual.values()) if all_residual else None,
            condition_residual=max(v['metrics']['condition'] for v in residual.values()) if all_residual and all(v['metrics']['condition'] is not None for v in residual.values()) else None,
            lambda_min_residual_coarse=min(v['metrics']['lambda_min_coarse'] for v in residual.values()) if all_residual else None,
            condition_residual_coarse=max(v['metrics']['condition_coarse'] for v in residual.values()) if all_residual and all(v['metrics']['condition_coarse'] is not None for v in residual.values()) else None,
            residual_dimension=d+m,information_point='H1_PHYSICAL_AT_EMBEDDED_H0',information_binding=embedded_id,
            profiling_map_hash=digest(chart['transform']),full_physical_information_hash={s:digest(session.info.information(p,s)) for s in ('native','common')},
            residual={s:dict(metrics=v['metrics'],matrix_hash=digest(v['matrices']),dimension=v['dimension'],scope=v['scope']) for s,v in residual.items()},
            diagnostic_errors=residual_errors,
            parity_manifest_unavailable=session.engine.get('parity_manifest_id') is None,LR_signed=float(LR))
        binding=binding_context(call_id=session.call_id,hypothesis=hypothesis,
            contrast=dict(model=p.model,family=family,scope=list(p.scope),item=item,groups=list(p.scope),d=d,m=m),
            inputs=inputs,engine=session.engine,fit=fit,pair_binding=pair_id,information_binding=embedded_id)
        receipts.append(make_receipt(binding,diagnostics))
    return tuple(receipts)


def diagnostic_reasons(receipt):
    """Explain all numerical/integrity refusals; never authorize a p-value."""
    from core.joint_dif_physical import CONDITION_LIMIT,STABILITY_LIMIT,KKT_LIMIT
    try:
        if hashlib.sha256(receipt._payload).hexdigest()!=receipt.receipt_id:return ['RECEIPT_INTEGRITY']
        r=receipt.document;f=r['fit'];d=r['diagnostics'];c=r['contrast'];reasons=[]
        finite=lambda v:isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v)
        if not f['converged']:reasons.append('CONVERGENCE')
        if not f['feasible']:reasons.append('FEASIBILITY_OR_FLATNESS')
        if f['computational_walls']:reasons.append('COMPUTATIONAL_WALL')
        if any(v[1] not in ('g=0','u=1') for v in f['genuine_faces']):reasons.append('GENUINE_FACE_MAPPING')
        if not finite(d.get('LR_signed')) or d['LR_signed']<0:reasons.append('SIGNED_LR')
        if c['m']!=MODEL_M[c['model']] or d['residual_dimension']!=c['d']+c['m']:reasons.append('DIMENSION')
        if d.get('score_scale')!='physical':reasons.append('PHYSICAL_SCALE')
        for name in ('kkt_physical_per_person','kkt_common_per_person'):
            if not finite(d.get(name)) or not 0<=d[name]<=KKT_LIMIT:reasons.append(name)
        for name in ('native_loglik_recalculated','common_loglik_python'):
            if not finite(d.get(name)):reasons.append(name)
        if not finite(d.get('native_mapping_error')) or not 0<=d['native_mapping_error']<=1e-5:reasons.append('NATIVE_MAPPING')
        for suffix in ('native','common','residual'):
            for tag in ('','_coarse'):
                lo,cond=d.get('lambda_min_'+suffix+tag),d.get('condition_'+suffix+tag)
                if not finite(lo) or lo<=0 or not finite(cond) or not 1<=cond<=CONDITION_LIMIT:
                    reasons.append('INFORMATION_'+suffix+tag.upper())
        for suffix in ('native','common'):
            v=d.get('stability_'+suffix)
            if not finite(v) or not 0<=v<=STABILITY_LIMIT:reasons.append('STABILITY_'+suffix)
        if (d.get('information_point')!='H1_PHYSICAL_AT_EMBEDDED_H0' or not d.get('information_binding') or
                d.get('information_binding')!=r.get('information_binding')):reasons.append('INFORMATION_POINT')
        if set(d.get('residual',{}))!={'native','common'}:reasons.append('RESIDUAL_MISSING')
        for value in d.get('residual',{}).values():
            if value.get('scope')!='EFFICIENT_RESIDUAL_AT_EMBEDDED_H0' or value.get('dimension')!=c['d']+c['m'] or not value.get('matrix_hash'):
                reasons.append('RESIDUAL_SCOPE')
            if not value.get('metrics',{}).get('regular'):reasons.append('RESIDUAL_INFORMATION_OR_STABILITY')
        if r['engine'].get('parity_manifest_id') is None:reasons.append('PARITY_MANIFEST_UNAVAILABLE')
        return list(dict.fromkeys(reasons))
    except (KeyError,TypeError,ValueError,AttributeError):return ['INCOMPLETE_RECEIPT']


def _fit_facts(fit, settings):
    return dict(loglik=float(fit.log_likelihood), n_parameters=int(fit.n_parameters),
                converged=bool(fit.converged), iterations=int(fit.n_iterations),
                optimizer_termination={'reported_converged': bool(fit.converged), 'message': 'unexposed'},
                start_policy=('registered default cold start; max_iter={max_iter}; tol={tol}; '
                              'n_quadpts={n_quadpts}').format(**settings))


def production_receipts(cache, designs, *, model, responses, original_groups,
                        item_order, original_levels, canonical_levels,
                        category_labels, anchors, settings, total_wall_seconds):
    """Create same-call receipt pairs for actual production fits.

    No receipt computation occurs unless deployment explicitly requests V2 and
    the current source/runtime has a valid committed parity certificate.
    Individual numerical failures remain fail-closed records, never fallbacks.
    """
    if not production_activation_requested():
        return None
    total_limit=65 if model=='3PL' else 600 if model=='4PL' else 0
    if not isinstance(total_wall_seconds,(int,float)) or not np.isfinite(total_wall_seconds) or total_wall_seconds>total_limit:
        return [dict(receipts=None,error='TOTAL_WALL_LIMIT') for _ in designs]
    session = DiagnosticSession()
    if session.engine.get('parity_manifest_id') is None:
        return [dict(receipts=None, error='PARITY_MANIFEST_UNAVAILABLE') for _ in designs]
    from core.joint_dif_physical import PhysicalLikelihood, coefficients_from_fit
    y=np.asarray(responses);raw_groups=np.asarray(original_groups)
    level_map=dict(zip(canonical_levels,original_levels));out=[]
    context=dict(responses=y,groups=raw_groups,item_order=list(item_order),
                 original_levels=list(original_levels),canonical_levels=list(canonical_levels),
                 category_labels=list(category_labels),
                 anchor_map={item:list(canonical_levels) for item in anchors})
    for design in designs:
        try:
            scope=tuple(design['scope']);data={g:y[raw_groups==level_map[g]] for g in scope}
            points=[];facts=[];current_bindings=[]
            from core.joint_dif_boundary import fit_binding
            for hypothesis,free in zip(('H0','H1'),(design['H0'],design['H1'])):
                fit=cache[(scope,tuple(free[0]),tuple(free[1]))]
                points.append(PhysicalLikelihood(model,data,coefficients_from_fit(fit),scope,item_order,
                                                 free[0],free[1],settings['n_quadpts']))
                facts.append(_fit_facts(fit,settings))
                binding_context=dict(model=model,scope=list(scope),family=design['family'],
                    item=design['item'],hypothesis=hypothesis,
                    free_discrimination=list(free[0]),free_intercepts=list(free[1]))
                current_bindings.append(fit_binding(fit,binding_context))
            pair=pair_receipts(points[0],points[1],family=design['family'],item=design['item'],
                               facts0=facts[0],facts1=facts[1],context=context,session=session)
            out.append(dict(receipts=pair,error='',call_id=session.call_id,
                            receipt_ids=tuple(r.receipt_id for r in pair),
                            current_engine=session.engine,
                            current_fit_bindings=tuple(current_bindings)))
        except (ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError,OSError) as exc:
            out.append(dict(receipts=None,error=type(exc).__name__))
    costs=session.costs(model);costs['total_call_wall_seconds']=float(total_wall_seconds)+costs['receipt_wall_seconds']
    if not costs['engineering_limits_met'] or costs['total_call_wall_seconds']>total_limit:
        return [dict(receipts=None,error='ENGINEERING_LIMIT',costs=costs) for _ in designs]
    for entry in out:entry['costs']=costs
    return out
