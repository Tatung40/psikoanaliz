"""Pointwise conservative LR envelope; operational diagnostics are not a LAN proof."""
import hashlib
import json
import numbers
import platform
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.stats import chi2

from core.joint_dif_inference import native_latent_bounds, planned_holm

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'validation/boundary_cone/POINTWISE_BOUND_PROTOCOL.md'
PROTOCOL_COMMIT = '8b8c898e60c4c89feb16a5d738973caa7dd72673'
PROTOCOL_SHA256 = '3ed56d9b84a2cf632ffd653a4dafb3b63799f73ad6e8d5ee6ff605fb904bd096'
NUISANCE_DIMENSIONS = MappingProxyType({'3PL': 12, '4PL': 24})
ACTIVITY_TOLERANCE = 1e-6
METHOD = 'Asimptotik konservatif sınır düzeltmeli LR'
UNAVAILABLE = 'Bu veri ve model koşullarında güvenilir p-değeri hesaplanamadı.'
SOURCE_FILES = (PROTOCOL, 'core/joint_dif_boundary.py', 'core/python_mirt_dif.py',
                'core/joint_dif_inference.py')
LIMITATIONS = ('Yöntem, sabit ve düzenli bir sıfır hipotezi noktasında asimptotik ve konservatiftir. '
              'Karışım gerçek sıfır dağılımı olarak ileri sürülmez. Sonlu örneklemde kesinlik, '
              'zayıf tanımlanabilirliğe karşı tekdüze geçerlik veya global optimum güvencesi sağlamaz. '
              'Genuine g=0/u=1 yüzleri ile hesaplama kutusunun duvarları ayrı tutulur. '
              'Koşullar ve sayısal tanılar ayrıntılı yöntem kılavuzunda açıklanır.')


def p_boundary_upper_bound(LR, d, model):
    """Survival of the registered stochastic envelope, not an exact null law.

    The caller must establish the protocol's assumptions and diagnostics for the
    same statistic. There is no implicit eligibility or alternative reference.
    """
    if model not in NUISANCE_DIMENSIONS:
        raise ValueError('Registered model must be 3PL or 4PL')
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or d <= 0:
        raise ValueError('df must be a positive stored integer parameter-count difference')
    if isinstance(LR, (bool, np.bool_)) or not isinstance(LR, numbers.Real) or not np.isfinite(LR) or LR < 0:
        raise ValueError('LR must be finite and nonnegative; negative LR is never clipped')
    m = NUISANCE_DIMENSIONS[model]
    return float(.5 * chi2.sf(LR, d+m-1) + .5 * chi2.sf(LR, d+m))


def source_fingerprints():
    return {name: hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for name in SOURCE_FILES}


def runtime_identity():
    import mirt
    import scipy
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, mirt=mirt.__version__)


def fit_binding(fit, context):
    """Bind diagnostics to data/design/solver and exact current coefficient point."""
    groups = []
    for gi, label in enumerate(fit.group_labels):
        engine = fit.model.get_group_model(gi)
        dist = fit.latent_distributions[gi]
        groups.append(dict(label=label, mean=np.asarray(dist.mean).tolist(), cov=np.asarray(dist.cov).tolist(),
                           items=[{name: np.asarray(value).tolist() for name, value in engine.get_item_parameters(j).items()}
                                  for j in range(engine.n_items)]))
    payload = dict(context=context, groups=groups, loglik=float(fit.log_likelihood),
                   parameters=int(fit.n_parameters), converged=bool(fit.converged))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def computational_bound_reasons(fit, model, tol=ACTIVITY_TOLERANCE):
    """Activity tolerance is a numerical diagnostic, never a uniform margin."""
    reasons = list(native_latent_bounds(fit, tol))
    shared = None
    for gi in range(len(fit.group_labels)):
        engine = fit.model.get_group_model(gi)
        if engine.n_items != 12:
            reasons.append('UNREGISTERED_ITEM_COUNT')
        asymptotes = []
        for j in range(engine.n_items):
            q = engine.get_item_parameters(j)
            required = ['discrimination', 'difficulty', 'guessing'] + (['upper'] if model == '4PL' else [])
            if any(name not in q or np.asarray(q[name]).size != 1 for name in required):
                reasons.append('PARAMETER_MAPPING'); continue
            a, b, g = (float(np.asarray(q[name]).item()) for name in required[:3])
            u = float(np.asarray(q['upper']).item()) if model == '4PL' else 1.
            if not np.isfinite([a,b,g,u]).all():
                reasons.append('NONFINITE_PARAMETER'); continue
            if not (.1 <= a <= 5 and -6 <= b <= 6 and 0 <= g <= .5 and .5 <= u <= 1):
                reasons.append('INFEASIBLE_PARAMETER')
            if min(abs(a-.1), abs(a-5), abs(abs(b)-6), abs(g-.5)) <= tol or (model == '4PL' and abs(u-.5) <= tol):
                reasons.append('COMPUTATIONAL_WALL')
            if g >= u or (abs(g-.5) <= tol and abs(u-.5) <= tol):
                reasons.append('FLAT_OR_UNORDERED_ASYMPTOTES')
            asymptotes.append((g,u))
        if shared is None: shared = asymptotes
        elif asymptotes != shared: reasons.append('ASYMPTOTE_EQUALITY')
    return sorted(set(reasons))


def fit_evidence(fit, context, model):
    """Read a same-fit receipt; missing public-library diagnostics fail closed.

    Registered diagnostic producers may attach joint_dif_diagnostics. This module
    does not create reference evidence, optimize parameters, or invoke R. A mere
    convergence flag or archived model-wide agreement is insufficient.
    """
    try:
        if not fit.converged or not np.isfinite(fit.log_likelihood):
            return None, 'CONVERGENCE_OR_LIKELIHOOD'
        reasons = computational_bound_reasons(fit, model)
        if reasons: return None, ';'.join(reasons)
        r = getattr(fit, 'joint_dif_diagnostics', None)
        if not isinstance(r, dict): return None, 'MISSING_SAME_FIT_DIAGNOSTICS'
        sources = source_fingerprints()
        if sources[PROTOCOL] != PROTOCOL_SHA256 or r.get('source_sha256') != sources:
            return None, 'SOURCE_OR_PROTOCOL_IDENTITY'
        if r.get('fit_binding') != fit_binding(fit, context): return None, 'DATA_DESIGN_OR_POINT_IDENTITY'
        if r.get('runtime') != runtime_identity() or runtime_identity()['mirt'] != '1.2.0' or r.get('r_runtime') != {'R':'4.6.1', 'mirt':'1.48'}:
            return None, 'ENVIRONMENT_IDENTITY'
        if r.get('accepted_optimum') is not True or r.get('independent_r') is not True:
            return None, 'MISSING_OPTIMUM_OR_REFERENCE_DIAGNOSTIC'
        for name in ('kkt_native_python','kkt_native_r','kkt_common_python','kkt_common_r'):
            if not np.isfinite(r.get(name,np.nan)) or not 0 <= r[name] <= 1e-5: return None, name
        for suffix in ('r','common_r','common_python'):
            low, condition = r.get('lambda_min_'+suffix,np.nan), r.get('condition_'+suffix,np.nan)
            if not np.isfinite([low,condition]).all() or low <= 0 or not 1 <= condition <= 1e8:
                return None, 'INFORMATION_'+suffix
        # An inactive-face Hessian alone does not establish residual information
        # in the asymptote directions. Missing/full singular information refuses.
        low, condition = r.get('lambda_min_residual',np.nan), r.get('condition_residual',np.nan)
        if not np.isfinite([low,condition]).all() or low <= 0 or not 1 <= condition <= 1e8:
            return None, 'RESIDUAL_INFORMATION'
        for name, limit in [('stability_r',.001),('latent_abs',.005),('native_mapping_error',1e-5),('r_mapping_error',1e-5)]:
            if not np.isfinite(r.get(name,np.nan)) or not 0 <= r[name] <= limit: return None, name
        lp, lr = r.get('common_loglik_python',np.nan), r.get('common_loglik_r',np.nan)
        if not np.isfinite([lp,lr]).all() or abs(lp-lr) > .001: return None, 'REFERENCE_LIKELIHOOD'
        if abs(fit.log_likelihood-r.get('native_loglik',np.nan)) > 1e-5 or not np.isfinite(r.get('native_loglik',np.nan)):
            return None, 'NATIVE_LIKELIHOOD_MAPPING'
        return r, ''
    except (AttributeError, KeyError, TypeError, ValueError, OSError, IndexError):
        return None, 'INCOMPLETE_NUMERICAL_DIAGNOSTICS'


def _v2_pair_evidence(entry, design, row, model, cache):
    """Rebind a produced V2 pair to the current call, fits and engine."""
    from core.joint_dif_receipt import diagnostic_reasons, engine_identity
    try:
        pair=entry.get('receipts') if isinstance(entry,dict) else None
        if not isinstance(pair,tuple) or len(pair)!=2:
            return None,entry.get('error','V2_RECEIPT_MISSING') if isinstance(entry,dict) else 'V2_RECEIPT_MISSING'
        docs=[r.document for r in pair]
        if ([d['hypothesis'] for d in docs]!=['H0','H1'] or
                docs[0]['pair_binding']!=docs[1]['pair_binding']):
            return None,'V2_PAIR_BINDING'
        current_engine=engine_identity()
        if (entry.get('call_id') is None or
                any(d.get('call_id')!=entry['call_id'] for d in docs) or
                tuple(entry.get('receipt_ids',()))!=tuple(r.receipt_id for r in pair) or
                entry.get('current_engine')!=current_engine or
                any(d.get('engine')!=current_engine for d in docs)):
            return None,'V2_CURRENT_CALL_BINDING'
        current_bindings=[];current_fits=[]
        for hypothesis,free in zip(('H0','H1'),(design['H0'],design['H1'])):
            key=(design['scope'],tuple(free[0]),tuple(free[1]))
            fit=cache[key];current_fits.append(fit)
            context=dict(model=model,scope=list(design['scope']),family=design['family'],
                item=design['item'],hypothesis=hypothesis,
                free_discrimination=list(free[0]),free_intercepts=list(free[1]))
            current_bindings.append(fit_binding(fit,context))
        if tuple(entry.get('current_fit_bindings',()))!=tuple(current_bindings):
            return None,'V2_CURRENT_FIT_BINDING'
        for doc,fit in zip(docs,current_fits):
            facts=doc['fit']
            if (facts.get('loglik')!=float(fit.log_likelihood) or
                    facts.get('n_parameters')!=int(fit.n_parameters) or
                    facts.get('converged')!=bool(fit.converged) or
                    facts.get('iterations')!=int(fit.n_iterations)):
                return None,'V2_CURRENT_FIT_BINDING'
        reasons=[diagnostic_reasons(r) for r in pair]
        if any(reasons):return None,';'.join(dict.fromkeys(x for group in reasons for x in group))
        contrast=docs[0]['contrast'];d=int(contrast['d']);LR=float(docs[0]['diagnostics']['LR_signed'])
        common=2*(float(docs[1]['diagnostics']['common_loglik_python'])-
                  float(docs[0]['diagnostics']['common_loglik_python']))
        if not np.isfinite(common) or common<0 or abs(LR-common)>.001:
            return None,'V2_COMMON_LR'
        expected=(len(design['scope'])-1)*(2 if design['family']=='Omnibus' else 1)
        if (contrast!=docs[1]['contrast'] or contrast['model']!=model or contrast['family']!=design['family'] or
            contrast['item']!=design['item'] or contrast['groups']!=list(design['scope']) or
            d!=expected or int(row['df'])!=d or float(row['LR'])!=LR or
            docs[1]['diagnostics']['LR_signed']!=LR):return None,'V2_LR_OR_ROSTER'
        return dict(LR=LR,d=d),''
    except (KeyError,TypeError,ValueError,AttributeError,IndexError):
        return None,'V2_INCOMPLETE_RECEIPT'


def apply_boundary_inference(result, cache, designs, receipt_pairs=None):
    """Annotate existing fits only; absent receipts never trigger a refit/fallback."""
    meta, table = result['metadata'], result['tables']['DIF']
    model = meta['Model']
    table['p'] = np.nan; table['Holm'] = np.nan; table['Method'] = ''
    table['Numerical_reason'] = ''; table['Reason'] = UNAVAILABLE
    registered = (model in NUISANCE_DIMENSIONS and len(meta['Items']) == 12 and
                  len(meta['Groups']) == 3 and len(meta['Studied']) == 2 and
                  set(meta['Anchors']) == set(meta['Items'])-set(meta['Studied']))
    for position,(idx, design) in enumerate(zip(table.index, designs)):
        reason = 'UNREGISTERED_DESIGN'; evidence = []
        if registered and receipt_pairs is not None:
            entry=receipt_pairs[position] if position<len(receipt_pairs) else None
            evidence,reason=_v2_pair_evidence(entry,design,table.loc[idx],model,cache)
            if evidence is not None:
                table.loc[idx,'p']=p_boundary_upper_bound(evidence['LR'],evidence['d'],model)
                table.loc[idx,'Method']=METHOD;table.loc[idx,'Reason']=METHOD;reason=''
        elif registered:
            for free in (design['H0'], design['H1']):
                key = (design['scope'], tuple(free[0]), tuple(free[1])); fit = cache[key]
                context = {name:meta[name] for name in ('Model','Items','Anchors','Studied','Data_SHA256','max_iter','tol','n_quadpts')}
                context.update(scope=list(design['scope']), free_discrimination=list(free[0]), free_intercepts=list(free[1]))
                r, reason = fit_evidence(fit, context, model); evidence.append((fit,r))
                if r is None: break
            if len(evidence)==2 and all(r is not None for _,r in evidence):
                (h0,r0),(h1,r1) = evidence
                d = h1.n_parameters-h0.n_parameters; LR = 2*(h1.log_likelihood-h0.log_likelihood)
                expected = (len(design['scope'])-1)*(2 if design['family']=='Omnibus' else 1)
                common = 2*(r1['common_loglik_python']-r0['common_loglik_python'])
                reference = 2*(r1['common_loglik_r']-r0['common_loglik_r'])
                if (not np.isfinite([LR,common,reference]).all() or min(LR,common,reference)<0 or
                        d != expected or table.loc[idx,'df'] != d or table.loc[idx,'LR'] != LR):
                    reason = 'LR_OR_PARAMETER_COUNT'
                elif abs(common-reference)>.001 or abs(LR-common)>.001:
                    reason = 'REFERENCE_LR'
                else:
                    table.loc[idx,'p'] = p_boundary_upper_bound(LR,int(d),model)
                    table.loc[idx,'Method'] = METHOD
                    table.loc[idx,'Reason'] = METHOD; reason = ''
        table.loc[idx,'Numerical_reason'] = reason
    for (contrast,_), ix in table.groupby(['Contrast','Family']).groups.items():
        M = 2 if contrast=='Omnibus' else 6
        available = table.loc[ix,'p'].notna().to_numpy()
        slots = table.loc[ix,'p'].fillna(1.).to_numpy()
        adjusted = planned_holm(slots,M)
        table.loc[ix,'Holm'] = np.where(available,adjusted,np.nan)
    meta.update(Status=METHOD, Inference=bool(table.p.notna().any()), Limitations=LIMITATIONS,
                Boundary_protocol_commit=PROTOCOL_COMMIT, Boundary_m=NUISANCE_DIMENSIONS[model],
                Boundary_claim='Pointwise asymptotically conservative under the protocol assumptions',
                Boundary_diagnostics='Current-fit receipts required; archived equivalence is not assumed for new inputs')
    return result
