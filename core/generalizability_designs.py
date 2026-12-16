"""Design algebra only; estimation remains the existing external R lme4 bridge."""
import itertools
import json
import re
import numpy as np
import pandas as pd

def specification(spec):
    if not isinstance(spec,dict) or set(spec)-{'facets','parents','fixed','replicated'}:
        raise ValueError('Invalid design specification')
    facets=spec.get('facets',[])
    if not isinstance(facets,list) or not 2<=len(facets)<=5 or len(set(facets))!=len(facets) or 'p' not in facets:
        raise ValueError('Require p and 1–4 distinct facets')
    if any(not isinstance(f,str) or not re.fullmatch('[a-z][a-z0-9]*',f) or f in ('score','rep','residual') for f in facets):
        raise ValueError('Invalid canonical facet identifier')
    facets=sorted(facets,key=lambda f:(f!='p',f))
    parents=spec.get('parents',{});fixed=spec.get('fixed',[])
    if not isinstance(parents,dict) or set(parents)-set(facets) or not isinstance(fixed,list) or len(set(fixed))!=len(fixed) or set(fixed)-set(facets) or 'p' in fixed:
        raise ValueError('Invalid nesting/fixed declaration')
    if type(spec.get('replicated',False))is not bool:raise ValueError('replicated must be boolean')
    closure={}
    def ancestors(f,trail=()):
        if f in trail:raise ValueError('Cyclic nesting')
        p=parents.get(f,[])
        if not isinstance(p,list) or len(set(p))!=len(p) or set(p)-set(facets):raise ValueError('Invalid parents')
        out={f}
        for q in p:out|=ancestors(q,trail+(f,))
        return out
    for f in facets:closure[f]=ancestors(f)
    # A fixed child with random ancestors makes those ancestor components
    # confounded with fixed child means; reject rather than silently drop them.
    if any(not closure[f]<=set(fixed) for f in fixed):raise ValueError('Fixed facets require fixed ancestors')
    order=lambda s:tuple(f for f in facets if f in s)
    sets={order(set().union(*(closure[f] for f in group))) for n in range(1,len(facets)+1) for group in itertools.combinations(facets,n)}
    sets=sorted(sets,key=lambda s:(len(s),s))
    fixed_terms=[s for s in sets if set(s)<=set(fixed)]
    random=[s for s in sets if s not in fixed_terms]
    full=tuple(facets);replicated=spec.get('replicated',False)
    if not replicated:random.remove(full)
    names=lambda s:':'.join(s)
    return dict(facets=facets,parents={f:sorted(parents.get(f,[])) for f in facets if parents.get(f)},
        fixed=sorted(fixed),replicated=replicated,closure={f:order(v) for f,v in closure.items()},
        random_terms=[names(s) for s in random],fixed_terms=[names(s) for s in fixed_terms],
        residual='residual' if replicated else names(full),
        source_facets={**{names(s):list(s) for s in random},('residual' if replicated else names(full)):list(full)+(['rep']if replicated else [])})

def structure(data,spec,columns,score):
    plan=specification(spec);facets=plan['facets']
    if set(columns)!=set(facets) or not data.columns.is_unique:raise ValueError('Facet column mapping differs')
    selected=[columns[f]for f in facets]+[score]
    if len(set(selected))!=len(selected):raise ValueError('Roles require distinct columns')
    df=data.loc[:,selected].copy();df.columns=facets+['score']
    if df.isna().any().any():raise ValueError('Missing identities/scores are not silently deleted')
    df['score']=pd.to_numeric(df.score,errors='raise')
    if not np.isfinite(df.score).all() or df.score.nunique()<2 or not 4<=len(df)<=500:raise ValueError('Finite variable scores; generic kernel audit supports 4–500 observations')
    levels={}
    for f in facets:
        code,labels=pd.factorize(df[f],sort=False);df[f]=code
        levels[f]=[{'label':str(x),'type':type(x).__name__}for x in labels]
        if not 2<=len(labels)<=100:raise ValueError('Each facet requires 2–100 observed levels')
    counts={}
    for f in facets:
        parents=plan['parents'].get(f,[])
        if parents:
            # IDs are global within the declared facet, not ambiguous local codes.
            if any(df.groupby(f)[p].nunique().max()!=1 for p in parents):raise ValueError('Nested IDs must uniquely identify their parent tuple')
            n=df.groupby(parents,observed=True)[f].nunique()
            if n.min()<2:raise ValueError('At least two child levels per parent tuple')
            counts[f]=int(n.min())
        else:counts[f]=int(df[f].nunique())
    cell_counts=df.groupby(facets,observed=True).size()
    if not plan['replicated'] and cell_counts.max()>1:raise ValueError('Replicated cells require explicit declaration')
    if plan['replicated']:
        if cell_counts.min()<2:raise ValueError('Replicated design requires at least two observations in each observed cell')
        counts['rep']=int(cell_counts.min())
    def block(term):
        names=term.split(':');codes=pd.factorize(pd.MultiIndex.from_frame(df[names]),sort=False)[0]
        return np.eye(int(codes.max())+1)[codes]
    X=np.ones((len(df),1))
    for term in plan['fixed_terms']:X=np.column_stack((X,block(term)))
    # Rank-revealing projection; fixed effects are retained in full by R contrasts.
    u,s,_=np.linalg.svd(X,full_matrices=False)
    rank=int(np.linalg.matrix_rank(X))
    if rank>=len(df):raise ValueError('Fixed effects exhaust residual contrasts')
    Q=u[:,:rank];P=np.eye(len(df))-Q@Q.T
    kernels=[]
    for term in plan['random_terms']:
        Z=block(term);K=P@(Z@Z.T)@P;kernels.append(K)
    kernels.append(P)
    gram=np.array([[np.sum(a*b) for b in kernels] for a in kernels])
    diag=np.diag(gram)
    if np.any(diag<=0):raise ValueError('Component is confounded with fixed effects')
    ev=np.linalg.eigvalsh(gram/np.sqrt(np.outer(diag,diag)))
    if ev[0]<=0 or ev[-1]/ev[0]>1e10:raise ValueError('Covariance components are not identifiable after fixed-effect projection')
    person=set(plan['closure']['p'])
    universe=[name for name,fs in plan['source_facets'].items()if name!=plan['residual'] and 'p'in fs and set(fs)<=person|set(plan['fixed'])]
    plan['universe_terms']=universe
    return df,counts,dict(levels=levels,fixed_rank=rank,plan=plan,coefficients_admissible=bool(universe),
        kernel_condition=float(ev[-1]/ev[0]),kernel_min_eigenvalue=float(ev[0]))

def coefficient_row(variance,spec,counts):
    plan=specification(spec);person=set(plan['closure']['p']);fixed=set(plan['fixed'])
    if set(counts)!=set(plan['facets'])|({'rep'}if plan['replicated']else set()):raise ValueError('D target facets differ')
    U=R=A=0.
    for name,row in variance.iterrows():
        value=float(row.coefficient_variance)
        if not np.isfinite(value) or value<0:raise ValueError('Invalid component')
        fs=set(plan['source_facets'][name])
        # Parents of p define strata; comparisons are WITHIN parent strata.
        divisor=float(np.prod([counts[f]for f in fs-person]))
        contribution=value/divisor
        if name!=plan['residual'] and 'p'in fs and fs<=person|fixed:U+=contribution
        elif fs-(person|fixed):
            A+=contribution
            if 'p'in fs:R+=contribution
    if U<=0 or R<0 or A<R-1e-12:raise ValueError('Universe/error decomposition unavailable')
    return dict(universe=U,relative_error=R,absolute_error=A,relative_sem=float(np.sqrt(R)),absolute_sem=float(np.sqrt(A)),
        **{'rho^2':U/(U+R),'phi^2':U/(U+A)})

def presets(name):
    # Colon convention is child:parent; parentheses remove crossed/nested ambiguity.
    options={
      'p:i:r':dict(facets=['p','i','r'],parents={'p':['i'],'i':['r']},replicated=True),
      'p:r:i':dict(facets=['p','i','r'],parents={'p':['r'],'r':['i']},replicated=True),
      '(p:i) x r':dict(facets=['p','i','r'],parents={'p':['i']},replicated=True),
      '(p:r) x i':dict(facets=['p','i','r'],parents={'p':['r']},replicated=True)}
    return options[name]
