from geometry import *
from core.joint_dif_physical import base_quadrature
import tempfile

def match(a,b):
    assert np.all(np.maximum(a.l,b.l)<=np.minimum(a.h,b.h)), 'interval disagreement'
def numerical(K,Y,role,rec,post=False):
    a=K*100
    p=point(K,Y[:,:a],rec['coefficients'],role)
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        inp=Path(td)/'req';out=Path(td)/'r'
        np.concatenate([[K,3 if rec.get("retained") else 2 if post else int(role=='H1'),a],*base_quadrature(61),*base_quadrature(201),
             p.x,*p.bounds.T,Y.ravel(),rec.get('z',[])]).astype('<f8').tofile(inp)
        runR('candidate',inp,out)
        rows={v[0]:np.array(v[1:],float) for v in map(str.split,out.read_text().splitlines())}
    for j,method in enumerate(['native','common'],1):
        if method not in rec and not post:break
        ll,m,*S=rows['grid'+str(j)]
        v=p.kkt(scheme=method)
        assert abs(ll-v['loglik'])<=1e-8 and max(abs(S-v['score']))/p.n<=1e-5
        assert (m<=1e-5)==(v['kkt_physical_per_person']<=1e-5)
        for a1,b1 in [('own','own'),('embedded','embed'),('residual','resid')]:
            expected=rec.get(method+'_'+a1)
            if post and a1=='own':expected=rec['observed'][method]
            if expected is not None:assert rows[b1+str(j)][0]==int(expected['regular'])
    if 'U' in rec and not post:
        for g,(u,t) in enumerate(rec['U'],1):
            s=rows['U'+str(g)]
            match(I(*u),I(*s[:2]));match(I(*t),I(*s[2:4]))
            assert bool(s[-1])==(u[1]<=t[0])
        G=I(*rows['gradient'].reshape(2,-1))
        if role=='H0':
            H=[i for i,k in enumerate(p.keys) if k[0] in ('c','u')]
            idx=H+[i for i in range(len(p.x)) if i not in H]
            G=at(G,slice(4,None))
        else:
            T,_=mat(p)
            G=mm(I(np.linalg.solve(T.T,np.eye(len(T)))),at(G,np.s_[:,None]))
            idx=list(range(len(p.x)))
        l,u=p.bounds[idx].T;x=p.x[idx]
        R=ab(G).ravel().copy()
        R[x==l]=np.maximum(0,G.h.ravel()[x==l])
        R[x==u]=np.maximum(0,-G.l.ravel()[x==u])
        assert (norm(I(R))<=(3*a)**(-.75) and max(R)<=1e-5)==(rec.get('outcome')!='continuous normal residual')
    if 'switch' in rec:
        w=rows['switch']
        match(I(*rec['switch']),I(*w))
        assert (w[1]<=4+4*np.log(3000))==('projection' in rec)
        if 'projection' in rec:assert rows['projection'][2]<=(3*a)**(-.75)
    if 'C' in rec:
        C=I(*rows['cov'].reshape(2,4,4).transpose(0,2,1))
        Z=I(*rows['Z'].reshape(2,4,1))
        audit(C);match(C,I(*rec['C']));match(Z,I(*rec['Z']))
        b=3000-3*a
        assert (max(rad(C),rad(Z)/np.sqrt(b))<=b**(-.75))==(rec['outcome']!='studentization precision')
        if 'halfQ' in rec:
            import solve_q
            u=I(*solve_q.certificate(Z,C)['Q'])/2
            match(I(*rec['halfQ']),I(*rows['halfQ']))
            match(I(*rec['halfQ']),I(u.l.item(),u.h.item()))
            if 'tail' in rec:
                match(I(*rec['tail']),I(*rows['tail']))
                assert (np.diff(rows['tail'])[0]<=.01)==(np.diff(rec['tail'])[0]<=.01)
                q=rec['halfQ'][0]
                assert abs((1+q)*np.exp(-q)-rec['tail'][1])<=1e-12
                a=rows['halfQ']
                assert max(abs((1+a)*np.exp(-a)-rows['tail'][::-1]))<=1e-12
    if 'projected' in rec:
        sub=rec['projected'];sub['observed']=rec['projected_observed'];sub['outcome']=rec['outcome']
        rows["projected_check"]=np.array([len(numerical(K,Y,role,sub,True))])
    return {k:v.tolist() for k,v in rows.items()}

def analytic():
    for K in (3,4):
        a=100*K
        # Symmetric deterministic extreme-pattern fixture. Expected KKT refusal.
        Y=np.tile(np.arange(1000)[None,:,None]%2,(3,1,12))
        co={g:dict(mean=0.,var=1.,items=[dict(discrimination=[1.],difficulty=[0.],guessing=[0.],upper=[1.]) for i in items]) for g in groups}
        for r in ('H0','H1'):
            rec=dict(coefficients=co,native=True)
            out=numerical(K,Y,r,rec)
            assert out['grid1'][1]>1e-5
            print(K,r,'KKT refusal matched',out['grid1'][1])
if __name__=='__main__':analytic()
def verify(K,Y,role,rec):
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        path=Path(td)/'facts'
        payload=[K,int(role=='H1'),int(rec['converged']),rec['parameters']]
        if rec['converged']:
            p=point(K,Y[:,:K*100],rec['coefficients'],role)
            payload=np.r_[payload,p.x,*p.bounds.T]
        np.array(payload,dtype='<f8').tofile(path)
        answer=runR("facts",path)
    expected={'nonconvergence':'nonconvergence','physical feasibility or wall':'wall'}.get(rec['outcome'],'ok')
    assert answer==expected,(answer,expected)
    return numerical(K,Y,role,rec) if answer=='ok' else answer
