from paired import *
from scipy.special import expit
def fixture():
    raw=bytes([128,1])+bytes(62)
    assert invert(cdf(I(np.ones(4096)/4096)),raw)==2048
    assert hashlib.shake_256(b'abc').hexdigest(16)=='483366601360a8771c6863080cc4114d'
    U0,T=U(np.array([2,2]),I(np.array([.5,.5])),4,300)
    assert U0.l<=-1/6<=U0.h<T.l
    F=I([[2,-1],[-1,2]])
    l=np.array([-2.,0.]);h=np.array([2.,1.])
    for a,c,v in [(1,0,1),(-1,.5,.75)]:
        z,b=project(F,np.array([a,0.]),l,h,1,900)
        assert b['dual_lower']<=v<=b['primal_upper'] and abs(z[1]-c)<=b['distance_upper']
        print('QP',b)
    for bad in [np.array([0,-.1]),np.array([0,.3]),np.array([.1,.2])]:
        try:certify(F,np.array([1.,0.]),bad,l,h,1,900)
        except ValueError:continue
        raise AssertionError("bad primal accepted")
    rr=runR('fixture')
    print(rr)
    for K in (3,4):
        n=12*K+12
        x=np.zeros(n);x[:4]=[1,-1,.5,-.5]
        l=np.full(n,-2.);h=-l
        l[4:4+12*(K-2)]=0
        M=np.eye(n)
        M[:4,4:8]=M[4:8,:4]=np.eye(4)*.5
        z,b=project(I(M),x,l,h,4,300*K)
        assert np.linalg.norm(z[4:8]-[.5,0,.25,0])<=b['distance_upper']
        # analytic likelihood at g=0, u=1 for constant symmetric item curves
        co={g:dict(mean=0.,var=1.,items=[dict(discrimination=[1.],difficulty=[0.],guessing=[0.],upper=[1.]) for i in items]) for g in groups}
        y=np.array([np.zeros((1,12),int),np.ones((1,12),int)]).reshape(2,12)
        data=np.stack([y]*3)
        h0,h1=[point(K,data,co,r) for r in ('H0','H1')]
        t=embedded_h0_chart(h0,h1,'Omnibus','M3')
        assert t['d']==4 and t['m']==12*(K-2) and h1.n_parameters==n
        assert h1.boundary_diagnostics()['genuine_faces'] and h1.feasible()
        for rule in ['native','common']:
            ll,score=h1.value_score(scheme=rule)
            assert abs(ll-h0.value_score(scheme=rule)[0])<1e-10
            assert abs(score[1])<=1e-10 and np.isfinite(score).all()
        print('chart',K,n)
if __name__=='__main__':fixture()
