from launch import *
from fixtures import fixture
from cross import analytic
import re
def pipeline():
    p,j,d=continuous(4,0.,I(1.),[[I(1),I(0),I(0),I(1)] for _ in range(12)])
    assert p.l[0]<=p.h[-1] and p.l[-1]<=p.h[0]
    Z,C=score_cov([I(np.c_[np.eye(4),-np.eye(4)]+a) for a in (1,-1)])
    match(C,I(np.eye(4)*2/7));match(Z,I(np.zeros((4,1))))
    r=runR('pipeline')
    vals=[float(x) for x in re.sub(r'\[\d+\]','',r).split()]
    match(I(*vals[:2]),at(p,0))
    match(I(*vals[2:]),at(C,(0,0)))
    print('Continuous and centered covariance verified',vals)
    for K in (3,4):
        rec=dict(outcome='nonconvergence',converged=False,parameters=12*K+8)
        assert verify(K,None,'H0',rec)=='nonconvergence'
    print('R refusal and stage binding OK')
if __name__=='__main__':
    assert not out.exists()
    pipeline()
    print('manifest sources',len(identity()['hashes']))
