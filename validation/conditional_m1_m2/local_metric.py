"""Verified physical ellipsoid geometry from the retained continuous jets."""
from archive_cert import *
import hashlib
jets={44:'4189048C0B93FE9421323946C776CEAB4F70C831CA200B7F82AAE3C433BA2766',
45:'142B1F5D866AFEFFC6A2E7D8042AA5AB994A245AE6D43C616009F89B655B2803',
76:'235481192EFCC7552C0275B11843529AE15C62607F044E4FF7C7140283B5EB70',
77:'116D51CDA8D00DBAD856C1B9AF95FFB27349D90279F9FAC5C34EF0BD26D53387'}
def norm(a):return up(np.sqrt(red(I(a)*a).h))
def geom(row):
    fn=f'jet{row}.npz'
    with open(fn,'rb') as f:assert hashlib.sha256(f.read()).hexdigest().upper()==jets[row]
    z=np.load(fn)
    k=3 if row<76 else 4
    p=4+12*(k-2);n=p+32
    M=np.eye(n)
    if row%2:M=M[4:]
    else:
        M[p+4,0]=M[p+4,2]=M[p+5,1]=M[p+5,3]=-1
    s=mul(M,I(*z['s']))
    H=mul(M,tr(mul(M,I(*z['h']))))
    T=np.linalg.inv(np.linalg.cholesky(mid(H)))
    eye=mul(T,tr(mul(T,H)))
    err=red(I(ab(eye-np.eye(len(T))))).h.max()
    assert err<1
    faces=np.array([[v[2],1-v[3]][:k-2] for v in unpack(row,0)[1]]).ravel()
    active=np.where(faces==0)[0]+(0 if row%2 else 4)
    # Only a proposed outward normal. Its sign and the full residual are checked.
    a=np.zeros(len(T))
    a[active]=np.minimum(0,np.linalg.lstsq(T[:,active],T@mid(s),rcond=None)[0])
    assert np.all(a<=0)
    r=norm(ab(mul(T,s-a)))
    R=float((I(r)*2/(I(1)-err)).h)
    axes=up(R*norm(T))
    L=at(s,slice(-4,None))
    return k,M,s,H,T,err,r,R,axes,active
if __name__=='__main__':
    for row in jets:
        k,M,s,H,T,err,r,R,b,j=geom(row)
        print(row,err,r,R,b.max(),b[j].max(),b[-4:],b[-32:-30])
