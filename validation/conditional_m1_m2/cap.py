from loc import *
from formal import witness

def cap(row):
    k,M,s,H,T,err,r,R,b,j=geom(row)
    h=witness(row,k,M,s,H,j)
    assert np.all(h[j]==0)
    ll=u=I(0)
    for g in range(3):
        G=M@chart(k,g).T
        l,d=groupH(row,g,k,mask(G.T,I(h)),True)
        ll=ll+l;u=u+mask(G,d)/2000
        co=unpack(row,g)[1]
        t=(G.T@h)[:-2].reshape(12,k)
        assert np.all(co[:,2]+t[:,2]>=0)
        if k==4:assert np.all(1-co[:,3]+t[:,3]>=0)
    old=np.load(f'jet{row}.npz')
    gain=ll-I(*old['ll'])
    a=np.zeros(len(T))
    a[j]=np.linalg.lstsq(T[:,j],T@mid(u),rcond=None)[0]
    assert np.max(a[j])<0
    rr=norm(ab(mul(T,u-a)))
    radius0=max(1e-10,up(2*rr))
    axes=up(radius0*norm(T))
    print('proof',row,rr,radius0,max(abs(h)),gain.pair(),max(axes),flush=True)
    np.savez(f'proof{row}.npz',h=h,T=T,axes=axes,rr=rr,radius=radius0,gain=gain.pair())
    A=enclose(row,k,M,I(h)+sym(axes))
    np.savez(f'end{row}.npz',l=A.l,h=A.h)
    delta=radius(change(T,A)-np.eye(len(T)))
    print('end',row,delta,cost(),flush=True)
if __name__=='__main__':
    for row in jets:cap(row)
