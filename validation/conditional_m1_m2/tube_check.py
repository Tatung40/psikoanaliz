"""Verify scalar interpolation for all offsets and all whitened Rayleigh directions."""
from tube import *
from fractions import Fraction as F
from math import prod

def upF(x):return float(up(float(x)))
def dnF(x):return float(down(float(x)))
def weights():
    # 4096 dyadic cells. Factorwise interval suprema using exact integers.
    n=4096;xs=[x*16 for x in nodes]
    L=[];om=[]
    den=[prod(abs(x-y) for y in xs if y!=x) for x in xs]
    for i in range(n):
        d=[max(abs(i-x),abs(i+1-x)) for x in xs]
        val=prod(d)
        L.append([upF(F(val//di,t)) for di,t in zip(d,den)])
        om.append(upF(F(val*10*10**13,(n*9)**len(xs)*9)))
    return I(np.array(L)),I(np.array(om))

def final(row,ext,L,rem):
    k,M,s,H,T,err,r,R,b,active=geom(row)
    z=np.load(f'proof{row}.npz')
    h=z['h'];e=z['axes']
    assert np.array_equal(T,z['T']) and (h[active]==0).all()
    assert (e>=up(float(z['radius'])*norm(T))).all()
    assert max(g['relative'] for g in ext['groups'])<.02
    # A feasible transverse offset keeps every active coordinate feasible along
    # the full segment. All other coordinates stay inside their walls.
    for g in range(3):
        (mu,var),co,_=unpack(row,g)
        G=M@chart(k,g).T
        W=mask(G.T,I(abs(h))+e).h
        for i,(a,d,c,u) in enumerate(co):
            assert a-W[k*i]>.1 and a+W[k*i]<3.1 and abs(d)+W[k*i+1]<2.1
            for j,y in enumerate([c,1-u][:k-2]):
                q=W[k*i+2+j]
                assert (y==0 or y>q) and y+q<.5
        assert abs(mu)+W[-2]<.6 and .85+W[-1]<np.sqrt(var)<1.2-W[-1]
    def dev(path):
        f=np.load(path)
        return radius(change(T,I(f['l'],f['h']))-np.eye(len(T)))
    ds=[dev(f'tube{row}_{i}.npz') if i!=256 else dev(f'end{row}.npz') for i in nodes]
    delta=float((red(L*ds)+rem).h.max())
    rad=F(float(z['radius']));res=F(float(z['rr']))
    a=1-F(delta)
    assert a>0 and res<a*rad
    loss=res**2*2000/(2*a)
    # Original point is in the tube. The cap maximum is in the relative
    # interior of the untruncated ellipsoid and globally maximizes over the tube.
    gain=[float(z['gain'][0]),upF(F(float(z['gain'][1]))+loss)]
    assert gain[0]>0
    spec=spectral(H)
    lower=F(spec[0])*a/(1+F(err))
    upper=F(spec[2])*(1+F(delta))/(1-F(err))
    assert upper/lower<10**8
    assert ext['margin']>0 and abs(h[-31])+e[-31]<.01
    return dict(row=row,initial_deviation=dev(f'box{row}.npz'),initial_radius=R,
                center_metric_residual=r,axis_max=float(b.max()),
                tube_axis_max=float(e.max()),tube_displacement_upper=float(up(abs(h)+e).max()),
                radius=float(rad),cap_residual=float(res),node_bounds=ds,
                remainder=max(rem.h),deviation=delta,
                inward_margin=dnF(a*rad-res),min_curvature=dnF(lower),
                condition_upper=upF(upper/lower),cap_loss_upper=upF(loss),local_loss=gain)
if __name__=='__main__':
    import sys
    W,E=weights()
    with open('exterior.jsonl') as f:ext={q['row']:q for q in map(json.loads,f)}
    for r in map(int,sys.argv[1:]):
        print(json.dumps(final(r,ext[r],W,E)),flush=True)
