"""Use completed bounds only. No extra integrations."""
from fractions import Fraction as F
from tube_check import dnF, upF
from local_metric import *
from pathlib import Path
def rows(p):
    return {r['row']:r for r in map(json.loads,Path(p).read_text().splitlines())}
data=rows("tube_bounds.jsonl")
ext=rows("exterior.jsonl")
assert data.keys()==ext.keys()==jets.keys()
out={}
for row,v in data.items():
    assert v['deviation']<1 and v['inward_margin']>0
    assert v['min_curvature']>0 and v['condition_upper']<=1e8
    assert 0<v['local_loss'][0]<=v['local_loss'][1]
    assert ext[row]['margin']>251
    assert ext[row]['excluded'][0]>.2825 and ext[row]['excluded'][1]<.99991
    # Check that the linked interval at zero contains the retained Hessian.
    k,M,s,H,*_=geom(row)
    f=np.load(f'tube{row}_0.npz')
    disjoint=np.ones_like(H.l,dtype=bool)
    for g in range(3):
        present=(M@chart(k,g).T!=0).any(axis=1)
        disjoint &= ~np.outer(present,present)
    miss=(f['l']>H.l)|(f['h']<H.h)
    # Keep literal noncontainment. For group-disjoint columns the mixed
    # derivative vanishes identically on the whole neighborhood.
    assert np.array_equal(miss,disjoint)
    assert ((f['l']<=0)&(f['h']>=0)&(H.l<=0)&(H.h>=0))[disjoint].all()
    assert ((f['l']>=H.l)&(f['h']<=H.h))[disjoint].all()
    # Previous analytic lower bound for the unrestricted maximum.
    gain=I(0)
    for g in (1,2):
        m=at(s,len(M)-4+2*(g-1))
        gain=gain+m*m*2000*2000*unpack(row,g)[0][1]/800
    out[row]=dict(previous_Jensen=max(0,float(gain.l)),own_entries=int(H.l.size),noncontained_exact_zeros=int(miss.sum()))
for row in (45,77):
    a,b=map(F,data[row]['local_loss'])
    c,d=map(F,data[row-1]['local_loss'])
    interval=[dnF(2*(c-b)),upF(2*(d-a))]
    assert max(map(abs,interval))<=.001
    out[row]['local_LR_minus_archived_continuous']=interval
print(json.dumps(out,indent=2))
