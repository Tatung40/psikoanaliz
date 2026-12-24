from launch import *
from adaptive import continuous,rules
if __name__=='__main__':
    Rrows=runR('adaptive').splitlines()
    assert len(Rrows)==2
    for sd,line in zip([1.2733150993264468,2.5],Rrows):
        v=I(down(sd),up(sd))
        co=[list(map(I,[1.75,0,.1,.9])) for _ in range(12)]
        z=rules(0,v,co)
        P,_,_=continuous(4,0,v,co)
        r=list(map(float,line.split()))
        assert min(r[0],z[0])>0 and max(r[0],z[0])*1.75*sd<=1.5
        assert max(r[4:6]+z[4:])<=2**-91
        assert P.l[0]<=P.h[-1] and P.l[-1]<=P.h[0]
        match(at(P,0),I(*r[-2:]))
        print(sd,z,r)
