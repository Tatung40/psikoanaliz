"""Proof arithmetic on saved endpoints. No new numerical likelihood."""
from fractions import Fraction as F
from pathlib import Path
import math,json
D=json.loads(Path('global_results.json').read_text())
faces={x['row']:x for x in map(json.loads,Path('exterior.jsonl').read_text().splitlines())}
local={x['row']:x for x in map(json.loads,Path('tube_bounds.jsonl').read_text().splitlines())}
r=F(1,1024)
def slack(row,r,t):
    return F(local[row]['local_loss'][1])+t+2000*(9*r*r/8+110*r/10**6)
for z in D['chain']:
    i=z['row']
    c=list(map(F,z['c']))
    assert len(c)==11 and min(c)>22
    u=F(1,2**15)
    assert F(local[i]['tube_axis_max'])<u/10
    n=(2*u)**11/4*math.prod(c)*(F(11,2)/slack(i,u,0))**11
    assert int(z['box_lower'])==int(n)
    # Rescale the pure independent-node obstruction, including .001 extra slack.
    coef=(1-18*r)*(min(c)-F(9,2)*2000*r)
    assert coef>13
    extra=(2*r)**11/4*(11*coef/(2*slack(i,r,F(1,1000))))**11
    assert extra>10**17
    print(i,"boxes at exact and .001",int(n),int(extra))

L=D['limits']
for key,z in L['rows'].items():
    gap=F(z['gap'])
    assert F(z['both'])>gap
    for g in (1,2):
        event=z['event'][g-1]
        others=F(L['universal'][0])+F(L['universal'][3-g])
        assert F(event['lower'])+others>gap
        if int(key)<76:
            # At least 370 not-all-one cases, including >=.8 successes as a fraction.
            M1=faces[int(key)]['groups'][g]['m1']
            assert M1>=326 and event['hits']>=370 and event['high']==12
            tail=L['tail'][g-1]
            adj=F(tail['diffuse3'])+370*2*F(3,10)**2-F(tail['penalties'][1])
            assert adj+others>gap
assert sum(x['slabs'] for x in D['boxes'])==932
for x in D['boxes']:
    assert x['linked']['0.0']['missed']==0
for k in D['boxes'][0]['linked']:
    print(k,'linked pruned',sum(x['linked'][k]['excluded'] for x in D['boxes']))
print('independent pruned',sum(x['independent']['excluded'] for x in D['boxes']))
print('tail and entropy controls OK')
