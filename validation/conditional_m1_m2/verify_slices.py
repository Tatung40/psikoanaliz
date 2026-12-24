"""Check archived precision and ordering. Each engine must qualify on its own."""
import ast
import csv
import json
import re
from pathlib import Path

def lines(p):
    return Path(p).read_text(encoding='utf8').splitlines()

def key(row):
    return tuple(map(float, row[:3]))

def check(engine, rows, boxes):
    original = {key(r): list(map(float, r[3:5]))
                for r in list(csv.reader(lines(engine+'_m2.csv')))[1:]}
    assert len(original) == 12 and len(rows) == 14 and len(boxes) == 4
    final = {}
    failed = []
    for row in rows:
        d, m, t, lo, hi = row
        k = key(row)
        assert 0 < lo <= hi < 1
        if k in final:
            assert (d, m) == (4, 24)
        if hi-lo > .01:
            failed.append(k)
        final[k] = lo, hi
    assert failed == ([(4,24,4.5)] if engine == "python" else [])
    assert set(final) == set(original)
    assert all(hi-lo <= (1e-8 if d == 1 else .01)
               for (d,m,t),(lo,hi) in final.items())
    assert set(map(key,boxes)) == {k for k in final if k[0]==1}
    for row in boxes:
        k = key(row)
        a,b = original[k]
        lo,hi = row[3:5]
        u,v = final[k]
        assert a <= lo <= u <= v <= hi <= b and hi-lo <= .01
    print(engine, 'initial width failures',failed,'final 12/12, nested boxes 4/4')

py = [json.loads(x) for x in lines('python_slice.jsonl')+lines('refined.json')]
boxes = [r for s in lines('box_py.txt') for r in
         ast.literal_eval(re.sub(r'np.float64\(([^)]+)\)',r'\1', s.split(']]')[0]+']]'))]
check('python', [[p['d'],p['m'],*v] for p in py for v in p.get('intervals',[])], boxes)
r = [list(map(float,s.split()[1:])) for s in lines('slice_r.txt') if s.startswith('result ')]
check('r', [w[:2]+w[3:6] for w in r],
      [list(map(float,s.split(','))) for s in lines('box_r.txt') if s.startswith('1,')])

# Exact hundredths, missing members occupy unit slots, genuine zero stays zero.
def holm(p):
    a = [100 if x is None else x for x in p]
    result = [None]*len(p)
    mx = 0
    for j,i in enumerate(sorted(range(len(p)),key=a.__getitem__)):
        mx = max(mx, (len(p)-j)*a[i])
        if p[i] is not None:
            result[i] = min(100,mx)
    return result

for M in (2,6):
    missing = [None]*(M-2)
    for x,y in [([0,1],[0,M-1]),([1,1],[M,M]),([4,2],[4*(M-1),2*M])]:
        assert holm(x+missing) == y+missing
    for a in range(5):
        for b in (1,2):
            u,v = holm([a,b]+missing)[:2]
            assert 0 <= u <= 4*(M-1) and M-1 <= v <= 2*M
print('Holm endpoint reversal, ties, zero and missing slots OK')
