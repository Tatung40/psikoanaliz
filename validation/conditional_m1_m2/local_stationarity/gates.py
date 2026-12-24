from check import check,rows,root,here,np,hashlib
from core.joint_dif_physical import quadrature
_,lw,z=quadrature('common',61,0.,1.)
np.r_[z,lw].astype('<f8').tofile(here/'gh.bin')
for tag in ('3-2','3-3'):
    v=check(tag,(z,lw))
    print(v)
    assert v['box'][1]<0

for row in rows:
    if row['event']!='candidate' or row['id'][0]!='4':continue
    tag=row['id']
    needles={'4-1':(1,3),'4-2':(11 if row['role']=='H0' else 9,2),'4-3':(8,2)}
    item,field=needles[tag]
    data=np.stack([np.fromfile(root/(tag+'.replay'+str(j)),'<i4') for j in (1,2,3)])
    Y=(data[:,:,None]>>np.arange(11,-1,-1))&1
    assert hashlib.sha256(Y.astype('u1').tobytes()).hexdigest()==next(b['sha256'] for b in rows if b['id']==tag and b['event']=='replay')
    for g,group in enumerate(['reference','F1','F2']):
        q=row['details']['coefficients'][group]
        X=np.array([[e[t][0] for t in ('discrimination','difficulty','guessing','upper')] for e in q['items']])
        if not g:value=X[item-1,field]
        assert value==X[item-1,field]
        np.r_[X.ravel(),q['mean'],q['var'],Y[g,:400].ravel()].astype('<f8').tofile(here/(tag+row['role']+str(g)+'.bin'))
