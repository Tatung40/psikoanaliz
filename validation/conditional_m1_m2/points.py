"""Export exact binary64 inputs. ROOT = PR checkout, AUX = f479d650 checkout."""
import numpy as np, hashlib, os, json, csv
from pathlib import Path
E=Path(os.getenv('ROOT','../..'))/'validation/evidence'
B=E/'python_mirt_dif_joint_305/baseline'
def read(path,expected):
    b=path.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected
    return b.decode()

def prepare():
    d=list(csv.reader(read(B/'data_binary.csv','b00b2f250a5ab667a0f70d1af1fd2c4f392759cb').splitlines()))
    assert d.pop(0)==[f'M{i}' for i in range(1,13)]+['G3']
    rows=json.loads(read(B/'python_coefficients.json','2098c48668eba6322e4afaf280dc1b053fe71af7'))
    ref=json.loads(read(E/'recovery_v5/reference/reference.json','7fa922ad6d7233633e466fff1ec4ee7694eb94f2'))
    orig=json.loads(read(Path(os.environ['AUX'])/'tests/fixtures/joint_dif_receipt_v2/original_python_v3_4pl_201.json','31d9f6975d38fee7ace8104f297fa6f8b4a6a374'))
    assert all(r[-1] in ['R','F0','F1'] for r in d)
    for row in (45,44,77,76):
        K=3 if row<76 else 4
        if K==3:params=rows[row]
        else:
            [record]=[x for x in (ref if row==77 else orig) if x['row']==row]
            assert record['quadpts']==201 and record['converged']
            params=record['coefficients']
        for g,key in enumerate(['reference','F0','F1']):
            group=params[key]
            y,f=np.unique(np.array([r[:-1] for r in d if r[-1]==('R' if not g else key)],float),axis=0,return_counts=True)
            assert np.all((y==0)|(y==1))
            a=np.array([[i['discrimination'][0],i['difficulty'][0],i['guessing'][0],i.get('upper',[1])[0]] for i in group['items']])
            mu,v=group['mean'],group['var']
            if not g:
                base=a
                assert mu==0 and v==1
            assert .8<v<1.44 and abs(mu)<.6
            assert np.all((a[:,0]>.1)&(a[:,0]<3.1)&(abs(a[:,1])<2.1)&(a[:,2]>=0)&(a[:,2]<.5)&(a[:,3]>.5)&(a[:,3]<=1))
            assert K==4 or np.all(a[:,3]==1)
            for i in range(12):
                assert np.array_equal(a[i,2:],base[i,2:])
                if i!=6 and (row%2 or i!=2):assert np.array_equal(a[i],base[i])
            np.r_[mu,v,a.ravel(),np.c_[f,y].ravel()].astype('<f8').tofile(f'pt{row}_{g}.bin')
            print(row,g,len(y),sum(f),mu,v)
if __name__=='__main__':prepare()
