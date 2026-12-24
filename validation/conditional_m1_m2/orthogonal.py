"""Offline projection of retained matrix files only. No quadrature or fits."""
from pathlib import Path
import hashlib, subprocess, json, sys
from fisher import I, np, audit, at, mid, mm, tr, sym, ab

hashes = {
 'fisher45.npz':'E194E6719CAF7FB2F69497D4DF6C3EF203B77907AD4FC4F16631223BDE83EBD4',
 'fisher77.npz':'5572ED1D04B2453052F489F14DFF749B9CBC2CE7F1C26FFF0DBE47B7FB4235B5',
 'fr45.bin':'DBFB37384B83CF4F878CB8731AD940666490F9C9C6A7974E724B36B1D6BED3EA',
 'fr77.bin':'27F87634CEAFE9E045A20B456A28C1CEA9C5BDAA11168B84463DF98A7E3E554D'}
for name,digest in hashes.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest().upper()==digest
subprocess.run([sys.argv[1],'--vanilla','orthogonal.R',*(sys.argv[2:] or ['45','77'])],check=True)
for row in (45,77):
    F=I(*np.load(f'fisher{row}.npz')['J'])
    B=at(F,np.s_[:4,4:])
    C=at(F,np.s_[4:,4:])
    c=audit(C)
    W=np.linalg.solve(mid(C),mid(B).T).T
    T=I(np.c_[np.eye(4),-W])
    r=I(ab(mm(I(W),C)-B).ravel())
    err=float(((r*r).sum()/c[0]).h)
    J=mm(mm(T,F),tr(T))+sym(err)
    j=audit(J)
    v=np.fromfile(f'orth{row}.bin','<f8')
    assert v.size==41
    R=I(*v[:32].reshape(2,4,4).transpose(0,2,1))
    assert np.all(np.maximum(R.l,J.l)<=np.minimum(R.h,J.h))
    print(json.dumps(dict(row=row,python_nuisance=c,python_final=j,
        r_remaining=v[32:36].tolist(),r_final=v[36:40].tolist(),
        corrections=[err,v[40]],max_midpoint_gap=np.max(abs(mid(R)-mid(J))),
        python_bounds=[J.l.tolist(),J.h.tolist()],r_bounds=[R.l.tolist(),R.h.tolist()])))
