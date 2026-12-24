import sys,json,time
sys.path.insert(0,sys.argv[1]);from common import *
import numpy as np
K=int(sys.argv[2]);L=int(sys.argv[3]);t0=time.process_time();N=12*K+2
def chart(kind,gr,it,ot):
    lab=[]
    for g in gr[1:]:
        if kind!='unif':lab.append(('d',it,0,g))
        if kind!='non':lab.append(('d',it,1,g))
    d=len(lab);lab+=[('c',j,k) for j in range(12) for k in range(2,K)]+[('r',j,k) for j in range(12) for k in range(2)]
    for g in gr[1:]:
        if kind=='non':lab.append(('d',it,1,g))
        lab+=[('s',ot,k,g) for k in ([1] if kind=='unif' else [0,1])]+[('m',g),('v',g)]
    B={}
    for g in gr:
        X=np.zeros((N,len(lab)),int)
        for i,l in enumerate(lab):
            if l[0] in 'cr':X[l[1]*K+l[2],i]=1
            elif l[0] in 'ds' and l[3]==g:X[l[1]*K+l[2],i]=1
            elif l[0]=='m' and l[1]==g:X[-2,i]=1
            elif l[0]=='v' and l[1]==g:X[-1,i]=1
        B[g]=X
    return d,lab,B
am=lambda X:arb_mat([[arb(int(v)) for v in r] for r in X])
def ldl_pd(M,s):
    n=M.nrows();A=[[M[i,j]-(s if i==j else 0) for j in range(n)] for i in range(n)]
    for k in range(n):
        p=A[k][k]
        if not lo(p)>0:return False
        for i in range(k+1,n):
            f=A[i][k]/p
            for j in range(k+1,i+1):A[i][j]=A[i][j]-f*A[j][k]
    return True
F=[];FA=[]
for it,mu,sd in law(K,L):
    ir,A,B,P=ptable(it,mu,sd);Bt=arb_mat(B).transpose();Aw=[[x*w for x,w in zip(r,Wq)] for r in A];At=arb_mat(Aw)
    lat=[[z/sd for z in Z],[(z*z-1)/sd for z in Z]]
    ratio=[];second=[]
    for j in range(12):
        a,b,g,up=it[j];rr=[[None,None] for _ in range(K)];ss={}
        cols=[]
        for (Lz,Mz,t) in ir[j]:
            V=Lz*Mz;Bq=V*(1-up-g);p1=g*Mz+(1-up)*Lz;p0=(1-g)*Mz+up*Lz
            de=[Bq*t,-a*Bq,Mz,-Lz][:K];e=[t,-a];dd={}
            for m in range(2):
                for l in range(m,K):
                    dd[m,l]=Bq*((Mz-Lz)*e[m]*e[l]-(1 if m!=l else 0)) if l<2 else -V*e[m]
            cols.append((de,dd,-1/p0,1/p1))
        for k in range(K):ratio.append([[c[0][k]*c[2] for c in cols],[c[0][k]*c[3] for c in cols]])
        second.append({ml:[[c[1][ml]*c[2] for c in cols],[c[1][ml]*c[3] for c in cols]] for ml in cols[0][1]})
    bit=lambda j,y:(y>>(5-j%6))&1
    D=[]
    for k in range(12*K):
        j=k//K
        if j<6:X=arb_mat([[x*r for x,r in zip(Aw[y],ratio[k][bit(j,y)])] for y in range(64)])*Bt
        else:X=At*arb_mat([[x*r for x,r in zip(B[y],ratio[k][bit(j,y)])] for y in range(64)]).transpose()
        D.append([x+R1 for x in X.entries()])
    for m in range(2):
        D.append([x+R1 for x in (arb_mat([[x*l for x,l in zip(r,lat[m])] for r in Aw])*Bt).entries()])
    S=arb_mat([[x/p for x,p in zip(r,P)] for r in D]);DM=arb_mat(D)
    F.append(S*DM.transpose())
    ab=[(1<<9),(1<<5)];cells=[y for y in range(4096) if not y&(ab[0]|ab[1])];mg=lambda v:[v[y]+v[y|ab[0]]+v[y|ab[1]]+v[y|ab[0]|ab[1]] for y in cells]
    pa=mg(P);cols=[k for k in range(N) if k//K not in(2,6) or k>=12*K];DA=[mg(D[k]) for k in cols]
    FA.append(arb_mat([[x/q_ for x,q_ in zip(r,pa)] for r in DA])*arb_mat(DA).transpose())
out={'K':K,'L':L,'cert':{},'tabcpu':time.process_time()-t0}
mats={}
for scope,gr in (('123',(0,1,2)),('12',(0,1)),('13',(0,2)),('23',(1,2))):
    for kind in ('omni','unif3','unif7'):
        it,ot=(2,6) if kind!='unif7' else (6,2)
        if kind=='unif7' and False:continue
        d,lab,B=chart(kind[:4],gr,it,ot)
        M=None
        for g in gr:
            b=am(B[g]);X=b.transpose()*F[g]*b;M=X if M is None else M+X
        M=M*(arb(1)/len(gr))
        mid=np.array([[float(M[i,j].mid()) for j in range(M.ncols())] for i in range(M.nrows())]);mid=(mid+mid.T)/2
        ev=np.linalg.eigvalsh(mid);s=arb(float(ev[0])*.999);ok=ldl_pd(M,s)
        tr=hi(M.trace());rad=max(float(x.rad()) for x in M.entries())
        dn=np.linalg.inv(mid)[:d,:d]
        out['cert'][scope+kind]=dict(n=len(lab),d=d,ok=bool(ok),lam=float(s),cond=tr/float(s),rad=rad,schur=float(1/np.linalg.eigvalsh(dn)[-1]))
        mats[scope+kind]=mid
        if scope=='123' and kind=='omni':big=(d,lab,B,M)

na=10*K
for scope,gr in (('123',(0,1,2)),('12',(0,1)),('13',(0,2)),('23',(1,2))):
    n=na+2*(len(gr)-1);M=[[arb(0)]*n for _ in range(n)]
    for r,g in enumerate(gr):
        ix=list(range(na))+([] if r==0 else [na+2*(r-1),na+2*r-1]);nat=list(range(na))+([] if r==0 else [na,na+1])
        for i,ni in zip(ix,nat):
            for j,nj in zip(ix,nat):M[i][j]=M[i][j]+FA[g][ni,nj]/len(gr)
    M=arb_mat(M);mid=np.array([[float(M[i,j].mid()) for j in range(n)] for i in range(n)]);l=float(np.linalg.eigvalsh((mid+mid.T)/2)[0]);s_=arb(l*.999)
    out['cert']['A'+scope]=dict(n=n,ok=bool(ldl_pd(M,s_)),lam=float(s_),cond=hi(M.trace())/float(s_))
for t in ('H1','A'):
    c=[v for k,v in out['cert'].items() if (k[0]=='A')==(t=='A')];print(K,L,t,'certified',all(v['ok'] for v in c),'ranks',sorted({v['n'] for v in c}),'min lam %.3g'%min(v['lam'] for v in c),'max cond %.3g'%max(v['cond'] for v in c),'cpu',round(time.process_time()-t0,1),flush=True)
