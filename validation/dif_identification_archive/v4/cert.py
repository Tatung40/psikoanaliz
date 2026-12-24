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
F=[];keep=[]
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
    F.append(S*DM.transpose());keep.append((A,B,Aw,ratio,second,lat,sd,P,S,DM,bit))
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
np.savez(f'{sys.argv[1]}/I{K}{L}.npz',**mats)
c=out['cert'];print(K,L,'all PD',all(v['ok'] for v in c.values()),'dims',sorted({v['n'] for v in c.values()}),'min lam %.3g'%min(v['lam'] for v in c.values()),'max cond %.3g'%max(v['cond'] for v in c.values()),'max rad %.2g'%max(v['rad'] for v in c.values()),'cpu',round(time.process_time()-t0,1),flush=True)
# ---- certified second-order quantities, joint omnibus M3
d,lab,B,M=big;n=len(lab);sub=lambda M,a,b:arb_mat([[M[i,j] for j in b] for i in a])
de=range(d);nu=range(d,n);Inn=sub(M,nu,nu);Ii=Inn.inv();W=sub(M,de,nu)*Ii;J=sub(M,de,de)-W*sub(M,nu,de);Ji=J.inv()
Qs=[None]*d;T3=[None]*d;hf=arb(1)/3;nz=len(Z)
for g,(A,Bh,Aw,ratio,second,lat,sd,P,S,DM,bit) in enumerate(keep):
    b=am(B[g]);bn=sub(b,range(N),nu);Tn=sub(b,range(N),de).transpose()-W*bn.transpose();PS=Tn*S
    lat2=[[(z*z-1)/sd**2 for z in Z],[z*(z*z-3)/sd**2 for z in Z],[(z**4-5*z*z+2)/sd**2 for z in Z]]
    flat=lambda k:[ratio[k][bit(k//K,y)][i] for y in range(64) for i in range(nz)]
    RA=[flat(k) for k in range(12*K)]
    RAt=[arb_mat(RA[:6*K]).transpose(),arb_mat(RA[6*K:]).transpose()];hv=[A,Bh]
    BR=arb_mat([[Bh[y][i]*ratio[k][bit(k//K,y)][i]*Wq[i] for y in range(64) for i in range(nz)] for k in range(6*K,12*K)]).transpose()
    ARt=[arb_mat([[A[y][i]*ratio[k][bit(k//K,y)][i] for i in range(nz)] for y in range(64)]) for k in range(6*K)]
    LT=arb_mat([[l[i] for y in range(64) for i in range(nz)] for l in lat]).transpose()
    for i in range(d):
        psi=[PS[i,y] for y in range(4096)];Psi=arb_mat(64,64,psi);PsiT=Psi.transpose()
        Q=[[arb(0)]*N for _ in range(N)];base=[]
        E=[(Psi*arb_mat(Bh)).entries(),(PsiT*arb_mat(A)).entries()]
        for h in range(2):
            v=[hv[h][y][z]*E[h][y*nz+z]*Wq[z] for y in range(64) for z in range(nz)];base.append(v)
            X=arb_mat([[x*r for x,r in zip(v,RA[k])] for k in range(6*K*h,6*K*(h+1))]);G=X*RAt[h];G2=X*LT
            for k in range(6*K):
                for l in range(6*K):
                    if k//K!=l//K:Q[k+6*K*h][l+6*K*h]=G[k,l]
                for m in range(2):Q[k+6*K*h][12*K+m]=Q[12*K+m][k+6*K*h]=G2[k,m]
            for j in range(6*h,6*h+6):
                for (m,l),tb in second[j].items():
                    x=sum((v[y*nz+z]*tb[bit(j,y)][z] for y in range(64) for z in range(nz)),arb(0))
                    Q[j*K+m][j*K+l]=Q[j*K+l][j*K+m]=x
        for m,l,t in ((0,0,0),(0,1,1),(1,1,2)):
            x=sum((base[0][y*nz+z]*lat2[t][z] for y in range(64) for z in range(nz)),arb(0));Q[12*K+m][12*K+l]=Q[12*K+l][12*K+m]=x
        X=arb_mat([(PsiT*AR).entries() for AR in ARt])*BR
        for k in range(6*K):
            for l in range(6*K):Q[k][6*K+l]=Q[6*K+l][k]=X[k,l]
        e=arb(0,hi(sum((abs(x) for x in psi),arb(0)))*R2)
        Q=arb_mat([[x+e for x in r] for r in Q])
        U=arb_mat([[S[k,y]*psi[y] for y in range(4096)] for k in range(N)])*DM.transpose()
        a_=bn.transpose()*Q*bn*hf;t_=bn.transpose()*U*bn*hf
        Qs[i]=a_ if Qs[i] is None else Qs[i]+a_;T3[i]=t_ if T3[i] is None else T3[i]+t_
IQ=[Ii*x for x in Qs];IT=[Ii*x for x in T3];tr=[x.trace() for x in IQ]
fro=lambda X,Y:sum((X[a,b_]*Y[b_,a] for a in range(X.nrows()) for b_ in range(X.ncols())),arb(0))
C=[[fro(IQ[i],IQ[j]) for j in range(d)] for i in range(d)];Sh=[[(fro(IQ[i],IT[j])+fro(IQ[j],IT[i]))/2 for j in range(d)] for i in range(d)]
tt=lambda X:sum((Ji[i,j]*X[i][j] for i in range(d) for j in range(d)),arb(0))
S2=tt([[tr[i]*tr[j]+2*C[i][j] for j in range(d)] for i in range(d)])
sym=max(hi(abs(x[a,b_]-x[b_,a])) for x in Qs for a in range(n-d) for b_ in range(a))
out['second']={k:[lo(v),hi(v)] for k,v in dict(S2=S2,trC=tt(C),trS=tt(Sh),bias=tt([[tr[i]*tr[j] for j in range(d)] for i in range(d)])).items()}
out['Cmid']=[[float(x.mid()) for x in r] for r in C];out['Smid']=[[float(x.mid()) for x in r] for r in Sh];out['Jmid']=[[float(J[i,j].mid()) for j in range(d)] for i in range(d)]
out['orth']=max(hi(abs(x)) for x in [ (sub(M,de,nu)-W*Inn)[i,j] for i in range(d) for j in range(n-d)])
out['cpu']=time.process_time()-t0;json.dump(out,open(f'{sys.argv[1]}/cert{K}{L}.json','w'))
print(K,L,'second',out['second'],'asym',sym,'cpu',round(out['cpu'],1))
