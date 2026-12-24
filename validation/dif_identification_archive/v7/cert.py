# Truth-independent ingredients at a pilot point q: exact 1- and 2-item bias kernels, second fundamental form in psi,
# local (asymptotic) certificate, envelope bounds, moment quantities for finite-sample CLT/covariance. Deterministic.
import numpy as np,json,sys
from scipy.stats import chi2,ncx2
from geo import *
K=4;nA=400;nB=600;A=3*nA;b=3*nB
def irf(a,bb,g,u,th):
    r=th-bb;L=1/(1+np.exp(-a*r));F=1-L;v=L*F;d2=v*(F-L)
    P=g+(u-g)*L;d=[(u-g)*v*r,-(u-g)*v*a,F,L]
    H=np.zeros((4,4,len(th)));H[0,0]=(u-g)*r*r*d2;H[0,1]=H[1,0]=(u-g)*(-a*r*d2-v);H[1,1]=(u-g)*a*a*d2
    H[0,2]=H[2,0]=-v*r;H[0,3]=H[3,0]=v*r;H[1,2]=H[2,1]=a*v;H[1,3]=H[3,1]=-a*v
    return P,np.array(d),H
def analyse(par,tag):
    co,out=jac(par,K,'H1');F=sum((M/P)@M.T for P,M in out)/3;Fe=F[4:,4:];W=np.linalg.solve(Fe,F[4:,:4])
    psi=[(M[:4]-W.T@M[4:])/P for P,M in out];J=sum((p*P)@p.T for p,(P,M) in zip(psi,out))/3
    E,V=np.linalg.eigh(J);Jm=V@np.diag(E**-.5)@V.T;pw=[Jm@p for p in psi]
    m2=sum(((np.linalg.norm(p,axis=0)**2)*P).sum() for p,(P,M) in zip(pw,out))/3
    m3=sum(((np.linalg.norm(p,axis=0)**3)*P).sum() for p,(P,M) in zip(pw,out))/3
    Lmax=max(np.linalg.norm(p,axis=0).max() for p in pw)
    npg=12*K+2;Hc=np.zeros((4,len(co)-4,len(co)-4));G1n={};G2n=0.
    for gi,(P,M) in enumerate(out):
        th=MU[gi]+SD[gi]*z;s=SD[gi];f=[];D=[];HH=[]
        for j in range(12):
            Pj,dj,Hj=irf(*par[gi][j],th);f.append((1-Pj,Pj));D.append(dj);HH.append(Hj)
        def tab(js,sub):
            T=np.ones((1,len(z)))
            for i in js:
                f0,f1=(-np.ones_like(z),np.ones_like(z)) if i in sub else f[i]
                T=np.vstack([T*f0,T*f1])
            return T
        ps=pw[gi].reshape(4,64,64)
        def kern(sub):
            H1,H2=tab(range(6),sub),tab(range(6,12),sub)
            return np.stack([np.sum((H1.T@ps[c])*H2.T,axis=1) for c in range(4)])*w/3   # (4,nodes) incl. weights, group share
        G0=kern(());G1=[kern((j,)) for j in range(12)]
        Hg=np.zeros((4,npg,npg));ix=lambda j,k:4*j+k
        for j in range(12):
            G1n[j]=G1n.get(j,0)+G1[j]
            for k in range(4):
                for l in range(4):Hg[:,ix(j,k),ix(j,l)]=G1[j]@HH[j][k,l]
            for jj in range(j+1,12):
                G2=kern((j,jj));G2n+=np.sum(np.linalg.norm(G2,axis=0))
                for k in range(4):
                    for l in range(4):Hg[:,ix(j,k),ix(jj,l)]=Hg[:,ix(jj,l),ix(j,k)]=G2@(D[j][k]*D[jj][l])
            for k in range(4):
                Hg[:,ix(j,k),48]=Hg[:,48,ix(j,k)]=G1[j]@(D[j][k]*z/s);Hg[:,ix(j,k),49]=Hg[:,49,ix(j,k)]=G1[j]@(D[j][k]*(z*z-1)/s)
        Hg[:,48,48]=G0@((z*z-1)/s**2);Hg[:,48,49]=Hg[:,49,48]=G0@((z**3-3*z)/s**2);Hg[:,49,49]=G0@((z**4-5*z*z+2)/s**2)
        # chart map (H0 nuisance coords = co[4:]) -> group parameters
        Mg=np.zeros((npg,len(co)-4))
        for c,key in enumerate(co[4:]):
            if key[0]=='c' and not (key[1]==6 and key[2]<2 and gi>0):Mg[ix(key[1],key[2]),c]=1
            elif key[0]=='g' and key[1]==gi:Mg[ix(key[2],key[3]),c]=1
            elif key[0]=='lat' and key[1]==gi:Mg[48+(key[2]=='sd'),c]=1
        if gi==0:Mg[48:,:]=0                                   # reference latent fixed
        Hc+=np.einsum('pa,cpq,qb->cab',Mg,Hg,Mg)
    Ee,Ve=np.linalg.eigh(Fe);Fm=Ve@np.diag(Ee**-.5)@Ve.T
    Bn=[np.linalg.norm(Fm@Hc[c]@Fm,2) for c in range(4)];cc=chi2.ppf(.95,len(co)-4)
    lam_loc=b*(cc/(2*A))**2*sum(x*x for x in Bn)
    top=np.linalg.eigh(Fm@Hc[int(np.argmax(Bn))]@Fm);u=Fm@top[1][:,np.argmax(np.abs(top[0]))]
    lead=sorted(range(len(u)),key=lambda i:-abs(u[i]))[:4]
    anchors=[0,1,3,4,5,7,8,9,10,11]
    env1=sum(np.sum(np.linalg.norm(G1n[j],axis=0)) for j in anchors)
    print(f'[{tag}] J-whitened: E|psi|^2={m2:.3f} E|psi|^3={m3:.2f} max|psi|={Lmax:.3g}')
    print(f'   2nd fundamental form ||F^-1/2 H_c F^-1/2||: {np.round(Bn,1)}; local certificate (chi2_56 ellipsoid, c={cc:.1f}): lambda<={lam_loc:.3g}')
    print(f'   leading curvature direction loads on: {[co[4+i] for i in lead]}')
    print(f'   envelope bounds |Delta|<=1: 1st-order anchors lambda<={b*env1**2:.3g}; 2nd-order (all pairs) lambda<={b*G2n**2:.3g}')
    return psi,J,out
T=truth(K);psi,J,out=analyse(T,'q=law-1 point')
d=json.load(open('kl.json'));pw=[t.copy() for t in T]
for g in range(3):pw[g][10][:3]=d['M11 u=.5']['point'];pw[g][10][3]=.5
analyse(pw,'q=M11 u=.5 wall point')
# data-free falsification witness: admissible far truth (M2 -> a=5,b=1.5,g=.5,u=1), q = law-1 point
t2=[t.copy() for t in T]
for g in range(3):t2[g][1]=[5,1.5,.5,1]
P0=[law(t2[g],g,K) for g in range(3)]
beta=sum(p@P0[g] for g,p in enumerate(psi))/3
S0=sum(((p*P0[g])@p.T-np.outer(p@P0[g],p@P0[g])) for g,p in enumerate(psi))/3
lam=b*beta@np.linalg.solve(S0,beta);Pq=[out[g][0] for g in range(3)]
print('witness: holdout n*KL=%.1f, exact lambda=%.1f, conditional size at alpha=.05: %.3f'%(nB*sum(np.sum(P0[g]*np.log(P0[g]/Pq[g])) for g in range(3)),lam,ncx2.sf(chi2.ppf(.95,4),4,lam)))
