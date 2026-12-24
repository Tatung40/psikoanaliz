import numpy as np, json, sys, time
D=sys.argv[1];K=int(sys.argv[2]);Lw=int(sys.argv[3]);t0=time.process_time()
Asl=(.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95);Bdf=(-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)
g_=np.full(12,.12);u_=np.full(12,.92 if K==4 else 1.)
if Lw:g_[[0,2,6]]=0
if Lw and K==4:u_[[1,2,7]]=1
geo=[(np.c_[Asl,Bdf,g_,u_],m,s) for m,s in ((0.,1.),(-.5,1.2),(.5,.9))]
z=np.arange(-36,37)/4;w=np.exp(-z*z/2)/np.sqrt(2*np.pi)/4
Y=((np.arange(4096)[:,None]>>np.arange(11,-1,-1))&1).astype(float);N=12*K+2
src=open(D+'/../screen3.py').read()
exec(src[src.index("def arrays"):src.index("def prob")]);exec(src[src.index("def isq"):src.index("info=[]")])
fd=open(D+'/../fd.py').read();exec(fd[fd.index("def scores"):fd.index("def psi_at")])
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
        X=np.zeros((N,len(lab)))
        for i,l in enumerate(lab):
            if l[0] in 'cr' or (l[0] in 'ds' and l[3]==g):X[l[1]*K+l[2],i]=1
            elif l[0]=='m' and l[1]==g:X[-2,i]=1
            elif l[0]=='v' and l[1]==g:X[-1,i]=1
        B[g]=X
    return d,lab,B
slots=[(k,gr,it) for gr in ((0,1,2),(0,1),(0,2),(1,2)) for k in ('omni','unif','non') for it in (2,6)]
AR=[arrays(*g) for g in geo];Ps=[a[0].sum(1) for a in AR]
S=[np.concatenate([np.einsum('pn,pnk->pk',a[0][c]/P[c][:,None],a[1][c]) for c in np.array_split(np.arange(4096),16)]) for a,P in zip(AR,Ps)]
Fg=[(s.T*p)@s for s,p in zip(S,Ps)]
info=[];rows={0:[],1:[],2:[]};pos=[]
for kind,gr,it in slots:
    d,lab,Bs=chart(kind,gr,it,8-it);wt=1/len(gr);I=sum(wt*Bs[g].T@Fg[g]@Bs[g] for g in gr)
    Wp=np.linalg.solve(I[d:,d:],I[d:,:d]).T;E=I[:d,:d]-Wp@I[d:,:d];h=isq(E);T=np.c_[h,-h@Wp]
    info.append((d,lab,Bs,I,E,T,isq(I[d:,d:]),Wp));pos.append({g:len(rows[g]) for g in gr})
    for g in gr:rows[g]+=list(T@Bs[g].T)
A3={};K1={}
for g,(W,R,C) in enumerate(AR):
    TB=np.array(rows[g]);m=len(TB);psi=S[g]@TB.T;tens=np.zeros((m,N,N));per=np.zeros((4096,m,N))
    for ch in np.array_split(np.arange(4096),32):
        r=R[ch];wc=W[ch];om=wc/Ps[g][ch][:,None];rt=(r@TB.T)*om[:,:,None]
        per[ch]=np.matmul(rt.transpose(0,2,1),r)
        rr=np.matmul((r*wc[:,:,None]).transpose(0,2,1),r);tens+=np.tensordot(psi[ch].T,rr,1)
    for i,j,q in C:
        s=(W*q).sum(1);tens[:,i,j]+=psi.T@s;per[:,:,j]+=np.outer(s/Ps[g],TB[:,i])
    A3[g]=tens;K1[g]=psi[:,:,None]*S[g][:,None,:]-per
sdU=[float(np.sqrt(2*((P**2).sum()-2*(P**3).sum()+(P**2).sum()**2))) for P in Ps]
out=dict(sdU=sdU,l2=[float((P**2).sum()) for P in Ps],pmax=[float(P.max()) for P in Ps],slots=[])
for (kind,gr,it),(d,lab,Bs,I,E,T,Nh,Wp),ps in zip(slots,info,pos):
    wt=1/len(gr);A=0;Cs=0;Cp=0;raw=0;T3=0;G2=[];U2=[]
    dire=np.array([1. for l in lab[:d]]) if kind!='omni' else np.array([float(l[2]==1) for l in lab[:d]])
    for g in gr:
        o=ps[g];B=Bs[g][:,d:]@Nh;psi=S[g]@np.array(rows[g][o:o+d]).T;st=S[g]@B;k=K1[g][:,o:o+d]@B;P=Ps[g]
        A=A+wt*np.matmul(np.matmul(B.T,A3[g][o:o+d]),B);m1=np.tensordot(P,k,1);raw+=wt*(np.tensordot(P,k*k,1)-m1**2).sum()
        Cs=Cs+wt*np.stack([(k[:,i]*P[:,None]).T@st for i in range(d)]);Cp=Cp+wt*np.stack([(k[:,i]*P[:,None]).T@psi for i in range(d)])
        T3=T3+wt*np.stack([(st*(P*psi[:,i])[:,None]).T@st for i in range(d)])
        G2.append(float(((st*P[:,None])**2).sum()));dev=(S[g]@(Bs[g][:,:d]-Bs[g][:,d:]@Wp.T)@dire)*P;U2.append(float((dev**2).sum()))
    kt=raw-(Cs**2).sum()-(Cp**2).sum()+(A**2).sum();tr=np.einsum('dii->d',A);C=np.einsum('iab,jab->ij',A,A);Sh=np.einsum('iab,jab->ij',A,T3);Sh=(Sh+Sh.T)/2
    out['slots'].append(dict(kind=kind,gr=gr,it=it,d=d,nu=len(lab)-d,kap=float(kt/d),S2=float((tr**2).sum()+2*np.trace(C)),t2=float((tr**2).sum()),trC=float(np.trace(C)),trS=float(np.trace(Sh)),
      cross5=[float(x) for x in np.linalg.eigvalsh(C*(3-1.5+.625*(.2+.8*.5625))-Sh)],Cmax=float(np.linalg.eigvalsh(C)[-1]),unit=float(dire@E@dire),drift=G2,dev=U2,
      weak=float(np.sqrt(np.diag(np.linalg.inv(I[d:,d:]))[:12*(K-2)].max()))))
    if (kind,len(gr),it)==('omni',3,2):keepA=A
# finite displacements: exact holdout noncentrality against the quadratic prediction
d,lab,Bs,I,E,T,Nh,Wp=info[0];gr=(0,1,2)
lo=np.tile([.1,-6,0,0][:K],12);up=np.tile([5,6,.5,.5][:K],12)
base=np.concatenate([np.r_[x[:4]][:K] if K==3 else np.r_[x[:3],1-x[3]] for x in geo[0][0]])
def m_exact(h):
    o=[];It=0
    for g in gr:
        v=Bs[g]@np.r_[np.zeros(d),h];it,mu,sd=geo[g];q=v[:-2].reshape(12,K);it=it.copy();it[:,:3]+=q[:,:3]
        if K==4:it[:,3]-=q[:,3]
        p,s=scores(it,mu+v[-2],sd+v[-1]);o.append(s);It=It+Bs[g].T@((s.T*p)@s)@Bs[g]/3
    W=np.linalg.solve(It[d:,d:],It[d:,:d]).T;m=0;V=0
    for g,s in zip(gr,o):
        e=s@(np.c_[np.eye(d),-W]@Bs[g].T).T;mg=Ps[g]@e;m=m+mg/3;V=V+((e.T*Ps[g])@e-np.outer(mg,mg))/3
    return float(m@np.linalg.solve(V,m))
ev,Q=np.linalg.eigh(I[d:,d:]);res=[]
rng=[(lab[d+i],i) for i in range(len(lab)-d)]
for a,b in ((900,2100),(2400,3000)):
    for k in range(6):
        for sg in (1,-1):
            h=sg*Q[:,k]/np.sqrt(ev[k]*a)
            for l,i in rng:
                if l[0] in 'cr':jj=l[1]*K+l[2];h[i]=np.clip(base[jj]+h[i],lo[jj],up[jj])-base[jj]
            hw=np.linalg.solve(Nh,h);q=b/4*float((np.einsum('dab,a,b->d',keepA,hw,hw)**2).sum());res.append((a,b,k,sg,b*m_exact(h),q,float(hw@hw*a)))
out['disp']=res;json.dump(out,open(f'{D}/s4_{K}{Lw}.json','w'));print(K,Lw,'cpu',round(time.process_time()-t0,1))
