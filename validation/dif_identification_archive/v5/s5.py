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

from scipy.stats import chi2,ncx2
full={x[1]:j for j,x in enumerate(slots) if x[0]=='omni' and x[2]==2};cm=3 if K==3 else 4;res=[]
for (kind,gr,it),(d,lab,Bs,I,E,T,Nh,Wp),ps in zip(slots,info,pos):
    wt=1/len(gr);Bf=info[full[gr]][2];If=info[full[gr]][3];Nf=isq(If);A=Am=0;Cs=Cp=0;raw=0
    for g in gr:
        o=ps[g];B=Bf[g]@Nf;Bn=Bs[g][:,d:]@Nh;psi=S[g]@np.array(rows[g][o:o+d]).T;st=S[g]@Bn;k=K1[g][:,o:o+d]@B;P=Ps[g]
        A=A+wt*np.matmul(np.matmul(B.T,A3[g][o:o+d]),B);Am=Am+wt*np.matmul(np.matmul(Bn.T,A3[g][o:o+d]),B)
        m1=np.tensordot(P,k,1);raw+=wt*(np.tensordot(P,k*k,1)-m1**2).sum()
        Cs=Cs+wt*np.stack([(k[:,i]*P[:,None]).T@st for i in range(d)]);Cp=Cp+wt*np.stack([(k[:,i]*P[:,None]).T@psi for i in range(d)])
    kap=(raw-(Cs**2).sum()-(Cp**2).sum()+(Am**2).sum())/d;tr=np.einsum('dii->d',A);S2=(tr**2).sum()+2*(A**2).sum()
    for ng in (1000,8000):
        G=len(gr);a=cm*G*ng**(2/3);b=G*ng-a;cr=chi2.isf(.05,d);res.append((ng,kind,G,it,(b/G/ng)/(1+kap/a),ncx2.sf(cr,d,b*S2/(4*a*a)/(1+kap/a)),kap,S2))
rg=lambda x:'%.3g-%.3g'%(min(x),max(x))
print('##',K,Lw,'one H1 fit per scope:',{ng:('eff',rg([r[4] for r in res if r[0]==ng]),'size',rg([r[5] for r in res if r[0]==ng])) for ng in (1000,8000)},'uniform only size',rg([r[5] for r in res if r[0]==1000 and r[1]=='unif']))
def app(r,v):   # Kronecker kernel rho^Hamming
    v=v.reshape([2]*12)
    for ax in range(12):v=v+(r-0)*np.flip(v,ax)
    return v.ravel()
def lawp(g,mix=((1.,0.,1.),),db=()):
    it,mu,sd=geo[g];it=it.copy()
    for j,x in db:it[j,1]+=x
    return sum(q*scores(it,mu+sd*m,sd*s)[0] for q,m,s in mix)
mx=lambda m,q=.3:((q,m,np.sqrt(1-q*m*m/(1-q))),(1-q,-q*m/(1-q),np.sqrt(1-q*m*m/(1-q))))
alts={'latent skew .33 (g3)':{2:lawp(2,mx(1.1))-Ps[2]},'latent skew .67 (g3)':{2:lawp(2,mx(1.4))-Ps[2]},'anchor M5 b+.3 (g3)':{2:lawp(2,db=((4,.3),))-Ps[2]},'DIF M3 b+.6 (g3)':{2:lawp(2,db=((2,.6),))-Ps[2]}}
gr=(0,1,2);d,lab,Bs,I,E,T,Nh,Wp=info[0]
def resid(dl,cols):
    X=[S[g]@Bs[g][:,cols] for g in gr];II=sum((x*Ps[g][:,None]).T@x for g,x in zip(gr,X))/3;s=sum(X[g].T@v for g,v in dl.items())/3
    return [dl.get(g,0)-Ps[g]*(X[g]@np.linalg.solve(II,s)) for g in gr]
allc=np.arange(len(lab));nul=allc[d:]
for ng in (1000,8000):
    ag=cm*ng**(2/3);m=ng-ag;b=3*m;lines=[]
    for r in (0.,.2,.4,.6,.8):
        lim=[];dr=[]
        for g in gr:
            P=Ps[g];kp=app(r,P);V=P@app(r*r,P)-2*P@kp**2+(P@kp)**2;lim.append(np.log(3*ng)*np.sqrt(2*V)/ag)
            Df=(S[g]*P[:,None])@Bs[g]@isq(I);dr.append(sum(x@app(r,x) for x in Df.T)/(3*ag)/lim[-1])
        o={}
        for nm,dl in alts.items():
            rs=resid(dl,nul if 'DIF' in nm else allc);z=[]
            for g in gr:
                kr=app(r,rs[g]);sig=rs[g]@kr;P=Ps[g];kp=app(r,P);V=P@app(r*r,P)-2*P@kp**2+(P@kp)**2
                z.append((sig/lim[g],(sig-lim[g])/np.sqrt(2*V/m**2+4*(P@kr**2-(P@kr)**2)/m)))
            o[nm]=tuple(round(max(x[i] for x in z),2) for i in (0,1))
        lines.append((r,'drift/limit %.2f'%max(dr),o))
    lk={nm:round(float(b*(sum(T@Bs[g].T@(S[g].T@v) for g,v in dl.items())**2).sum()/9),2) for nm,dl in alts.items()}
    lk={nm:(v,round(float(ncx2.sf(chi2.isf(.05,d),d,max(v,1e-9))),2)) for nm,v in lk.items()}
    print('  n_g',ng,'M3 omnibus noncentrality, rejection:',lk)
    for l in lines:print('    rho',*l)
print('cpu',round(time.process_time()-t0,1))
