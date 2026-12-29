"""New data for classical equating: 183 results of the module, written for classical.R. Usage: classical.py FOLDER"""
import numpy as np, json, sys
from core import equating_ctt as T
from ui import equating_view as V
rng=np.random.default_rng(11); out={}
def samp(n,K,mu,sd): return np.clip(np.round(rng.normal(mu,sd,n)),0,K).astype(int)
cases={}
for name,(Kx,Ky,Kv) in dict(equal=(20,20,8),unequal=(20,30,8),long=(40,25,12)).items():
    N=400; tp=rng.normal(.2,1,N); tq=rng.normal(-.1,1,N+150)
    f=lambda t,K,s: np.clip(np.round(K*(1/(1+np.exp(-(t*.9))))+rng.normal(0,s,len(t))),0,K).astype(int)
    x,v,y,u=f(tp,Kx,1.6),f(tp,Kv,.8),f(tq,Ky,2),f(tq,Kv,.8)
    v,u=np.clip(v,1,Kv-1),np.clip(u,1,Kv-1)          # same anchor support in both groups
    cases[name]=dict(K=[Kx,Ky,Kv],x=x.tolist(),v=v.tolist(),y=y.tolist(),u=u.tolist())
json.dump(cases,open(sys.argv[1]+'/data.json','w'))
for name,c in cases.items():
    Kx,Ky,Kv=c['K']; tx,ty=T.bifreq(c['x'],c['v'],Kx,Kv),T.bifreq(c['y'],c['u'],Ky,Kv)
    for typ in T.TYPES:
        out[f'{name}|eg|{typ}']=T.equate_groups(tx.sum(1),ty.sum(1),typ)['yx'].tolist()
        for m in T.NEAT_SUPPORT[typ]:
            for w in (None,1.,.5):
                for internal in ((True,False) if m=='levine' else (True,)):
                    out[f'{name}|neat|{typ}|{m}|{w}|{internal}']=(V.neat_mean(tx,ty,m,w,internal) if typ=="mean" else T.neat(tx,ty,typ,m,w1=w,internal=internal))['yx'].tolist()
json.dump(out,open(sys.argv[1]+'/module.json','w')); print(len(out))
