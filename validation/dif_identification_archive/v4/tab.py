import json,sys,numpy as np
from scipy.stats import chi2,ncx2
D=sys.argv[1];rng=lambda x:'%.3g–%.3g'%(min(x),max(x))
allr={}
for f in ('30','31','40','41'):
    o=json.load(open(f'{D}/s4_{f}.json'));c=json.load(open(f'{D}/cert{f}.json'));s0=o['slots'][0]
    print('##',f,'float vs certified S2',s0['S2'],c['second']['S2'],'trC',s0['trC'],c['second']['trC'],'trS',s0['trS'],c['second']['trS'],'orth',c['orth'],'l2',np.round(o['l2'],4),'pmax',np.round(o['pmax'],3))
    for s in o['slots']:
        d,k,S=s['d'],s['kap'],s['S2'];G=len(s['gr']);cr=chi2.isf(.05,d);r=dict(slot=(f,s['kind'],G,s['it']))
        for ng in (1000,8000):
            n=G*ng;base=G*ng**(2/3);ast=np.sqrt(k*(k+n))-k
            lam=[x for x in np.linspace(0,1,2001) if ncx2.sf(cr,d,x)<=.06][-1];alam=(-S+np.sqrt(S*S+16*lam*S*n))/(8*lam)
            eff=lambda a:(n-a)/n/(1+k/a);sz=lambda a:ncx2.sf(cr,d,(n-a)*S/(4*a*a)/(1+k/a))
            a=.8*n;v=1+k/a;L=n*S/(4*a*a);cx=np.mean(s['cross5'])
            r[ng]=dict(eff=[eff(base),eff(3*base),eff(4*base),eff(ast),1/(1+(k+cx)/a)],size=[sz(base),sz(3*base),sz(4*base),sz(ast)],ast=ast/n,alam=alam/n,
              cf=[ncx2.sf(cr/(1+cx/a/v),d,L/v),ncx2.sf(cr*(1+s['trC']/d/a/v)/(1+cx/a/v),d,L/v)],cxrel=cx/(s['trC']/d),
              drift=max(q/(3*base)/(o['sdU'][g]/(ng-base/G*3)*np.sqrt(2*np.log(n))) for q,g in zip(s['drift'],s['gr'])),
              pow5=[ncx2.sf(cr,d,.25*n*s['unit']*e) for e in (1,eff(3*base),1/(1+(k+cx)/a))],maxc=s['cross5'][-1]/a,minc=s['cross5'][0]/a)
        allr[r['slot']]=r
    print('  weak asym SE*sqrt(n)',rng([s['weak'] for s in o['slots']]))
    for q in (0,1):
        z=[x for x in o['disp'] if x[0]==(900,2400)[q]];print('  disp a',z[0][0],'dir: exact/quad',[(x[2],x[3],round(x[4],3),round(x[5],3),round(x[6],2)) for x in z])
for m in ('3','4'):
  for ng in (1000,8000):
    R=[r[ng] for k,r in allr.items() if k[0][0]==m]
    print(m,'PL n_g',ng,'| eff 1x,3x,4x,a*,CF',[rng([x['eff'][i] for x in R]) for i in range(5)],'| size 1x,3x,4x,a*',[rng([x['size'][i] for x in R]) for i in range(4)],'| a*/n',rng([x['ast'] for x in R]),'a(.06)/n',rng([x['alam'] for x in R]),'| CF size uncorrected, C-corrected',rng([x['cf'][0] for x in R]),rng([x['cf'][1] for x in R]),'| cross/C',rng([x['cxrel'] for x in R]),'| drift/thr 3x',rng([x['drift'] for x in R]),'| rel eig',min(x['minc'] for x in R),max(x['maxc'] for x in R))
w=max(allr.values(),key=lambda r:r[1000]['size'][1]);print('worst 3x',w['slot'],w[1000]);
for k in (('31','omni',3,2),('41','omni',3,2),('41','non',2,6),('40','non',3,2)):print(k,{a:np.round(b,3).tolist() for a,b in allr[k][1000].items()})
pb={k:json.load(open(f'{D}/pb{k}.json')) for k in (3,4)}
print('null-law max acceptance bound, s=100/400',[(k,s,max(v[1] for q,r in pb[k].items() if f'/{s}/' in q and q[-1] in '01' for v in r.values())) for k in (3,4) for s in (100,400)],'overall',max(v[1] for k in pb for r in pb[k].values() for v in r.values()))
print('family sums worst',max(2*r['joint'][1] for k in pb for r in pb[k].values()),max(2*(r['12'][1]+r['13'][1]+r['23'][1]) for k in pb for r in pb[k].values()))
# holdout gate: certified 95% separation radius from Cantelli, m=n_g-3*n_g^(2/3)
for f in ('31','41'):
    o=json.load(open(f'{D}/s4_{f}.json'))
    for ng in (1000,8000):
        m=ng-3*ng**(2/3);out=[]
        for s,p,l in zip(o['sdU'],o['pmax'],o['l2']):
            t=s/np.sqrt(m*(m-1))*np.sqrt(2*np.log(3*ng));x=np.linspace(0,.2,200001);v=s*s/m/(m-1)+4*x*x*p/m
            ok=(x*x>t)&((x*x-t)**2>=19*v);out.append((round(float(x[ok][0]),4),round(np.sqrt(l),4)))
        print(f,ng,'radius with miss prob<=.05 vs ||P||',out)
