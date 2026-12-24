
import json,sys,numpy as np
D=sys.argv[1]
for f in ('30','31','40','41'):
    o=json.load(open(f'{D}/s4_{f}.json'));c=3 if f[0]=='3' else 4
    for ng in (1000,8000):
        a=c*ng**(2/3);m=ng-a;out=[];dr=[]
        for s,p,l in zip(o['sdU'],o['pmax'],o['l2']):
            t=s*np.log(3*ng)/a;x=np.linspace(0,.3,300001);v=s*s/m/(m-1)+4*x*x*p/m
            ok=(x*x>t)&((x*x-t)**2>=19*v);out.append(float(x[ok][0]/np.sqrt(l)))
        fr=[]
        for s in o['slots']:
            for q,gg in zip(s['drift'],s['gr']):
                de=q/(a*len(s['gr']));t=o['sdU'][gg]*np.log(len(s['gr'])*ng)/a;v=o['sdU'][gg]**2/m/(m-1)+4*de*o['pmax'][gg]/m;fr.append((de/t,v/(v+(t-de)**2)))
        print(f,ng,'G2 radius/||P||',np.round(out,2),'null drift/limit max %.2f'%max(x[0] for x in fr),'Cantelli refusal per group at mean drift max %.4f'%max(x[1] for x in fr))
