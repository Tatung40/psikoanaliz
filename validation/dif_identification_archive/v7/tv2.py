import numpy as np
from geo import *
exec(open('tv.py').read().split("anch=[0,1,3,4,5,7,8,9,10,11]")[0].split("T=truth(K);psi")[0])
T=truth(K);psi,out,G0,G1,G2=kernels(T);b=1800;anch=[0,1,3,4,5,7,8,9,10,11]
th=np.concatenate([MU[g]+SD[g]*z for g in range(3)]);o=np.argsort(th,kind='stable')
merge=lambda Gs:np.hstack(Gs)[:,o]
sup1={};L1={}
for j in anch:
    G=merge([G1[(g,j)] for g in range(3)]);assert abs(G.sum(axis=1)).max()<1e-12
    sup1[j]=np.linalg.norm(np.cumsum(G,axis=1),axis=0).max();L1[j]=np.linalg.norm(G,axis=0).sum()
print('corrected single-anchor TV certificate lambda<=',' '.join(f'M{j+1}:{b*(2*sup1[j])**2:.2f}' for j in anch))
print('corrected |Delta|<=1 kernel bound lambda<=',' '.join(f'M{j+1}:{b*L1[j]**2:.1f}' for j in anch))
print('all ten anchors first-order: TV %.0f, |Delta|<=1 %.0f'%(b*(2*sum(sup1.values()))**2,b*sum(L1.values())**2))
tot=0;mx=0
for j in anch:
    for k in anch:
        if k<=j:continue
        G=merge([G2[(g,j,k)] for g in range(3)]);Gam=np.cumsum(G,axis=1)
        t=.25*np.linalg.norm(Gam[:,-1])+4*np.linalg.norm(Gam,axis=0).max();tot+=t;mx=max(mx,t)
print('pair TV bound: max pair lambda<=%.1f, all 45 pairs lambda<=%.3g'%(b*mx**2,b*tot**2))
