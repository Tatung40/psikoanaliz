import csv,json,hashlib,base64,zlib
from pathlib import Path
from fractions import Fraction as F
def get(p):
 return {(r['key'],int(r['jet'])):(F(float(r['lo'])),F(float(r['hi']))) for r in csv.DictReader(open(p))}
def sub(a,b):return a[0]-b[1],a[1]-b[0]
def mag(a):return max(abs(a[0]),abs(a[1]))
def width(a):return a[1]-a[0]
def report():
 a,b=[get(k+'_m1.csv') for k in ['python','r']]
 assert len(a)==len(b)==1946 and a.keys()==b.keys()
 assert all(x[0]<=x[1] for x in [*a.values(),*b.values()])
 r={'overlap':sum(max(a[k][0],b[k][0])<=min(a[k][1],b[k][1]) for k in a)}
 for src,u in [('python',a),('R',b)]:
  r[src]={'anchors':[u['anchors',i][0]<=t<=u['anchors',i][1] for i,t in enumerate([1,F(1,2)])],
    'max_continuous_widths':[float(max(width(v) for (k,i),v in u.items() if i==j and k.split('_')[1:2]==['0'])) for j in range(6)]}
  for q in [61,201]:
   vals=[]
   for g in range(3):
    for f in range(6):
     for p in range(3):
      def diff(t,j):return sub(u[f'{g}_{q}_{t}_{f}_{p}',j],u[f'{g}_0_{t}_{f}_{p}',j])
      v=diff(0,0);s=diff(0,4);h=diff(0,5);inc=sub(diff(1,3),diff(0,3))
      vals.append([mag(v),mag(s),mag(h),1024*mag(inc), int(v[0]>0 or v[1]<0),int(1024*mag(inc)<=32*mag(s)+mag(h)/2+F(40500,192))])
   r[src][q]=[float(max(t)) if i<4 else int(sum(t)) for i,t in enumerate(zip(*vals))]
 return r
if __name__=='__main__':print(json.dumps(report()))
