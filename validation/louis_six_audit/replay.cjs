// Replay of the executed Astra Louis-information probe. No fitting or R calls.
// Run from repository root with Node.js: node validation/louis_six_audit/replay.cjs
const fs=require('node:fs'),zlib=require('node:zlib'),crypto=require('node:crypto'),cp=require('node:child_process'),assert=require('node:assert/strict');
const base='ca41df9c52996041b43a52d345e09cf8131868ac';
const paths=['validation/evidence/r_polytomous.json','validation/global_output_batch3/ITEM_COVARIANCE_EVIDENCE.json','validation/global_output_batch3/ITEM_COVARIANCE_PROTOCOL.json','validation/p4_confirm/PROTOCOL.json','core/polytomous_certification.py','core/polytomous_observed_uncertainty.py','validation/global_output_closure/MASTER_INVENTORY.csv'];
for(const p of paths)assert.deepEqual(fs.readFileSync(p),cp.execFileSync('git',['show',base+':'+p],{maxBuffer:8*1024*1024}));
const read=p=>JSON.parse(fs.readFileSync(p,'utf8')), cases=read(paths[0]).cases,ev=read(paths[1]).models,cache={ev};
for(const c of cases.filter(c=>c.model!='PCM')){
const bytes=zlib.inflateSync(Buffer.from(c.data.zlib_base64,'base64'));
assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'),c.data.sha256);
cache['d'+c.model]=bytes.toString().trim().split(/\r?\n/).slice(1).map(l=>l.split(',').map(Number));
assert.equal(cache['d'+c.model].length,300);assert(cache['d'+c.model].every(r=>r.length==8&&r.every(k=>Number.isInteger(k)&&k>=0&&k<=3)));
assert(ev[c.model].passed&&ev[c.model].R.passed_preflight);assert(Object.values(ev[c.model].gates).every(x=>x===true));
assert(ev[c.model].R.Jacobian_max<=1e-8&&ev[c.model].R.center_max<=1e-12);
}
const load=k=>cache[k];let Q;
const calculate=({model:m,R_parameters:P})=>{
let D=load('d'+m),R=load('ev')[m].R,N=m=='NRM',G=m=='GRM',p=N?48:32,L=N?6:4,arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)),z=n=>new Float64Array(n),mat=n=>arr(n,()=>z(n)),I=mat(p),S=z(p),ll=0,sum=a=>a.reduce((x,y)=>x+y,0),ix=(j,k)=>N?24*Math.floor(k/3)+3*j+k%3:k?8+3*j+k-1:j;
let T=arr(101,q=>.12*q-6),W=T.map(t=>Math.exp(-t*t/2)),Z=sum(W);
for(let q=0;q<101;q++){let t=T[q],A=arr(8,j=>{
let a=P.discrimination?.[j],B=P.thresholds?.[j]||P.steps?.[j],F=k=>1/(1+Math.exp(-a*(t-B[k]))),U=arr(4,k=>N?P.slopes[j][k]*t+P.intercepts[j][k]:G?0:a*(k*t-sum(B.slice(0,k)))),V=U.map(Math.exp),prob=arr(4,k=>G?(k?F(k-1):1)-(k==3?0:F(k)):V[k]/sum(V)),g=arr(4,()=>z(L)),H=arr(4,()=>mat(L));
for(let k=0;k<4;k++){
if(G){for(let h of [k-1,k])if(h>=0&&h<3){let f=F(h),b=(h<k?1:-1)*f*(1-f)/prob[k],v=z(L);v[0]=t-B[h];v[h+1]=-a;for(let i=0;i<L;i++){g[k][i]+=b*v[i];for(let l=0;l<L;l++)H[k][i][l]+=b*(1-2*f)*v[i]*v[l]}H[k][0][h+1]-=b;H[k][h+1][0]-=b}}
else if(N){if(k){g[k][k-1]=t;g[k][k+2]=1}}
else {g[k][0]=k*t-sum(B.slice(0,k));for(let h=1;h<=k;h++){g[k][h]=-a;H[k][0][h]=H[k][h][0]=-1}}}
let M=arr(L,i=>sum(prob.map((w,k)=>w*g[k][i])));
if(!G)for(let i=0;i<L;i++)for(let l=0;l<L;l++){let b=sum(prob.map((w,k)=>w*(H[k][i][l]+g[k][i]*g[k][l])))-M[i]*M[l];for(let k=0;k<4;k++)H[k][i][l]-=b}
for(let k=0;k<4;k++)for(let i=0;i<L;i++){if(!G)g[k][i]-=M[i];else for(let l=0;l<L;l++)H[k][i][l]-=g[k][i]*g[k][l]}
return {prob,g,H}});
if(!q)Q=[];Q.push(A)}
for(let row of D){let w=Q.map((A,q)=>row.reduce((v,k,j)=>v*A[j].prob[k],W[q]/Z)),sw=sum(w);ll+=Math.log(sw);let mean=z(p),s=z(p);
for(let q=0;q<=100;q++){let u=w[q]/sw;for(let j=0;j<8;j++){let {g,H}=Q[q][j],k=row[j];for(let i=0;i<L;i++){let b=ix(j,i);s[b]=g[k][i];mean[b]+=u*s[b];for(let l=0;l<L;l++)I[b][ix(j,l)]-=u*H[k][i][l]}}
for(let i=0;i<p;i++)for(let l=0;l<=i;l++)I[i][l]-=u*s[i]*s[l]}
for(let i=0;i<p;i++){S[i]+=mean[i];for(let l=0;l<=i;l++)I[i][l]+=mean[i]*mean[l]}}
for(let i=0;i<p;i++)for(let l=0;l<i;l++)I[l][i]=I[i][l];
let C=mat(p);for(let i=0;i<p;i++)C[i][i]=1;
for(let i=0;i<p;i++){let d=I[i][i];if(!(d>0))throw Error('PD');for(let l=0;l<p;l++){I[i][l]/=d;C[i][l]/=d}
for(let k=0;k<p;k++)if(k!=i){let b=I[k][i];for(let l=0;l<p;l++){I[k][l]-=b*I[i][l];C[k][l]-=b*C[i][l]}}}
let cmp=V=>{let dev=0,se=0,rel=0;for(let i=0;i<p;i++){let e=Math.abs(Math.sqrt(V[i][i])-Math.sqrt(C[i][i]));se=Math.max(se,e);rel=Math.max(rel,e/(1e-5+.001*Math.sqrt(V[i][i])));for(let j=0;j<p;j++)dev=Math.max(dev,Math.abs(C[i][j]-V[i][j])/Math.sqrt(V[i][i]*V[j][j]))}return {dev,se,rel}};
return [m,ll-R.logLik,Math.max(...S.map(Math.abs))/300,cmp(R.covariance),cmp(load('ev')[m].native_covariance),cmp(load('ev')[m].native_GH61_covariance)]};
const start=process.cpuUsage(),result=cases.filter(c=>c.model!='PCM').map(calculate),cpu=process.cpuUsage(start);
for(const [model,lik,score,r,native,gh] of result){assert(Math.abs(lik)<1e-8);assert(score<=1e-5);for(const c of [r,native,gh])assert(c.dev<=.001&&c.rel<=1);}
console.log(JSON.stringify({base,results:result,cpu_seconds:(cpu.user+cpu.system)/1e6,recovered_ids:[],inference:'WITHHELD: frozen-center numerical equivalence does not satisfy original coverage gates'},null,2));
