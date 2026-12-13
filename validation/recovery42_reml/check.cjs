function audit(evidence,inventory,registry){
 const check=(ok,msg)=>{if(!ok)throw Error(msg)};
 const rows=inventory.trim().split(/\r?\n/).slice(1).map(l=>l.split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/));
 check(rows.length===699&&new Set(rows.map(r=>r[12])).size===699,'inventory');
 const targets=rows.filter(r=>['UNSUPPORTED RUNTIME','REQUIRES NUMERICAL VALIDATION'].includes(r[6]));
 check(targets.length===42&&registry.records.length===42&&targets.every(r=>registry.records.some(t=>t.cell_id===r[11]&&t.stable_cell_id===r[12]&&t.status===r[6])),'scope');
 const file=p=>evidence.files.find(f=>f.path===p).content;
 const csv=s=>s.trim().split(/\r?\n/).slice(1).map(l=>l.split(','));
 const mv='test_independent_r_multivariat0/',sc='test_independent_r_reml_mappin5/';
 const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)), mat=(n,f)=>arr(n,i=>arr(n,j=>f(i,j)));
 const sum=v=>v.reduce((a,b)=>a+b,0),dot=(a,b)=>sum(a.map((x,i)=>x*b[i]));
 const mul=(A,x)=>A.map(r=>dot(r,x)),outer=(x,y)=>mat(x.length,(i,j)=>x[i]*y[j]);
 const add=(A,B,s=1)=>mat(A.length,(i,j)=>A[i][j]+s*B[i][j]);
 const scale=(A,s)=>A.map(r=>r.map(x=>x*s));
 function factor(A){
  const n=A.length,L=mat(n,()=>0);
  for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
   let v=A[i][j];for(let k=0;k<j;k++)v-=L[i][k]*L[j][k];
   if(i===j)check(v>0,'nonpositive pivot');
   L[i][j]=i===j?Math.sqrt(v):v/L[j][j];
  }
  function solve(b){
   const x=b.slice();
   for(let i=0;i<n;i++){for(let j=0;j<i;j++)x[i]-=L[i][j]*x[j];x[i]/=L[i][i]}
   for(let i=n-1;i>=0;i--){for(let j=i+1;j<n;j++)x[i]-=L[j][i]*x[j];x[i]/=L[i][i]}
   return x;
  }
  return {solve,ld:2*sum(L.map((r,i)=>Math.log(r[i]))),inv:()=>arr(n,i=>solve(arr(n,j=>+(j===i))))};
 }
 function fixture(records,d){
  const n=1+Math.max(...records.map(r=>r[0])),j=1+Math.max(...records.map(r=>r[1])),m=n*j;
  const y=arr(m,()=>arr(d,()=>null));
  for(const [a,b,k,v] of records){check(y[a*j+b][k]===null&&Number.isFinite(v),'invalid');y[a*j+b][k]=v}
  const missing=[],obs=[];
  y.forEach((row,i)=>row.forEach((v,k)=>{if(v===null){missing.push([i,k]);row[k]=0}else obs.push([i,k,v])}));
  const avg=xs=>arr(d,k=>sum(xs.map(r=>r[k]))/xs.length);
  const g=avg(y),p=arr(n,a=>avg(y.slice(a*j,(a+1)*j))),f=arr(j,b=>avg(arr(n,a=>y[a*j+b])));
  const df=[n-1,j-1,(n-1)*(j-1)];
  const projections=y.map((r,i)=>{
   const a=p[Math.floor(i/j)],b=f[i%j];
   return [a.map((v,k)=>v-g[k]),b.map((v,k)=>v-g[k]),r.map((v,k)=>v-a[k]-b[k]+g[k])];
  });
  const T=arr(3,h=>projections.map(r=>outer(r[h],r[h])).reduce((x,z)=>add(x,z)));
  function interior(){
   check(!missing.length,'incomplete');
   const [P,F,E]=T.map((x,h)=>scale(x,1/df[h]));
   const C=[scale(add(P,E,-1),1/j),scale(add(F,E,-1),1/n),E];C.forEach(factor);return C;
  }
  function fast([U,F,E]){
   const A=[add(E,U,j),add(E,F,n),E].map(factor),B=A.map(a=>a.inv());
   let t=d*Math.log(m)+sum(A.map((a,h)=>df[h]*a.ld+sum(B[h].map((r,i)=>dot(r,T[h][i])))));
   if(missing.length){
    const b=missing.map(([i,k])=>sum(B.map((V,h)=>dot(V[k],projections[i][h]))));
    const K=mat(missing.length,(a,c)=>{
     const [i,k]=missing[a],[l,r]=missing[c];
     const u=+(Math.floor(i/j)===Math.floor(l/j))/j-1/m,v=+(i%j===l%j)/n-1/m;
     return u*B[0][k][r]+v*B[1][k][r]+(+(i===l)-1/m-u-v)*B[2][k][r];
    });
    const H=factor(K);t+=H.ld-dot(b,H.solve(b));
   }
   return -.5*(t+(obs.length-d)*Math.log(2*Math.PI));
  }
  function dense([U,F,E]){
   const V=mat(obs.length,(a,b)=>{
    const [i,k]=obs[a],[l,r]=obs[b];
    return (Math.floor(i/j)===Math.floor(l/j)?U[k][r]:0)+(i%j===l%j?F[k][r]:0)+(i===l?E[k][r]:0);
   });
   const L=factor(V),X=arr(d,k=>obs.map(r=>+(r[1]===k))),Z=X.map(L.solve),x=obs.map(r=>r[2]);
   const H=factor(mat(d,(i,j)=>dot(X[i],Z[j]))),beta=H.solve(mul(Z,x));
   const err=x.map((v,i)=>v-beta[obs[i][1]]);
   return -.5*(L.ld+H.ld+dot(err,L.solve(err))+(obs.length-d)*Math.log(2*Math.PI));
  }
  return {interior,fast,dense,missing:missing.length,observations:obs.length};
 }
 const D=fixture(csv(file(mv+'input.csv')).map(([a,b,v,k])=>[+a,+b,['A','B'].indexOf(k),+v]),2);
 const C=D.interior(),ref=['universe','facet','residual'].map(k=>csv(file(mv+'reference/'+k+'.csv')).map(r=>r.slice(1).map(Number)));
 const gap=Math.max(...C.flat(2).map((v,i)=>Math.abs(v-ref.flat(2)[i])));
 check(gap<=1e-10,'R contrasts');
 const S=fixture(csv(file(sc+'normalized.csv')).map(([a,b,v])=>[+a,+b,0,+v]),1);
 const V=csv(file(sc+'reference/variance.csv')).map(r=>[[+r[1]]]);
 const logR=+csv(file(sc+'reference/fit.csv'))[0][0];
 let refused=false;try{S.interior()}catch(e){refused=e.message==='incomplete'}
 check(refused&&S.missing===3,'missing restriction');
 const pair=(design,components)=>{
   const restricted=design.fast(components),direct=design.dense(components);
   check(Math.abs(restricted-direct)<=1e-10,'dense disagreement');return {restricted,direct};
 };
 const complete=pair(D,C),scalar=pair(S,V);
 check(Math.abs(scalar.restricted-logR)<=1e-10,'R restricted likelihood');
 function benchmark(D,C){
 const clock=()=>Date.now();
 const series=[];
 for(let k=0;k<5;k++){
  let rec={};
  for(const name of k%2?['fast','dense']:['dense','fast']){
   const start=clock();let total=0;
   for(let i=0;i<100;i++)total+=D[name](C);
   checkFinite(total);
   rec[name]=clock()-start;
  }
  series.push(rec);
 }
 function checkFinite(x){if(!Number.isFinite(x))throw Error('timing')}
 return series;
}
 return {paired_ms_100:benchmark(D,C),inventory:rows.length,groups:Object.fromEntries(Object.keys(registry.groups).map(k=>[k,registry.records.filter(r=>r.group===k).length])),
 candidate:'h699:25bc2f18d4bcd90ac4d1',recovered:[],complete,C,gap,scalar,logR,missing:S.missing,closed_form_refused:refused};
}
const fs=require("node:fs"),cp=require("node:child_process");
const base="ca41df9c52996041b43a52d345e09cf8131868ac";
function read(name){
 const buf=fs.readFileSync("validation/"+name);
 if(!buf.equals(cp.execFileSync("git",["show",base+":validation/"+name])))throw Error("Fixture drift");
 return buf.toString();
}
const args=[JSON.parse(read("gtheory_advanced/evidence.json")),read("global_output_closure/MASTER_INVENTORY.csv"),JSON.parse(read("global_output_closure/RECOVERY42_BOUNDED_PASS.json"))];
const start=process.cpuUsage();
const result=audit(...args);
const cpu=process.cpuUsage(start);
console.log(JSON.stringify({...result,replay_cpu_seconds:(cpu.user+cpu.system)/1e6},null,2));
