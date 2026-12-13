function bounds(star){
 const n=star?4:3,k=star?0:2,p=star?7:3;
 const arr=(d,f)=>Array.from({length:d},(_,i)=>f(i)),mat=(d,f)=>arr(d,i=>arr(d,j=>f(i,j))),sum=x=>x.reduce((a,b)=>a+b,0);
 let H=arr(p,t=>mat(n,(i,j)=>+(t===p-1?i===j:t<n-1?(i===t+1)===(j===t+1):i===j||i+j===6-t&&i*j===0)));
 let G=mat(p,(i,j)=>sum(H[i].flat().map((a,u)=>a*H[j].flat()[u]))),v=arr(p,i=>+(i===k));
 for(let i=0;i<p;i++){let a=G[i][i];G[i]=G[i].map(x=>x/a);v[i]/=a;for(let j=0;j<p;j++)if(j!==i){let b=G[j][i];G[j]=G[j].map((x,l)=>x-b*G[i][l]);v[j]-=b*v[i]}}
 let M=mat(n,(i,j)=>sum(v.map((x,t)=>x*H[t][i][j]))),N=mat(n,(i,j)=>sum(v.map((_,t)=>H[t][i][j]*(t===k?0:.25*(1+.1*t)-.12+.9+.04*t))));
 let P=mat(n,(i,j)=>sum(arr(n,t=>M[i][t]*N[t][j])));let c=.25*Math.sqrt(sum(mat(n,(i,j)=>P[i][j]*P[j][i]).flat()))/(2*n+1);
 return {v,c,small:.25-1-Math.log(.25)-c*.75+(2*n-1)*(Math.log(1-c)+c)};
}
for (const star of [false,true]) { const r=bounds(star); if (!(r.c<.15 && r.small>0)) throw Error("bound"); console.log(r); }
