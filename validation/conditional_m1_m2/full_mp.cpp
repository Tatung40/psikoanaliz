// MPFR nearest benchmark, not an interval oracle. All arithmetic before export at bits.
#include <mpfr.h>
#include <vector>
#include <cstring>
#include <algorithm>
#include <cmath>
using std::vector;
constexpr auto rnd=MPFR_RNDN;
static thread_local int bits;
struct X{
    mpfr_t v;
    X(double d=0){mpfr_init2(v,bits);mpfr_set_d(v,d,rnd);}
    X(const X& b):X(){mpfr_set(v,b.v,rnd);}
    X& operator=(const X& b){mpfr_set(v,b.v,rnd);return *this;}
    ~X(){mpfr_clear(v);}
    void add(const X& b){mpfr_add(v,v,b.v,rnd);}
    void sub(const X& b){mpfr_sub(v,v,b.v,rnd);}
    void accum(const X& a,const X& b){mpfr_fma(v,a.v,b.v,v,rnd);}
    double d()const{return mpfr_get_d(v,rnd);}
};
#define OP(op,fn) X operator op(const X& a,const X& b){X z;fn(z.v,a.v,b.v,rnd);return z;}
OP(+,mpfr_add)
OP(-,mpfr_sub)
OP(*,mpfr_mul)
OP(/,mpfr_div)
X expx(const X& a){X z;mpfr_exp(z.v,a.v,rnd);return z;}
X logx(const X& a){X z;mpfr_log(z.v,a.v,rnd);return z;}
X root(const X& a){X z;mpfr_sqrt(z.v,a.v,rnd);return z;}
struct Node{
    X weight,F[25],D[25][4],H[25][4][4];
    Node(int j,const double* data,int K){
        X pi;mpfr_const_pi(pi.v,rnd);
        X z=X(j)/24,sd=root(data[1]),x=data[0]+sd*z;
        weight=expx((0-z*z)/2)/(24*root(2*pi));
        for(int i=0;i<12;i++){
            const double* c=data+2+4*i;
            X a=c[0],r=x-c[1],g=c[2],u=c[3],l=1/(1+expx(0-a*r)),f=1/(1+expx(a*r));
            X A=l*f,B=A*(u-g),e[2]={r,0-a};
            X t[4]={B*r,0-B*a,f,0-l};
            for(int y=0;y<2;y++){
                int h=2*i+y;
                F[h]=y?g*f+u*l:(1-g)*f+(1-u)*l;
                X s=X(y?1:-1)/F[h];
                for(int b=0;b<K;b++)D[h][b]=t[b]*s;
                for(int b=0;b<2;b++)for(int k=b;k<K;k++)
                    H[h][b][k]=s*(k<2?B*((1-2*l)*e[b]*e[k]-int(b!=k)):0-A*e[b]);
            }
        }
        D[24][0]=z/sd;D[24][1]=(z*z-1)/sd;
        H[24][0][0]=(z*z-1)/data[1];
        H[24][0][1]=z*(z*z-3)/data[1];
        H[24][1][1]=((z*z-5)*z*z+2)/data[1];
    }
};
void group(const double *in,int n,int g,int K,X& ll,vector<X>& score,vector<X>& info){
    const int m=12*K+2,p=4+12*(K-2),N=p+32;
    vector<int> index(n*13);
    for(int i=0;i<n;i++){
        for(int a=0;a<12;a++)index[13*i+a]=2*a+(int)in[51+13*i+a];
        index[13*i+12]=24;
    }
    vector<X> P(n),G(n*m),T(577*n),S(m),J(m*m);
    vector<Node> nodes;nodes.reserve(577);
    for(int j=0;j<577;j++){
        nodes.emplace_back(j-288,in,K);
        auto& q=nodes.back();
        for(int i=0;i<n;i++){
            X& w=T[j*n+i];w=q.weight;
            int *id=index.data()+13*i;
            for(int a=0;a<12;a++)mpfr_mul(w.v,w.v,q.F[id[a]].v,rnd);
            P[i].add(w);
            for(int a=0;a<m;a++)G[i*m+a].accum(w,q.D[id[a/K]][a%K]);
        }
    }
    vector<X> ratio(n);
    for(int i=0;i<n;i++){
        X count=in[50+13*i];
        ratio[i]=count/P[i];ll.accum(count,logx(P[i]));
        for(int a=0;a<m;a++){
            X s=G[i*m+a]/P[i];
            S[a].accum(count,s);
            X b=ratio[i]*s;
            for(int k=a;k<m;k++)J[a*m+k].accum(b,G[i*m+k]);
        }
    }
    // Joint masses indexed by item/outcome pairs; index 24 is the normal factor.
    for(int j=0;j<577;j++){
        auto& q=nodes[j];
        X M[25][25],w,t;
        for(int i=0;i<n;i++){
            int *id=index.data()+13*i;
            mpfr_mul(w.v,T[j*n+i].v,ratio[i].v,rnd);
            for(int a=0;a<13;a++)for(int b=a;b<13;b++)M[id[a]][id[b]].add(w);
        }
        for(int a=0;a<m;a++)for(int b=a;b<m;b++){
            X& h=J[a*m+b];
            int i=a/K,k=b/K;
            for(int u=2*i;u<std::min(2*i+2,25);u++){
                if(i==k){
                    mpfr_mul(t.v,M[u][u].v,q.H[u][a%K][b%K].v,rnd);h.sub(t);
                }else for(int v=2*k;v<std::min(2*k+2,25);v++){
                    mpfr_mul(t.v,M[u][v].v,q.D[u][a%K].v,rnd);
                    mpfr_mul(t.v,t.v,q.D[v][b%K].v,rnd);h.sub(t);
                }
            }
        }
    }
    vector<vector<int>> ix(m);
    for(int a=0;a<m;a++){
        int i=a/K,b=a%K;
        if(i==12){if(g)ix[a].push_back(p+28+2*(g-1)+b);}
        else if(b>=2)ix[a].push_back(4+i*(K-2)+b-2);
        else{
            ix[a].push_back(p+(i==6 && g?24+2*(g-1):2*i)+b);
            if(i==2 && g)ix[a].push_back(2*(g-1)+b);
        }
    }
    for(int i=0;i<m;i++)for(int a:ix[i]){
        score[a].add(S[i]);
        for(int j=0;j<m;j++)for(int b:ix[j])
            info[a*N+b].add(J[std::min(i,j)*m+std::max(i,j)]);
    }
}
extern "C" __declspec(dllexport) void evaluate(int prec,int K,const double **in,const int *sizes,double *out){
    bits=prec;
    int N=12*K+12;
    X ll;vector<X> score(N),info(N*N);
    for(int g=0;g<3;g++)group(in[g],sizes[g],g,K,ll,score,info);
    *out++=ll.d();
    for(auto& s:score)*out++=(s/2000).d();
    for(auto& h:info)*out++=(h/2000).d();
}
