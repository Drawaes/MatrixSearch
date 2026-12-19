#pragma once

// Retain the actual factors (including their scalar weights) for arithmetic.
// Index the graph by the first-nonzero-normalized field vector or the signed
// primitive integer vector. Confirm the ratio exactly before mutating a sum.
struct Form { uint64_t lo, hi; };
struct Sum { Form f[3][64]; unsigned key[3][64]; };
__device__ bool zero(Form x){return !(x.lo|x.hi);}
__device__ int coord(Form x,int k){return ((signed char*)&x)[k];}
__device__ int first(Form x){
    int k=x.lo?(__ffsll(x.lo)-1)/8:8+(__ffsll(x.hi)-1)/8;
    return coord(x,k);
}
__device__ int gcdPositive(int a,int b){
    a=abs(a);b=abs(b);
    while(b){int t=a%b;a=b;b=t;}
    return a;
}
template<int P> __device__ int inverse(int a){
    #pragma unroll
    for(int i=1;i<P;i++)if((i*a)%P==1)return i;
    return 0;
}
template<int P> __device__ unsigned project(Form x){
    unsigned key=0;
    if constexpr(P==2){
        #pragma unroll
        for(int h=0;h<16;h++)key|=unsigned(coord(x,h))<<h;
    }else{
        int scale=first(x);
        if constexpr(P>0)scale=inverse<P>(scale);
        else{
            int g=abs(scale);
            if(!g)return 0;
            for(int h=0;g>1 && h<16;h++)g=gcdPositive(g,coord(x,h));
            scale=scale<0?-g:g;
        }
        #pragma unroll
        for(int h=0;h<16;h++){
            int v=coord(x,h);
            if constexpr(P>0)v=v*scale%P;
            else v=abs(scale)==1?v*scale:v/scale;
            key=key*16777619u+unsigned(v);
        }
    }
    return key;
}
template<int P> __device__ void put(Sum &s,int a,int i,Form x){
    s.f[a][i]=x;s.key[a][i]=project<P>(x);
}

// x = d X, u = e X. In Z choose coprime d,e with d positive so the
// coefficients are invariant under the paired coordinate permutation.
template<int P> __device__ bool ratio(Form x,Form u,int &d,int &e){
    d=1;e=1;
    if constexpr(P==2)return true; // the index contains all 16 bits
    int a=first(x),b=first(u);
    if(!a || !b)return false;
    if constexpr(P>0)e=b*inverse<P>(a)%P;
    else{
        int g=gcdPositive(a,b);
        d=abs(a)/g;e=(a<0?-b:b)/g;
    }
    #pragma unroll
    for(int h=0;h<16;h++){
        int v=e*coord(x,h)-d*coord(u,h);
        if constexpr(P>0)v%=P;
        if(v)return false;
    }
    return true;
}
template<int P> __device__ Form combine(Form x,int d,Form y,int e,bool &ok){
    if constexpr(P==2)return {x.lo^y.lo,x.hi^y.hi};
    Form z{};
    #pragma unroll
    for(int h=0;h<16;h++){
        int v=d*coord(x,h)+e*coord(y,h);
        if constexpr(P>0)v=(v%P+P)%P;
        else if(abs(v)>(P==-1?1:127))ok=false;
        ((signed char*)&z)[h]=(signed char)v;
    }
    return z;
}
__device__ Form divideExact(Form x,int d){
    if(d==1)return x;
    Form z{};
    #pragma unroll
    for(int h=0;h<16;h++)((signed char*)&z)[h]=(signed char)(coord(x,h)/d);
    return z;
}

// Returns -1 on a rejected proposal or the number of terms to remove.
// A merge always consumes j, and consumes i too on exact cancellation.
template<int P> __device__ int change(Sum &s,int i,int j,int a,int n,bool split,int t,int q){
    int b=(a+1)%3,c=(a+2)%3;
    bool ok=true;
    Form x=s.f[a][i],y=s.f[b][i],z=s.f[c][i];
    Form u=s.f[a][j],v=s.f[b][j],w=s.f[c][j];
    if(split){
        // (x+t u)yz + u(v-q y)w + uy(q w-t z)
        Form dx=combine<P>(x,1,u,t,ok),dv=combine<P>(v,1,y,-q,ok),zw=combine<P>(w,q,z,-t,ok);
        if(!ok || zero(dx)||zero(dv)||zero(zw))return -1;
        put<P>(s,a,i,dx);put<P>(s,b,j,dv);
        s.f[a][n]=u;s.key[a][n]=s.key[a][j];
        s.f[b][n]=y;s.key[b][n]=s.key[b][i];
        put<P>(s,c,n,zw);
        return 0;
    }
    int d,e;
    if(!ratio<P>(x,u,d,e))return -1;
    #pragma unroll
    for(int leg=0;leg<2;leg++){
        int h=leg?c:b,k=leg?b:c,l,m;
        if(s.key[h][i]!=s.key[h][j] || !ratio<P>(s.f[h][i],s.f[h][j],l,m))continue;
        if constexpr(P==0){
            // Keep common content on the shared legs. For example, scale
            // products 2*3 and 3*2 only need z+w in the third byte vector.
            int g=gcdPositive(d,m),r=gcdPositive(l,e);
            d/=g;m/=g;l/=r;e/=r;
        }
        // d*l X Y z + e*m X Y w = X Y (d*l z + e*m w).
        Form merged=combine<P>(s.f[k][i],d*l,s.f[k][j],e*m,ok);
        if(!ok)return -1;
        if(zero(merged))return 2;
        if constexpr(P<=0){
            s.f[a][i]=divideExact(x,d);
            s.f[h][i]=divideExact(s.f[h][i],l);
            // Dividing by a common content preserves the projective keys.
        }
        put<P>(s,k,i,merged);
        return 1;
    }
    // d X (y+t e v) z + e X v (w-t d z)
    Form yy=combine<P>(y,1,v,t*e,ok),ww=combine<P>(w,1,z,-t*d,ok);
    if(!ok || zero(yy) || zero(ww))return -1;
    put<P>(s,b,i,yy);put<P>(s,c,j,ww);
    return 0;
}
