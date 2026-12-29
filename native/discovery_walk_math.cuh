#pragma once

// Retain the actual factors (including their scalar weights) for arithmetic.
// Index the graph by the first-nonzero-normalized field vector or the signed
// primitive integer vector. Confirm the ratio exactly before mutating a sum.
struct Form { uint64_t lo, hi; };
struct Sum { Form f[3][64]; unsigned key[3][64]; };
__device__ bool zero(Form x){return !(x.lo|x.hi);}
__device__ int coord(Form x,int k){return ((signed char*)&x)[k];}
__device__ int first(Form x){
    // The shift divides: the operand is never negative once the half is known nonzero,
    // and the all-zero form reads a zero byte either way.
    int k=x.lo?(__ffsll(x.lo)-1)>>3:8+((__ffsll(x.hi)-1)>>3);
    return coord(x,k);
}
__device__ int gcdPositive(int a,int b){
    a=abs(a);b=abs(b);
    while(b){int t=a%b;a=b;b=t;}
    return a;
}
// The residue in [0, P) of a value below P << 24 in magnitude. Adding a multiple of P
// first keeps the argument unsigned, so this is (x % P + P) % P at two instructions.
template<int P> __device__ __forceinline__ int residue(int x){
    static_assert(P>0 && P<16,"residue range");
    constexpr unsigned ceil=~0u/P+1;
    unsigned u=unsigned(x)+(unsigned(P)<<24);
    return int(u-P*__umulhi(u,ceil));
}
// Every inverse of a field below 16 packs into one nibble: 1 / r for r = 1 .. P-1.
template<int P> __host__ __device__ constexpr unsigned long long inverseNibbles(){
    static_assert(P>1 && P<=16,"inverse table");
    unsigned long long packed=0;
    for(int r=1;r<P;r++)for(int i=1;i<P;i++)if((i*r)%P==1)packed|=static_cast<unsigned long long>(i)<<(4*r);
    return packed;
}
template<int P> __device__ int inverse(int a){
    if constexpr(P>0){
        constexpr unsigned long long packed=inverseNibbles<P>();
        // A negative or zero residue has no inverse in the truncated division below.
        int r=a%P;
        return r>0?int(packed>>(4*r)&15u):0;
    }else{
        #pragma unroll
        for(int i=1;i<P;i++)if((i*a)%P==1)return i;
        return 0;
    }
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
        if constexpr(P>0){
            // Reduced forms hold no negative coordinate, so v * scale % P is the residue.
            if(!((x.lo|x.hi)&0x8080808080808080u)){
                #pragma unroll
                for(int h=0;h<16;h++){
                    int v=int((h<8?x.lo:x.hi)>>(8*(h&7))&0xFFu);
                    key=key*16777619u+unsigned(residue<P>(v*scale));
                }
                return key;
            }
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
        if constexpr(P>0){if(residue<P>(v))return false;}
        else if(v)return false;
    }
    return true;
}
template<int P> __device__ Form combine(Form x,int d,Form y,int e,bool &ok){
    if constexpr(P==2)return {x.lo^y.lo,x.hi^y.hi};
    Form z{};
    #pragma unroll
    for(int h=0;h<16;h++){
        int v=d*coord(x,h)+e*coord(y,h);
        if constexpr(P>0)v=residue<P>(v);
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

// Byte h, 0 <= h < 16, of a form.
__device__ __forceinline__ int byteAt(Form x,int h){
    unsigned long long half=h<8?x.lo:x.hi;
    return int((signed char)(half>>(8*(h&7))));
}
// The first coordinate of a form whose bytes lanes 0 to 15 hold, zero elsewhere.
__device__ __forceinline__ int firstOf(int byte){
    return __shfl_sync(~0u,byte,__ffs(__ballot_sync(~0u,byte!=0))-1);
}
// No lane below 16 holds a nonzero byte: zero() for a distributed form.
__device__ __forceinline__ bool allZero(int byte,int lane){
    return !__any_sync(~0u,lane<16 && byte);
}
// ratio() with lanes 0 to 15 testing one byte each.
template<int P> __device__ __forceinline__ bool ratioWarp(Form x,Form u,int &d,int &e,int lane){
    d=1;e=1;
    int a=firstOf(byteAt(x,lane)),b=firstOf(byteAt(u,lane));
    if(!a || !b)return false;
    e=b*inverse<P>(a)%P;
    int v=lane<16?e*byteAt(x,lane)-d*byteAt(u,lane):0;
    return !__any_sync(~0u,v && residue<P>(v));
}
// The form lanes 0 to 15 hold a byte of, assembled in every lane. The bytes stay in
// value for the projective index that follows.
__device__ __forceinline__ Form gatherForm(int value,int lane){
    unsigned part=unsigned(value)<<8*(lane&3);
    part+=__shfl_xor_sync(~0u,part,1);
    part+=__shfl_xor_sync(~0u,part,2);
    return Form{unsigned(__shfl_sync(~0u,part,0))|static_cast<unsigned long long>(__shfl_sync(~0u,part,4))<<32,
        unsigned(__shfl_sync(~0u,part,8))|static_cast<unsigned long long>(__shfl_sync(~0u,part,12))<<32};
}
// combine() with one byte per lane.
template<int P> __device__ __forceinline__ Form combineWarp(Form x,int d,Form y,int e,int &value,int lane){
    value=lane<16?residue<P>(d*byteAt(x,lane)+e*byteAt(y,lane)):0;
    return gatherForm(value,lane);
}
// put() on a form whose bytes the lanes hold: the FNV-1a index is the polynomial
// 16777619^15 v0 + ... + v15 over 32-bit words, which a butterfly sums in Horner order.
template<int P> __device__ __forceinline__ void putWarp(Sum &s,int a,int i,Form z,int value,int lane){
    constexpr unsigned m=16777619u;
    int scale=inverse<P>(firstOf(value));
    unsigned k=lane<16?unsigned(residue<P>(value*scale)):0u;
    k=k*m+__shfl_xor_sync(~0u,k,1);
    k=k*(m*m)+__shfl_xor_sync(~0u,k,2);
    k=k*(m*m*m*m)+__shfl_xor_sync(~0u,k,4);
    k=k*(m*m*m*m*m*m*m*m)+__shfl_xor_sync(~0u,k,8);
    __syncwarp();
    if(!lane){s.f[a][i]=z;s.key[a][i]=k;}

}
// change() decided by the whole warp: the same proposal and arithmetic, with lanes 0
// to 15 each taking one byte of the forms. Only the odd fields use it, and only for
// single terms, so every shuffle and vote sees the full warp.
template<int P> __device__ __forceinline__ int changeWarp(Sum &s,int i,int j,int a,int n,bool split,int t,int q,int lane){
    int b=(a+1)%3,c=(a+2)%3,dx,dv,zw;
    Form x=s.f[a][i],y=s.f[b][i],z=s.f[c][i];
    Form u=s.f[a][j],v=s.f[b][j],w=s.f[c][j];
    if(split){
        // (x+t u)yz + u(v-q y)w + uy(q w-t z)
        Form X=combineWarp<P>(x,1,u,t,dx,lane),V=combineWarp<P>(v,1,y,-q,dv,lane),Z=combineWarp<P>(w,q,z,-t,zw,lane);
        if(allZero(dx,lane) || allZero(dv,lane) || allZero(zw,lane))return -1;
        putWarp<P>(s,a,i,X,dx,lane);putWarp<P>(s,b,j,V,dv,lane);
        if(!lane){s.f[a][n]=u;s.key[a][n]=s.key[a][j];s.f[b][n]=y;s.key[b][n]=s.key[b][i];}
        putWarp<P>(s,c,n,Z,zw,lane);
        return 0;
    }
    int d,e;
    if(!ratioWarp<P>(x,u,d,e,lane))return -1;
    for(int leg=0;leg<2;leg++){
        int h=leg?c:b,k=leg?b:c,l,m;
        if(s.key[h][i]!=s.key[h][j] || !ratioWarp<P>(s.f[h][i],s.f[h][j],l,m,lane))continue;
        // d*l X Y z + e*m X Y w = X Y (d*l z + e*m w).
        Form merged=combineWarp<P>(s.f[k][i],d*l,s.f[k][j],e*m,dx,lane);
        if(allZero(dx,lane))return 2;
        putWarp<P>(s,k,i,merged,dx,lane);
        return 1;
    }
    // d X (y+t e v) z + e X v (w-t d z)
    Form Y=combineWarp<P>(y,1,v,t*e,dx,lane),W=combineWarp<P>(w,1,z,-t*d,dv,lane);
    if(allZero(dx,lane) || allZero(dv,lane))return -1;
    putWarp<P>(s,b,i,Y,dx,lane);putWarp<P>(s,c,j,W,dv,lane);
    return 0;
}
