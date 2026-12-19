#pragma once
#include "discovery_walk_math.cuh"
#include "discovery_walk_kr.cuh"

__device__ unsigned next(unsigned &s){
    s^=s<<13;s^=s>>17;s^=s<<5;return s;
}
template<int P> __device__ int scalar(unsigned &rng){
    if constexpr(P>0)return 1+next(rng)%(P-1);
    else return next(rng)&1?1:-1;
}
__device__ uint64_t term(const Sum &s,int i){
    return s.key[0][i]|(uint64_t(s.key[1][i])<<16)|(uint64_t(s.key[2][i])<<32);
}

__device__ bool contains47(const Sum &s,uint64_t a,uint64_t b,int lane){
    bool one=false,two=lane>=15;
    for(int i=0;i<47;i++){
        uint64_t t=term(s,i);
        one|=a==t;two|=b==t;
    }
    return __all_sync(~0u,one && two);
}

// Repeated terms require a multiplicity check. All 48 reference sums have
// distinct terms, so they use the cheaper membership test.
__device__ bool sameCounts47(const Sum &s,const uint64_t *row,int lane){
    bool equal=true;
    for(int k=lane;k<47;k+=32){
        int balance=0;
        for(int i=0;i<47;i++)balance+=int(term(s,i)==row[k])-int(row[i]==row[k]);
        equal&=balance==0;
    }
    return __all_sync(~0u,equal);
}

// Return the exact catalogue row. A checksum match alone never suppresses a hit.
__device__ int known47(const Sum &s,const uint64_t *known,int rows,int lane){
    uint64_t x=term(s,lane),y=lane<15?term(s,lane+32):0;
    unsigned hash=__reduce_add_sync(~0u,unsigned(x)+unsigned(x>>32)+unsigned(y)+unsigned(y>>32));
    for(int base=0;base<rows;base+=32){
        int id=base+lane;
        unsigned mask=__ballot_sync(~0u,id<rows && unsigned(known[id*48])==hash);
        while(mask){
            int match=base+__ffs(mask)-1;
            auto row=known+48*match+1;
            uint64_t a=row[lane],b=lane<15?row[lane+32]:0;
            if(row[-1]>>32?sameCounts47(s,row,lane):contains47(s,a,b,lane))return match;
            mask&=mask-1;
        }
    }
    return -1;
}

struct WalkStats { int n,flips,plus,merges,rejected,minimum,known,hit,start; };
enum { Full, Start, Continue, Reinforce };

struct WalkCursor { unsigned rng; int changed,other; };
struct WalkPlan {
    int offset, descent;
    unsigned *returns;
    WalkCursor *cursor;
    Form *scratch;
    unsigned *metrics;
};

// After a complete negative scan a shear can only introduce a merge at
// one of its two modified terms. Rescan all pairs after a rank change.
__device__ bool reduction(const Sum &s,int n,int lane,int first,int second,int &i,int &j,int &axis){
    int l=lane+32<n?lane+32:lane;
    unsigned x=s.key[0][lane],y=s.key[1][lane],z=s.key[2][lane];
    unsigned u=s.key[0][l],v=s.key[1][l],w=s.key[2][l];
    for(int k=0;k<(first<0?n:2);k++){
        int q=first<0?k:(k?second:first);
        unsigned a=s.key[0][q],b=s.key[1][q],c=s.key[2][q];
        int lo=int(x==a)+int(y==b)+int(z==c);
        int hi=int(u==a)+int(v==b)+int(w==c);
        bool left=lane<n && lane!=q && lo>=2;
        unsigned mask=__ballot_sync(~0u,left || (lane+32<n && l!=q && hi>=2));
        if(mask){
            int winner=__ffs(mask)-1;
            i=__shfl_sync(~0u,left?lane:l,winner);j=q;
            axis=s.key[0][i]==a?0:1;
            return true;
        }
    }
    return false;
}

// A warp owns one walk. Preserve RNG and scan state on long walks.
// Rebuild the projective index cooperatively on each launch.
template<int P> __global__ void walk(const Form *input,Form *output,WalkStats *stats,int rank,
    int limit,int steps,int pairs,int count,int seeds,unsigned random,int mode,
    const uint64_t *known,int rows,int *sample,int firstId,int baseStep,WalkPlan plan={}){
    __shared__ Sum sums[4];
    int lane=threadIdx.x%32,id=firstId+blockIdx.x*4+threadIdx.x/32;
    if(id>=count)return;
    Sum &s=sums[threadIdx.x/32];
    // A newly classified binary return is in the refreshed catalogue.
    // Continue that exact walk unless its slot was chosen for reinforcement.
    if(plan.cursor && P!=2 && mode==Continue && stats[id].n<=47 && stats[id].hit){
        // Park completed lanes. Emit the endpoint only on first arrival.
        int r=stats[id].n;
        __syncwarp();
        if(!lane)stats[id]={r,0,0,0,0,r,0,2,r};
        return;
    }
    bool resume=baseStep>0 || (mode>=Continue && !(mode==Reinforce && id%4==0) &&
        (!stats[id].hit || (P==2 && (sample || plan.returns) && stats[id].n==47)));
    if(baseStep && stats[id].hit)return;
    int n=resume?stats[id].n:rank,stride=1+pairs;
    const Form *seed=input+(id%seeds)*rank*3;
    const Form *src=resume?output+id*192:seed;
    for(int i=lane;i<n*3;i+=32)put<P>(s,i%3,i/3,src[i]);
    WalkStats st{n,0,0,0,0,n,0,0,n};
    int returned=-1;
    if(baseStep)st=stats[id];
    unsigned rng=random^(0x9e3779b9u*(id+1));
    if(!rng)rng=1;
    __syncwarp();
    if(mode!=Full && n<=47){
        st.hit=1;
        if constexpr(P==2)if(n==47 && known47(s,known,rows,lane)>=0)st.hit=0;
        // A supplied odd-field rank-47 seed has already been harvested.
        if constexpr(P>2)if(plan.descent && n==47 && !resume)st.hit=0;
    }
    int changed=-1,other=-1;
    if(plan.cursor && resume){
        auto cursor=plan.cursor[id];
        rng=cursor.rng;changed=cursor.changed;other=cursor.other;
    }
    for(int step=baseStep;step<steps && step-baseStep<1024 && !st.hit && n>=2*stride;step++){
        int collapsed=0;
        if constexpr(P>=2){
            int global=plan.offset+step;
            if(plan.scratch && ((global+id)&511)==0 && n>=3){
                int pass=global>>9;
                if(!lane)atomicAdd(plan.metrics,1u);
                int axis=(id+pass+int(global==0?random%3:0))%3;
                collapsed=circuit<P>(s,n,lane,axis,(id/3+pass*13)%n,pass&1,
                    reinterpret_cast<unsigned char*>(plan.scratch+id*192),plan.metrics);
            }
        }
        if(collapsed){
            n-=collapsed;st.merges+=collapsed;changed=-1;
        }else{
            int offset=next(rng)%n,axis=next(rng)%3,start=next(rng)%n;
            int i=offset+lane,j=-1,a=-1;
            if(i>=n)i%=n;
            // Allow repeated excursions from 47 even late in a descent.
            bool descend=(plan.descent?plan.offset+step>=plan.descent:step>=steps/2) && n>47;
            bool split=!descend && n+stride<=limit && next(rng)%(n==47?2:11)==0;
            // A bounded integer merge can overflow. Give a rejected pair a
            // chance to change before retrying the full scan.
            bool eager=plan.descent && descend && changed!=-2;
            bool reduce=eager && reduction(s,n,lane,changed,other,i,j,a);
            if(!split && !reduce){
                // Compare a rotating set of 32 terms against the whole sum.
                // Periodically prioritize a reduction during descent.
                bool prefer=descend && !plan.descent && step%16==0;
                unsigned mask=0;
                int q=start;
                unsigned x=s.key[0][i],y=s.key[1][i],z=s.key[2][i];
                for(int k=0;k<n;k++){
                    bool valid=(i>>pairs)!=(q>>pairs);
                    bool u=x==s.key[0][q],v=y==s.key[1][q],w=z==s.key[2][q];
                    int bits=(int(u)|int(v)<<1|int(w)<<2);
                    bool edge=valid && bits;
                    unsigned active=__ballot_sync(~0u,edge);
                    if(active){
                        unsigned best=prefer?__ballot_sync(~0u,edge && (bits&(bits-1))):0;
                        if(!mask || best){
                            j=q;
                            a=(bits&(1<<axis))?axis:__ffs(bits)-1;
                            mask=best?best:active;
                        }
                        if(best || !prefer)break;
                    }
                    if(++q==n)q=0;
                }
                if(!mask){
                    // Occasionally reopen a disconnected state during descent.
                    if(n+stride>limit || (plan.descent && descend && (plan.offset+step)%8!=0))continue;
                    split=true;
                }else{
                    int winner=__ffs(mask)-1;
                    i=__shfl_sync(~0u,i,winner);
                    j=__shfl_sync(~0u,j,winner);
                    a=__shfl_sync(~0u,a,winner);
                }
            }
            if(split){
                i=offset;j=start;a=axis;
                if((i>>pairs)==(j>>pairs))j=(j+stride)%n;
            }
            int t=scalar<P>(rng),q=split?scalar<P>(rng):1;
            __syncwarp();
            int drop=0;
            if(lane<stride)drop=change<P>(s,i^lane,j^lane,a,n+lane,split,t,q);
            drop=__shfl_sync(~0u,drop,0);
            if(drop<0){st.rejected++;changed=reduce?-2:-1;continue;}
            changed=eager && !drop && !split?i:-1;
            other=j;
            if(split){n+=stride;st.plus+=stride;}
            else{
                st.flips+=stride;
                // Remove larger index first when both terms cancel.
                for(int h=0;h<drop;h++){
                    int hole=drop==1?j:(h?min(i,j):max(i,j));
                    n-=stride;st.merges+=stride;
                    __syncwarp();
                    if(lane<3*stride && (hole>>pairs)!=(n>>pairs)){
                        int l=lane%3,to=(hole&-stride)+lane/3,from=n+lane/3;
                        s.f[l][to]=s.f[l][from];s.key[l][to]=s.key[l][from];
                    }
                }
            }
        }
        __syncwarp();
        st.minimum=min(st.minimum,n);
        if(n<=47){
            if(mode==Full){
                st.hit=n<47 || rank>47;
                // The benchmark ABI has no catalogue. Compare binary
                // returns to the originating seed before leaving rank 47.
                if constexpr(P==2)if(n==47 && rank==47){
                    uint64_t x=0,y=0;
                    for(int l=0;l<3;l++){
                        x|=uint64_t(project<2>(seed[lane*3+l]))<<(l*16);
                        if(lane<15)y|=uint64_t(project<2>(seed[(lane+32)*3+l]))<<(l*16);
                    }
                    st.hit=!contains47(s,x,y,lane);
                }
            }else{
                if constexpr(P==2)if(n==47){
                    int match=known47(s,known,rows,lane);
                    if(match>=0){
                        if(plan.returns){
                            if(!lane && returned!=match)atomicOr(plan.returns+match/32,1u<<(match%32));
                            returned=match;
                        }else returned=max(returned,match);
                        st.known++;
                        continue;
                    }
                }
                st.hit=1;
            }
        }
    }
    for(int i=lane;i<n*3;i+=32)output[id*192+i]=s.f[i%3][i/3];
    if(plan.cursor && P!=2 && n<=47)st.hit=1;
    st.n=n;
    if(!lane){
        // The final catalogue row may be a selected graph representative
        // absent from the raw history. Report it whenever actually revisited.
        if(sample && returned>=0)atomicMax(sample,returned);
        if(plan.cursor)plan.cursor[id]={rng,changed,other};
        stats[id]=st;
    }
}

// One warp per bucket selects a low-rank restart and a spread sample.
// Every unfiltered hit is emitted independently, at most once per walk.
__global__ void compact(const WalkStats *stats,int count,int *index){
    int lane=threadIdx.x%32,id=blockIdx.x*blockDim.x+threadIdx.x;
    int groups=min(16,(count+31)/32);
    if(id<groups*32){
        int best=INT_MAX;
        for(int k=id;k<count;k+=groups*32)
            if(stats[k].n>47)best=min(best,stats[k].n*65536+k);
        best=__reduce_min_sync(~0u,best);
        if(!lane)index[1+id/32]=best;
    }
    if(id<count && stats[id].hit==1)index[33+atomicAdd(index,1)]=id;
}
__global__ void gather(const Form *state,const WalkStats *stats,int count,Form *output,int *index){
    int slot=blockIdx.x;
    if(slot>=32+index[0])return;
    int id;
    if(slot<16)id=slot<min(16,(count+31)/32) && index[1+slot]!=INT_MAX?index[1+slot]%65536:-1;
    else if(slot<32)id=((slot-16)*count/16+(slot%4))%count;
    else id=index[1+slot];
    if(id>=0 && (slot>=32 || stats[id].n>47)){
        for(int h=threadIdx.x;h<3*stats[id].n;h+=blockDim.x)
            output[192*slot+h]=state[192*id+h];
    }else id=-1;
    __syncthreads();
    if(!threadIdx.x)index[1+slot]=id;
}

#include "discovery_walk_plan.cuh"
