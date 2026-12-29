#include "export.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>
#include <map>
#include "discovery_walk.cuh"

namespace {
// Lanes hold K - value instead of the value, which turns an elimination step into one
// multiply-add per word: z += e * y. Each pivot adds at most (P-1)^2 to a lane, so byte
// lanes (P<=7) are reduced every Group pivots and halfword lanes (P=101) every 6.
// Lift * P keeps Top - z nonnegative up to the bound.
template<int P> constexpr int Lanes=P<=7?4:2;
template<int P> constexpr int Words=64/Lanes<P>;
template<int P> constexpr int K=P-1;
template<int P> constexpr int Group=P==3?32:P==5?14:6;
template<int P> constexpr int Lift=P==3?44:P==5?46:P==7?31:597;
template<int P> constexpr int Top=K<P>+Lift<P>*P;
// Residue of a scalar: floor(x / P) == __umulhi(x, Ceil<P>) for every x below 2^32 / (Ceil * P - 2^32).
template<int P> constexpr unsigned Ceil=P==3?0x55555556u:P==5?0x33333334u:P==7?0x24924925u:42524429u;
// Residue of a 16-bit lane pair: x - P * ((x * Magic) >> Shift) is exact up to Top.
template<int P> constexpr int Magic=P==3?171:P==5?205:P==7?293:41528;
template<int P> constexpr int Shift=P==3?9:P==5?10:P==7?11:22;
// Rows per thread at launch time.
template<int P> constexpr int Rows=2;

template<int P> __device__ inline int mod(unsigned x){ return int(x-P*__umulhi(x,Ceil<P>)); }

// The value a lane z stands for.
template<int P> __device__ inline int value(int z){ return mod<P>(unsigned(Top<P>-z)); }

// Reduce every lane below K. Every intermediate stays nonnegative and below Top, so no
// lane borrows or carries. Byte lanes go as pairs 0/2 and 1/3 with a shift-magic quotient
// that fits 16 - Shift bits; halfword lanes use the 32-bit reciprocal.
template<int P> __device__ inline unsigned reduce(unsigned z){
    if constexpr(4==Lanes<P>){
        constexpr unsigned high=Top<P>*0x00010001u,low=((1u<<(16-Shift<P>))-1u)*0x00010001u,lift=Lift<P>*P*0x00010001u;
        unsigned a=z&0x00FF00FFu,b=(z>>8)&0x00FF00FFu;
        a=((high-a)*Magic<P> >>Shift<P>)&low;
        b=((high-b)*Magic<P> >>Shift<P>)&low;
        a=(a*P+(z&0x00FF00FFu)-lift)&0x00FF00FFu;
        return a|((b*P+(z>>8&0x00FF00FFu)-lift)<<8)&0xFF00FF00u;
    }else{
        unsigned w=unsigned(Top<P>)*0x00010001u-z,q=__umulhi(w&0xFFFFu,Ceil<P>)|__umulhi(w>>16,Ceil<P>)<<16;
        return z+q*P-unsigned(Lift<P>*P)*0x00010001u;
    }
}

// The lane pairs of reduce() applied to whole words, for inputs up to Top.
template<int P> __device__ inline unsigned pairs(unsigned z){
    constexpr unsigned low=((1u<<(16-Shift<P>))-1u)*0x00010001u;
    unsigned a=z&0x00FF00FFu,b=z>>8&0x00FF00FFu;
    a=(a-((a*Magic<P> >>Shift<P>)&low)*P)&0x00FF00FFu;
    b=(b-((b*Magic<P> >>Shift<P>)&low)*P)&0x00FF00FFu;
    return __byte_perm(a,b,0x6420);
}

// Pivot row entries reduced and scaled by the inverse of the pivot entry: reduce, then
// value * inverse is at most K*K, which the same division still handles exactly.
template<int P> __device__ inline unsigned normalize(unsigned z,int inverse){
    if constexpr(4==Lanes<P>)return pairs<P>(pairs<P>(unsigned(Top<P>)*0x01010101u-z)*unsigned(inverse));
    else return unsigned(mod<P>(unsigned(value<P>(z&0xFFFF)*inverse)))|unsigned(mod<P>(unsigned(value<P>(z>>16)*inverse)))<<16;
}

}

// Form [B (columnwise Kronecker) C | T] over F_P: 256 rows and at most 64 columns. After
// eliminating the first r columns count pivots in the last 16. Thread t keeps rows
// t + s*T in registers, R per thread and Lanes entries per word. Column k elects the
// lowest live row with a nonzero entry, the warp of that row publishes it reduced and
// normalized, and every other row then takes one multiply-add per remaining word. The
// kernel is issue bound, so most of the gain comes from one multiply-add per word and little else.
template<int P,int R=Rows<P>,bool cyclic=false> __global__ void __launch_bounds__(256/R) defect(const unsigned char *input,int *result,int r){
    constexpr int T=256/R,L=Lanes<P>,W=Words<P>,bits=32/L;
    constexpr unsigned unit=L==4?0x01010101u:0x00010001u,lanemask=L==4?0xFFu:0xFFFFu,kunit=K<P>*unit;
    // The A slices reduced modulo P: byte lanes for P=3, whose sums stay below 256, halfwords otherwise.
    constexpr int entry=P==3?4:2,width=32/entry,per=16/entry;
    __shared__ __align__(16) struct {unsigned raw[32],prow[32],atab[48*per];int pivot[2],errors,inv[P],pinv;} sh;
    unsigned *const raw=sh.raw,*const prow=sh.prow,*const atab=sh.atab;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const int axis=cyclic?blockIdx.y:0,ia=16*axis,ib=16*((axis+1)%3),ic=16*((axis+2)%3);
    const unsigned char *src=input+blockIdx.x*r*48;
    if(!tid){sh.errors=0;sh.pivot[0]=sh.pivot[1]=256;}
    for(int i=tid+1;i<P;i+=T){int x=1;while(x*i%P!=1)x++;sh.inv[i]=x;}
    for(int i=tid;i<r*per;i+=T){
        int t=i/per,q=i%per,word=0;
        for(int l=0;l<entry;l++)word|=mod<P>(src[48*t+ia+entry*q+l])<<width*l;
        atab[i]=word;
    }
    __syncthreads();
    unsigned z[R][32],acc[R][8],pack[R];
    int b[R],c[R],m=0;
    #pragma unroll
    for(int s=0;s<R;s++){
        b[s]=(tid+s*T)>>4;c[s]=(tid+s*T)&15;pack[s]=0;
        #pragma unroll
        for(int q=0;q<8;q++)acc[s][q]=0;
        // A row with a target column keeps lane col%L of its word one below K. Written,
        // never read back: a read here makes clang keep the whole array in local memory.
        int col=r+4*(c[s]%4)+b[s]/4;
        #pragma unroll
        for(int q=0;q<W;q++)z[s][q]=kunit-(b[s]%4==c[s]/4&&q==col/L?1u<<bits*(col%L):0u);
    }
    for(int t=0;t<r;t++){
        int v[R];unsigned nz=0;
        #pragma unroll
        for(int s=0;s<R;s++){
            unsigned x=src[48*t+ib+b[s]]*src[48*t+ic+c[s]];
            v[s]=mod<P>(x);nz|=unsigned(v[s]);
            pack[s]|=unsigned(K<P>-v[s])<<bits*(t%L);
        }
        // Most entries are zero on real data, so a warp usually skips the sums as a whole.
        if(__any_sync(~0u,nz)){
            unsigned aw[8]={};
            #pragma unroll
            for(int h=0;h<per/4;h++){
                uint4 a=*reinterpret_cast<const uint4*>(atab+t*per+4*h);
                aw[4*h]=a.x;aw[4*h+1]=a.y;aw[4*h+2]=a.z;aw[4*h+3]=a.w;
            }
            // For P=3 value * A is at most 4 per term, so byte lanes hold a whole batch.
            #pragma unroll
            for(int s=0;s<R;s++){
                #pragma unroll
                for(int q=0;q<per;q++)acc[s][q]+=v[s]*aw[q];
            }
        }
        if constexpr(P==101)if(t%5==4||t==r-1){
            // A lane holds at most 100 + 5 * 100 * 100 before it must be reduced.
            #pragma unroll
            for(int s=0;s<R;s++){
                #pragma unroll
                for(int q=0;q<8;q++)acc[s][q]=reduce<P>(acc[s][q]);
            }
        }
        if(t%L==L-1||t==r-1){
            // A partial last word leaves its other lanes, the first target columns, as initialized.
            unsigned filled=t%L==L-1?~0u:(1u<<bits*(t%L+1))-1u;
            switch(m){
                #define PACK(i) case i:if constexpr(i<W){for(int s=0;s<R;s++){z[s][i]=(z[s][i]&~filled)|pack[s];pack[s]=0;}}break;
                PACK(0)PACK(1)PACK(2)PACK(3)PACK(4)PACK(5)PACK(6)PACK(7)PACK(8)PACK(9)PACK(10)PACK(11)PACK(12)PACK(13)PACK(14)PACK(15)
                PACK(16)PACK(17)PACK(18)PACK(19)PACK(20)PACK(21)PACK(22)PACK(23)PACK(24)PACK(25)PACK(26)PACK(27)PACK(28)PACK(29)PACK(30)PACK(31)
                #undef PACK
            }
            m++;
        }
    }
    int bad=0;
    #pragma unroll
    for(int s=0;s<R;s++){
        bool sel=b[s]%4==c[s]/4;
        int a0=4*(c[s]%4)+b[s]/4;
        if constexpr(P==3){
            // Entries 0 and 2 of a word share the even 16-bit lanes, 1 and 3 the odd ones.
            #pragma unroll
            for(int q=0;q<4;q++){
                unsigned lo=acc[s][q]&0x00FF00FFu,hi=acc[s][q]>>8&0x00FF00FFu;
                lo-=3*(((lo*171)>>9)&0x007F007Fu);hi-=3*(((hi*171)>>9)&0x007F007Fu);
                #pragma unroll
                for(int i=0;i<4;i++)bad+=int((i&1?hi:lo)>>16*(i>>1)&0xFFFFu)!=(sel&&4*q+i==a0);
            }
        }else{
            #pragma unroll
            for(int a=0;a<16;a++)bad+=mod<P>(acc[s][a/2]>>16*(a%2)&0xFFFFu)!=(sel&&a==a0);
        }
    }
    unsigned total=__reduce_add_sync(~0u,unsigned(bad));
    if(!lane)atomicAdd(&sh.errors,total);

    // Two pivot slots alternate. Thread 0 clears the slot of the next column after every
    // thread has read it in the previous step, which the second barrier guarantees.
    unsigned alive=(1u<<R)-1;
    int d=0,pivots=0;
    for(m=0;m<W;m++){
        unsigned cur[R];
        if(!m){
            #pragma unroll
            for(int s=0;s<R;s++)cur[s]=z[s][0];
        }

        #pragma unroll
        for(int l=0;l<L;l++){
            int k=m*L+l;
            // Lanes past the last column hold K, so they elect nobody and change nothing.
            int e[R];unsigned mine=256;
            #pragma unroll
            for(int s=0;s<R;s++){
                e[s]=value<P>(cur[s]>>bits*l&lanemask);
                if(!(alive>>s&1)||!e[s])e[s]=0;
                else{int row=tid+s*T;if(row<mine)mine=row;}
            }
            // Every lane offers its own candidate: cheaper than a warp reduction plus electing a speaker.
            atomicMin(&sh.pivot[k&1],mine);
            __syncthreads();
            int j=sh.pivot[k&1];
            if(!tid)sh.pivot[(k+1)&1]=256;
            int owner=j%T,slot=j/T;
            bool hit=j!=256;
            if(hit&&warp==owner>>5){
                // The owner's warp shares out the row, so one thread never reduces 64 lanes.
                if(lane==(owner&31)){
                    alive&=~(1u<<slot);
                    // Constant indices only: a rolled loop would move z to local memory.
                    #pragma unroll
                    for(int i=0;i<R;i++)if(slot==i){
                        #pragma unroll
                        for(int w=0;w<W;w++)raw[w]=z[i][w];
                        raw[m]=cur[i];sh.pinv=sh.inv[e[i]];
                    }
                }
                __syncwarp();
                for(int w=lane;w<W;w+=32)prow[w]=normalize<P>(raw[w],sh.pinv);
            }
            __syncthreads();
            // Without a pivot every multiplier is zero, so the update is a no-op.
            pivots+=hit;d+=hit&&k>=r;
            if(!hit){
                #pragma unroll
                for(int s=0;s<R;s++)e[s]=0;
            }
            #pragma unroll
            for(int g=W/4-1;g>=0;g--)if(m<4*(g+1)){
                uint4 y=*reinterpret_cast<const uint4*>(prow+4*g);
                #pragma unroll
                for(int s=0;s<R;s++){
                    z[s][4*g]+=e[s]*y.x;z[s][4*g+1]+=e[s]*y.y;z[s][4*g+2]+=e[s]*y.z;z[s][4*g+3]+=e[s]*y.w;
                }
            }
            #pragma unroll
            for(int s=0;s<R;s++)cur[s]+=e[s]*prow[m];
            if(hit&&pivots%Group<P> ==0){
                // Earlier words are final. Later ones, and the dead lanes of this group, stay in range.
                #pragma unroll
                for(int g=W/4-1;g>=0;g--)if(m<4*(g+1)){
                    #pragma unroll
                    for(int s=0;s<R;s++){
                        #pragma unroll
                        for(int q=0;q<4;q++)z[s][4*g+q]=reduce<P>(z[s][4*g+q]);
                    }
                }
                #pragma unroll
                for(int s=0;s<R;s++)cur[s]=reduce<P>(cur[s]);
            }
        }
        switch(m){
            #define STEP(i) case i:if constexpr(i<W){for(int s=0;s<R;s++){z[s][i]=cur[s];if constexpr(i<W-1)cur[s]=z[s][i+1];}}break;
            STEP(0)STEP(1)STEP(2)STEP(3)STEP(4)STEP(5)STEP(6)STEP(7)STEP(8)STEP(9)STEP(10)STEP(11)STEP(12)STEP(13)STEP(14)STEP(15)
            STEP(16)STEP(17)STEP(18)STEP(19)STEP(20)STEP(21)STEP(22)STEP(23)STEP(24)STEP(25)STEP(26)STEP(27)STEP(28)STEP(29)STEP(30)STEP(31)
            #undef STEP
        }
    }
    if(!tid)result[cyclic?3*blockIdx.x+axis:blockIdx.x]=d+32*sh.errors;
}

// One block per proposal (and axis), 256/R threads.
template<int P,bool cyclic> static void launchDefect(dim3 grid,const unsigned char *input,int *scores,int rank){
    defect<P,Rows<P>,cyclic><<<grid,256/Rows<P> >>>(input,scores,rank);
}

template<class T> struct Buffer{
    T *ptr=nullptr;
    size_t capacity=0;
    ~Buffer(){if(ptr)cudaFree(ptr);}
    cudaError_t reserve(size_t n){
        if(n<=capacity)return cudaSuccess;
        if(ptr){
            auto err=cudaFree(ptr);
            if(err!=cudaSuccess)return err;
            ptr=nullptr;capacity=0;
        }
        auto err=cudaMalloc(&ptr,n*sizeof(T));
        if(err==cudaSuccess)capacity=n;
        return err;
    }
};

#define CHECK(x) do{auto err=(x);if(err!=cudaSuccess)return int(err);}while(0)
struct Workspace{
    Buffer<Form> input,state,packed;
    Buffer<int> scores,index;
    Buffer<WalkStats> stats;
    Buffer<uint64_t> known;
    cudaEvent_t begin=nullptr,end=nullptr,upload=nullptr;
    int count=0,p=0;
    ~Workspace(){
        if(begin)cudaEventDestroy(begin);
        if(end)cudaEventDestroy(end);
        if(upload)cudaEventDestroy(upload);
    }
    int start(){
        if(!begin)CHECK(cudaEventCreate(&begin));
        if(!end)CHECK(cudaEventCreate(&end));
        CHECK(cudaEventRecord(begin));
        return 0;
    }
    int finish(float *ms){
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        CHECK(cudaEventElapsedTime(ms,begin,end));
        return 0;
    }
};

// Synchronous calls on a host thread can share allocations and event pairs.
// Keep continuation state separate from the benchmark and defect buffers.
static thread_local std::map<int,Workspace> workspaces;

// The live producer writes directly into these CPU-readable pages. They
// outlive individual CUDA submissions and belong to the caller's buffer.
extern "C" EXPORT int defect_host_alloc(void **ptr,size_t bytes){
    if(!ptr || !bytes)return -1;
    auto rc=cudaHostAlloc(ptr,bytes,cudaHostAllocPortable);
    // The caller can still submit a pageable buffer after allocation failure.
    if(rc==cudaErrorMemoryAllocation)cudaGetLastError();
    return int(rc);
}
extern "C" EXPORT int defect_host_free(void *ptr){
    return int(cudaFreeHost(ptr));
}

// One ABC input per proposal, three adjacent (errors << 5 | defect) scores.
// The legacy discover entry point still scores one orientation per input.
extern "C" EXPORT int discover_defect3(int p,int rank,int count,
        const unsigned char *input,int *scores,float *kernelMs,float *uploadMs){
    if(count<1 || count>65536 || rank<2 || rank>48 || !input || !scores || !kernelMs || !uploadMs)return -1;
    if(p!=3 && p!=5 && p!=7 && p!=101)return -3;
    int device;
    CHECK(cudaGetDevice(&device));
    auto &w=workspaces[device*2];
    size_t forms=size_t(count)*rank*3;
    CHECK(w.input.reserve(forms));
    CHECK(w.scores.reserve(3*count));
    if(!w.upload)CHECK(cudaEventCreate(&w.upload));
    CHECK(cudaEventRecord(w.upload));
    CHECK(cudaMemcpy(w.input.ptr,input,forms*sizeof(Form),cudaMemcpyHostToDevice));
    int rc=w.start();if(rc)return rc;
    dim3 grid(count,3);
    #define DEFECT3(P) case P: launchDefect<P,true>(grid,(const unsigned char*)w.input.ptr,w.scores.ptr,rank);break
    switch(p){DEFECT3(3);DEFECT3(5);DEFECT3(7);DEFECT3(101);}
    #undef DEFECT3
    rc=w.finish(kernelMs);if(rc)return rc;
    CHECK(cudaEventElapsedTime(uploadMs,w.upload,w.begin));
    CHECK(cudaMemcpy(scores,w.scores.ptr,3*count*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}

static int runWalk(int p,int rank,int limit,int steps,int paired,int count,int seeds,unsigned random,
        void *input,void *out,int *stats,float *ms,int mode,int *index,const uint64_t *known,int catalogue=0){
    if(count<1||count>65536||seeds<1||rank<2||limit<rank||limit>64||steps<1||
       (paired!=0 && (paired!=1 || rank%2))||!input||!out||!stats||!ms)return -1;
    int device;
    CHECK(cudaGetDevice(&device));
    auto &w=workspaces[device*2+(mode!=Full)];
    if(mode>=Continue && (w.count!=count || w.p!=p))return -4;
    size_t forms=size_t(seeds)*rank*3;
    CHECK(w.input.reserve(forms));
    CHECK(w.state.reserve(size_t(count)*192));
    CHECK(w.stats.reserve(count));
    CHECK(cudaMemcpy(w.input.ptr,input,forms*sizeof(Form),cudaMemcpyHostToDevice));
    int *sample=nullptr;
    int rows=catalogue?catalogue:48;
    if(mode!=Full){
        CHECK(w.packed.reserve(size_t(count+32)*192));
        CHECK(w.index.reserve(count+34));
        CHECK(cudaMemset(w.index.ptr,0,sizeof(int)));
        if(catalogue){
            sample=w.index.ptr+count+33;
            CHECK(cudaMemset(sample,0xff,sizeof(int)));
        }
        if(p==2 && (mode==Start || catalogue)){
            if(!known)return -1;
            CHECK(w.known.reserve(rows*48));
            CHECK(cudaMemcpy(w.known.ptr,known,rows*48*sizeof(uint64_t),cudaMemcpyHostToDevice));
        }
    }
    int rc=w.start();if(rc)return rc;
    // Bound both dimensions even for long calls through the benchmark ABI.
    for(int64_t base=0;base<steps;base+=1024)
    for(int offset=0;offset<count;offset+=16384){
        int end=offset+16384<count?offset+16384:count;
        #define WALK(P) case P: walk<P><<<(end-offset+3)/4,128>>>(w.input.ptr,w.state.ptr,w.stats.ptr,rank,limit,steps,paired,end,seeds,random+unsigned(base),mode,w.known.ptr,rows,sample,offset,int(base));break
        switch(p){WALK(-1);WALK(0);WALK(2);WALK(3);WALK(5);WALK(7);default:return -2;}
        #undef WALK
        CHECK(cudaGetLastError());
    }
    if(mode!=Full){
        compact<<<(count+127)/128,128>>>(w.stats.ptr,count,w.index.ptr);
        gather<<<count+32,128>>>(w.state.ptr,w.stats.ptr,count,w.packed.ptr,w.index.ptr);
    }
    rc=w.finish(ms);if(rc)return rc;
    if(mode==Full){
        CHECK(cudaMemcpy(out,w.state.ptr,size_t(count)*192*sizeof(Form),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy2D(stats,5*sizeof(int),w.stats.ptr,sizeof(WalkStats),5*sizeof(int),count,cudaMemcpyDeviceToHost));
    }else{
        CHECK(cudaMemcpy(stats,w.stats.ptr,count*sizeof(WalkStats),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(index,w.index.ptr,(count+33+(catalogue!=0))*sizeof(int),cudaMemcpyDeviceToHost));
        if(index[0]<0 || index[0]>count)return -5;
        CHECK(cudaMemcpy(out,w.packed.ptr,size_t(index[0]+32)*192*sizeof(Form),cudaMemcpyDeviceToHost));
        w.count=count;w.p=p;
    }
    return 0;
}

// index = [hit count, 32 sampled walk IDs (-1 if absent), all hit IDs].
// Each occupied output slot has room for 64 terms. Call segments on the
// same thread, starting with mode 1 and continuing with mode 2 or 3.
extern "C" EXPORT int discover_walk(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,void *input,void *out,int *stats,float *ms,
        int *index,const uint64_t *known){
    if(mode<Start || mode>Reinforce || !index || steps>1024)return -1;
    return runWalk(p,rank,limit,steps,0,count,seeds,random,input,out,stats,ms,mode,index,known);
}

// Binary quotient walks refresh the exact 47-term catalogue each segment.
// index[count+33] identifies one actual return, or -1 when none occurred.
extern "C" EXPORT int discover_walk_binary(int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,void *input,void *out,int *stats,float *ms,
        int *index,const uint64_t *known,int rows){
    if(mode<Start || mode>Reinforce || !index || steps>1024 || rows<48 || rows>INT_MAX/48)return -1;
    return runWalk(2,rank,limit,steps,0,count,seeds,random,input,out,stats,ms,mode,index,known,rows);
}

extern "C" EXPORT int discover(int p,int rank,int limit,int steps,int paired,
        int count,int seeds,unsigned random,void *input,void *out,int *stats,float *ms){
    if(steps)return runWalk(p,rank,limit,steps,paired,count,seeds,random,input,out,stats,ms,Full,nullptr,nullptr);
    if(count<1||seeds<1||rank<2||limit<rank||limit>64||rank>48||!input||!stats||!ms)return -1;
    int device;
    CHECK(cudaGetDevice(&device));
    auto &w=workspaces[device*2];
    size_t forms=size_t(count)*rank*3;
    CHECK(w.input.reserve(forms));
    CHECK(w.scores.reserve(count));
    CHECK(cudaMemcpy(w.input.ptr,input,forms*sizeof(Form),cudaMemcpyHostToDevice));
    int rc=w.start();if(rc)return rc;
    #define SCORE(P) case P: launchDefect<P,false>(dim3(count),(const unsigned char*)w.input.ptr,w.scores.ptr,rank);break
    switch(p){SCORE(3);SCORE(5);SCORE(7);SCORE(101);default:return -3;}
    rc=w.finish(ms);if(rc)return rc;
    CHECK(cudaMemcpy(stats,w.scores.ptr,size_t(count)*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}
