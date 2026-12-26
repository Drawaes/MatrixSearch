#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>
#include <map>
#include "discovery_walk.cuh"

// Form [B (columnwise Kronecker) C | T]. Each thread owns one row.
// After eliminating the first r columns count pivots in the last 16.
template<int P, bool cyclic=false> __global__ void defect(const unsigned char *input,int *result,int r){
    __shared__ unsigned char m[64][256];
    __shared__ int pivot[64],errors;
    int i=threadIdx.x,b=i/16,c=i%16;
    int axis=cyclic?blockIdx.y:0;
    int ia=16*axis,ib=16*((axis+1)%3),ic=16*((axis+2)%3);
    auto src=input+blockIdx.x*r*48;
    if(!i)errors=0;
    if(i<64)pivot[i]=256;
    // Reuse each pair coefficient for all sixteen slices while it is in
    // a register. Even at p=101 each accumulator is at most 48*100*100.
    unsigned sums[16]={};
    for(int t=0;t<r;t++){
        unsigned value=(src[48*t+ib+b]*src[48*t+ic+c])%P;
        m[t][i]=value;
        #pragma unroll
        for(int a=0;a<16;a++)sums[a]+=value*src[48*t+ia+a];
    }
    int bad=0;
    #pragma unroll
    for(int a=0;a<16;a++){
        unsigned target=b%4==c/4 && a==4*(c%4)+b/4;
        m[r+a][i]=target;
        bad+=sums[a]%P!=target;
    }
    __syncthreads();
    for(int shift=16;shift;shift>>=1)bad+=__shfl_down_sync(~0u,bad,shift);
    if(!(i&31))atomicAdd(&errors,bad);
    bool live=true;
    int d=0;
    for(int k=0;k<r+16;k++){
        // Every column has a separate pivot slot. The barrier publishes both
        // the pivot and the preceding elimination. Pivot rows never change.
        int a=m[k][i];
        unsigned mask=__ballot_sync(~0u,live && a);
        if(!(i&31) && mask)atomicMin(pivot+k,i+__ffs(mask)-1);
        __syncthreads();
        int j=pivot[k];
        if(j==256)continue;
        d+=k>=r;
        if(i==j)live=false;
        if(live && a){
            int u=m[k][j];
            for(int t=k+1;t<r+16;t++)
                m[t][i]=(m[t][i]*u+P*P-a*m[t][j])%P;
        }
    }
    if(!i)result[cyclic?3*blockIdx.x+axis:blockIdx.x]=d+32*errors;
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
extern "C" __declspec(dllexport) int defect_host_alloc(void **ptr,size_t bytes){
    if(!ptr || !bytes)return -1;
    auto rc=cudaHostAlloc(ptr,bytes,cudaHostAllocPortable);
    // The caller can still submit a pageable buffer after allocation failure.
    if(rc==cudaErrorMemoryAllocation)cudaGetLastError();
    return int(rc);
}
extern "C" __declspec(dllexport) int defect_host_free(void *ptr){
    return int(cudaFreeHost(ptr));
}

// One ABC input per proposal, three adjacent (errors << 5 | defect) scores.
// The legacy discover entry point still scores one orientation per input.
extern "C" __declspec(dllexport) int discover_defect3(int p,int rank,int count,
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
    #define DEFECT3(P) case P: defect<P,true><<<grid,256>>>((const unsigned char*)w.input.ptr,w.scores.ptr,rank);break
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
extern "C" __declspec(dllexport) int discover_walk(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,void *input,void *out,int *stats,float *ms,
        int *index,const uint64_t *known){
    if(mode<Start || mode>Reinforce || !index || steps>1024)return -1;
    return runWalk(p,rank,limit,steps,0,count,seeds,random,input,out,stats,ms,mode,index,known);
}

// Binary quotient walks refresh the exact 47-term catalogue each segment.
// index[count+33] identifies one actual return, or -1 when none occurred.
extern "C" __declspec(dllexport) int discover_walk_binary(int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,void *input,void *out,int *stats,float *ms,
        int *index,const uint64_t *known,int rows){
    if(mode<Start || mode>Reinforce || !index || steps>1024 || rows<48 || rows>INT_MAX/48)return -1;
    return runWalk(2,rank,limit,steps,0,count,seeds,random,input,out,stats,ms,mode,index,known,rows);
}

extern "C" __declspec(dllexport) int discover(int p,int rank,int limit,int steps,int paired,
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
    #define SCORE(P) case P: defect<P><<<count,256>>>((unsigned char*)w.input.ptr,w.scores.ptr,rank);break
    switch(p){SCORE(3);SCORE(5);SCORE(7);SCORE(101);default:return -3;}
    rc=w.finish(ms);if(rc)return rc;
    CHECK(cudaMemcpy(stats,w.scores.ptr,size_t(count)*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}
