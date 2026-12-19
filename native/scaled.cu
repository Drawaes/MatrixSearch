#include <cuda_runtime.h>
#include <mutex>

// One warp per output coordinate of a leg. The signed input sums to
// zero modulo two. All corrections are even, including at higher digits.
namespace {
__device__ int cost(int x,int mask) {
    int v=x&mask;
    return v ? 16+min(v,mask+1-v) : 0;
}

__global__ void repair(signed char* batch,int* scores,int rank,int q,int sweeps,int offset) {
    __shared__ signed char f[64*48];
    __shared__ unsigned char e[4096];
    __shared__ int total;
    int n=rank*48,t=threadIdx.x,i=t/32,l=t%32,mask=2*q-1;
    auto x=batch+blockIdx.x*n;
    if(!t) total=0;
    for(int j=t;j<n;j+=512) f[j]=x[j];
    __syncthreads();
    for(int h=t;h<4096;h+=512){
        int a=h>>8,b=h/16%16,c=h%16;
        int r=(a%4==b/4 && b%4==c/4 && c%4==a/4)?q:0;
        for(int j=0;j<n;j+=48)r-=f[j+a]*f[j+16+b]*f[j+32+c];
        e[h]=r&mask;
    }
    __syncthreads();
    // Each coordinate has disjoint residual support. Compare the two
    // signed steps and the top bit of the current residue ring.
    for(int pass=0;pass<sweeps;pass++)
    for(int p=0;p<rank;p++)
    for(int ax=0;ax<3;ax++){
        int term=48*((p+offset+blockIdx.x+pass)%rank),axis=(ax+pass+blockIdx.x)%3;
        int u=term+16*axis+i,v=term+16*((axis+1)%3),w=term+16*((axis+2)%3);
        int a=0,b=0,c=0;
        #pragma unroll
        for(int j=l;j<256;j+=32){
            int h=axis==0?256*i+j:axis==1?256*(j%16)+16*i+j/16:16*j+i;
            int d=f[v+j/16]*f[w+j%16],r=e[h],z=cost(r,mask);
            a+=z-cost(r-2*d,mask);
            b+=z-cost(r+2*d,mask);
            c+=z-cost(r-q*d,mask);
        }
        for(int s=16;s;s/=2){
            a+=__shfl_xor_sync(0xffffffff,a,s);
            b+=__shfl_xor_sync(0xffffffff,b,s);
            c+=__shfl_xor_sync(0xffffffff,c,s);
        }
        int delta=max(max(a,b),c)<=0?0:(c>max(a,b)?q:(a>b?2:-2));
        if(delta){
            if(!l)f[u]=((f[u]+delta+q)&mask)-q;
            for(int j=l;j<256;j+=32){
                int h=axis==0?256*i+j:axis==1?256*(j%16)+16*i+j/16:16*j+i;
                e[h]=(e[h]-delta*f[v+j/16]*f[w+j%16])&mask;
            }
        }
        __syncthreads();
    }
    int bad=0;
    for(int h=t;h<4096;h+=512) bad+=e[h]!=0;
    atomicAdd(&total,bad);
    for(int j=t;j<n;j+=512)x[j]=f[j];
    __syncthreads();
    if(!t)scores[blockIdx.x]=total;
}
}

#define CHECK(x) do{auto rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
extern "C" __declspec(dllexport) int scaled_repair(signed char* data,int* result,int r,int count,int q,int sweeps,int seed,float* ms){
    if(!data||!result||!ms||r<1||r>64||count<1||count>4096||(q!=2&&q!=4&&q!=8)||sweeps<0||sweeps>16||seed<0)
        return int(cudaErrorInvalidValue);
    static std::mutex gate;
    std::lock_guard<std::mutex> lock(gate);
    static signed char* buffer=nullptr;
    static int* scores=nullptr;
    static cudaEvent_t start=nullptr,end=nullptr;
    if(!buffer)CHECK(cudaMalloc(&buffer,4096*64*48));
    if(!scores)CHECK(cudaMalloc(&scores,4096*sizeof(int)));
    if(!start)CHECK(cudaEventCreate(&start));
    if(!end)CHECK(cudaEventCreate(&end));
    size_t bytes=size_t(count)*r*48;
    CHECK(cudaMemcpy(buffer,data,bytes,cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(start));
    repair<<<count,512>>>(buffer,scores,r,q,sweeps,seed%r);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    CHECK(cudaEventElapsedTime(ms,start,end));
    CHECK(cudaMemcpy(data,buffer,bytes,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(result,scores,count*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}
