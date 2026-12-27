#include "export.h"
namespace {
// Each half enumerates one or two complete triples of coefficient changes.
// Return both modular signatures and exact deltas for a deterministic host join.
__device__ int changedTerm(const int* f, int n, int hit, int code, int jump) {
    int d[5]={0,1,-1,jump,-jump};
    int i=n>>8, j=n/16%16, k=n%16;
    return (f[i]+(i==(hit>>8)?d[code%5]:0))*
           (f[16+j]+(j==(hit/16%16)?d[code/5%5]:0))*
           (f[32+k]+(k==hit%16?d[code/25]:0));
}
__global__ void blockHalves(const int* f,const int* r,int products,int d,int jump,int a,int b,int* out) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=31250)return;
    int side=row/15625,code=row%15625;
    int* dst=out+3*row;
    dst[0]=-1;
    if(side && products==3 && code>=125)return;
    int x=0,y=0;
    for(int t=2*side;t<2*side+2 && t<products;t++,code/=125) {
        const int* p=f+t*48;
        int choice=code%125;
        int delta[5]={0,1,-1,jump,-jump};
        for(int l=0;l<3;l++) {
            int j=16*l+((a>>(8-4*l))&15);
            int v=p[j]+delta[choice%5];
            if(abs(v)>(l==2?64*d:d))return;
            if(!v) {
                bool any=false;
                for(int i=16*l;i<16*(l+1);i++)any|=i!=j && p[i]!=0;
                if(!any)return;
            }
            choice/=5;
        }
        x+=changedTerm(p,a,a,code%125,jump)-changedTerm(p,a,a,0,jump);
        y+=changedTerm(p,b,a,code%125,jump)-changedTerm(p,b,a,0,jump);
    }
    if(side){x=r[a]-x;y=r[b]-y;}
    // A residue modulo 385 simultaneously checks 5, 7 and 11.
    dst[0]=(x%385+385)%385+385*((y%385+385)%385);
    dst[1]=x;dst[2]=y;
}
__global__ void blockScores(const int* f,const int* r,int products,int jump,int hit,const int* ids,long long* costs){
    int lane=threadIdx.x,miss=0,extra=0;
    long long sq=0;
    for(int n=lane;n<4096;n+=256){
        int v=r[n];
        if((n>>8)==(hit>>8)||(n/16%16)==(hit/16%16)||n%16==hit%16) {
            for(int t=0;t<products;t++){
                int pair=ids[2*blockIdx.x+t/2], code=t%2?pair/125:pair%125;
                const int* p=f+t*48;
                v+=changedTerm(p,n,hit,0,jump)-changedTerm(p,n,hit,code,jump);
            }
        }
        int i=n>>8,j=n/16%16,k=n%16;
        bool target=i%4==j/4 && j%4==k/4 && k%4==i/4;
        miss+=v!=0 && target; extra+=v!=0 && !target;
        sq+=(long long)v*v;
    }
    __shared__ long long sum[3][256];
    sum[0][lane]=miss;sum[1][lane]=extra;sum[2][lane]=sq;
    for(int t=128;t;t/=2){
        __syncthreads();
        if(lane<t)for(int j=0;j<3;j++)sum[j][lane]+=sum[j][lane+t];
    }
    if(!lane)for(int j=0;j<3;j++)costs[3*blockIdx.x+j]=sum[j][0];
}
}

extern "C" EXPORT int rank_blocks(const int* f,const int* r,int products,int d,int jump,
        int a,int b,int* halves,const int* ids,int count,long long* scores,float* ms) {
    if(!f||!r||!ms||products<3||products>4||d<1||d>16||jump<2||jump>16||
        (unsigned)a>=4096||(unsigned)b>=4096||count<0||count>2048||
        (count?(!ids||!scores):!halves))return -1;
    for(int i=0;i<2*count;i++)if((unsigned)ids[i]>=15625)return -2;
    Buffer<int> g,e,batch;
    Buffer<long long> out;
    TimerEvent begin,end;
    CHECK_CUDA(g.allocate(products*48));CHECK_CUDA(e.allocate(4096));
    CHECK_CUDA(batch.allocate(count?2*count:3*31250));
    if(count){CHECK_CUDA(out.allocate(3*count));}
    CHECK_CUDA(cudaEventCreate(&begin.handle));CHECK_CUDA(cudaEventCreate(&end.handle));
    CHECK_CUDA(cudaEventRecord(begin.handle));
    CHECK_CUDA(cudaMemcpy(g.data,f,products*48*sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(e.data,r,4096*sizeof(int),cudaMemcpyHostToDevice));
    if(count){
        CHECK_CUDA(cudaMemcpy(batch.data,ids,2*count*sizeof(int),cudaMemcpyHostToDevice));
        blockScores<<<count,256>>>(g.data,e.data,products,jump,a,batch.data,out.data);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(scores,out.data,3*count*sizeof(long long),cudaMemcpyDeviceToHost));
    }else{
        blockHalves<<<(31250+255)/256,256>>>(g.data,e.data,products,d,jump,a,b,batch.data);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(halves,batch.data,3*31250*sizeof(int),cudaMemcpyDeviceToHost));
    }
    CHECK_CUDA(cudaEventRecord(end.handle));CHECK_CUDA(cudaEventSynchronize(end.handle));
    CHECK_CUDA(cudaEventElapsedTime(ms,begin.handle,end.handle));
    return 0;
}
