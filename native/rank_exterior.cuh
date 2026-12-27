#include "export.h"
namespace {
// With X,Y,Z three contractions of the same mode, one product contributes
// a 3x3 skew matrix tensored with a rank-one matrix. Its rank is at most two.
__global__ void exteriorTest(const int* slices, const int* slots, int rank, int k, int* result) {
    __shared__ int matrix[48*48], row[48], column[48], pivot;
    int tid = threadIdx.x;
    const int* group = slots+blockIdx.x*k;
    for (int axis=0;axis<3;axis++) {
        for(int n=tid;n<48*48;n+=256) {
            int i=n/48, j=n%48, a=i/16, b=j/16, value=0;
            if(a!=b) {
                int l=3-a-b;
                const int* p=slices+axis*(rank+1)*768+l*256+(i%16)*16+j%16;
                value=p[rank*768];
                for(int t=0;t<k;t++) value+=p[group[t]*768];
                if((a+1)%3!=b) value=-value;
            }
            matrix[n]=value%groupPrime;
        }
        __syncthreads();
        int found=0;
        for(int c=0;c<48 && found+48-c>2*k;c++) {
            if(!tid) {
                int r=0;
                while(r<48 && matrix[48*r+c]==0) ++r;
                pivot=r;
            }
            __syncthreads();
            int r=pivot;
            if(r<48 && ++found>2*k) {
                if(!tid) result[blockIdx.x]=axis+1;
                return;
            }
            if(r<48 && tid<48) {
                row[tid]=matrix[48*r+tid]; column[tid]=matrix[48*tid+c];
            }
            __syncthreads();
            if(r<48) {
                for(int n=tid;n<48*48;n+=256) {
                    int i=n/48, j=n%48;
                    if(j>c) matrix[n]=(int)(((long long)row[c]*matrix[n]-(long long)column[i]*row[j])%groupPrime);
                }
            }
            __syncthreads();
        }
    }
    if(!tid) result[blockIdx.x]=0;
}
}

extern "C" EXPORT int rank_exterior(const int* slices,const int* slots,int rank,int k,
                                                   int count,int* result,float* ms) {
    if(!slices || !slots || !result || !ms || rank<1 || rank>48 || k<1 || k>23 || count<1 || count>32768) return -1;
    for(int i=0;i<count*k;i++) if((unsigned)slots[i]>=(unsigned)rank) return -2;
    Buffer<int> a,b,c;
    TimerEvent begin,end;
    int len=(rank+1)*2304;
    CHECK_CUDA(a.allocate(len)); CHECK_CUDA(b.allocate(count*k)); CHECK_CUDA(c.allocate(count));
    CHECK_CUDA(cudaEventCreate(&begin.handle)); CHECK_CUDA(cudaEventCreate(&end.handle));
    CHECK_CUDA(cudaEventRecord(begin.handle));
    CHECK_CUDA(cudaMemcpy(a.data,slices,len*sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b.data,slots,count*k*sizeof(int),cudaMemcpyHostToDevice));
    exteriorTest<<<count,256>>>(a.data,b.data,rank,k,c.data);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(result,c.data,count*sizeof(int),cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(end.handle)); CHECK_CUDA(cudaEventSynchronize(end.handle));
    CHECK_CUDA(cudaEventElapsedTime(ms,begin.handle,end.handle));
    return 0;
}
