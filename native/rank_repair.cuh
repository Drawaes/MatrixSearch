#include "export.h"
namespace {
__device__ int contribution(const int* p, int i, int j, int k) {
    return p[i]*p[16+j]*p[32+k];
}

// Each block evaluates a replacement of one or two whole products.
__global__ void evaluateRepairs(const int* factors, const int* residual, const int* proposals, long long* costs) {
    const int* p = proposals + blockIdx.x*98;
    const int* a = factors + p[0]*48;
    const int* b = factors + p[1]*48;
    int misses = 0, extra = 0, lane = threadIdx.x;
    long long squared = 0;
    for (int n = lane; n < 4096; n += threads) {
        int i = n >> 8, j = (n >> 4) & 15, k = n & 15;
        int r = residual[n] + contribution(a,i,j,k) - contribution(p+2,i,j,k);
        if (a != b) r += contribution(b,i,j,k) - contribution(p+50,i,j,k);
        bool target = i%4 == j/4 && j%4 == k/4 && k%4 == i/4;
        misses += r != 0 && target;
        extra += r != 0 && !target;
        squared += (long long)r*r;
    }
    __shared__ int m[threads], e[threads];
    __shared__ long long s[threads];
    m[lane] = misses; e[lane] = extra; s[lane] = squared;
    for (int step = threads/2; step; step /= 2) {
        __syncthreads();
        if (lane < step) {
            m[lane] += m[lane+step]; e[lane] += e[lane+step]; s[lane] += s[lane+step];
        }
    }
    if (!lane) {
        costs[blockIdx.x*3] = m[0];
        costs[blockIdx.x*3+1] = e[0];
        costs[blockIdx.x*3+2] = s[0];
    }
}
}

extern "C" EXPORT int rank_repair(const int* f, int rank, const int* residual,
    const int* moves, int count, long long* costs, float* ms) {
    if (!f || !residual || !moves || !costs || !ms || rank < 1 || rank > maxRank ||
        count < 1 || count > 4096) return -1;
    for (int p = 0; p < count; ++p)
        for (int i = 0; i < 2; ++i)
            if ((unsigned)moves[98*p+i] >= (unsigned)rank) return -2;
    Buffer<int> factors, errors, proposals;
    Buffer<long long> scores;
    TimerEvent start, stop;
    CHECK_CUDA(cudaEventCreate(&start.handle));
    CHECK_CUDA(cudaEventCreate(&stop.handle));
    CHECK_CUDA(factors.allocate(rank*48));
    CHECK_CUDA(errors.allocate(4096));
    CHECK_CUDA(proposals.allocate(count*98));
    CHECK_CUDA(scores.allocate(count*3));
    CHECK_CUDA(cudaEventRecord(start.handle));
    CHECK_CUDA(cudaMemcpy(factors.data,f,rank*48*sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(errors.data,residual,4096*sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(proposals.data,moves,count*98*sizeof(int),cudaMemcpyHostToDevice));
    evaluateRepairs<<<count,threads>>>(factors.data,errors.data,proposals.data,scores.data);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(costs,scores.data,count*3*sizeof(long long),cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(stop.handle));
    CHECK_CUDA(cudaEventSynchronize(stop.handle));
    CHECK_CUDA(cudaEventElapsedTime(ms,start.handle,stop.handle));
    return 0;
}
