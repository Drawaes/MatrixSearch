#include "export.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstring>

#define API extern "C" EXPORT

struct Input { double alpha, beta, sumLogM, stages; };
struct Output { double k, logR, logM, phi; };
static Input* deviceInput = nullptr;
static Output* deviceOutput = nullptr;
static int capacity = 0;
static Input* pinnedInput = nullptr;
static Output* pinnedOutput = nullptr;
static int pinnedCapacity = 0;

__host__ __device__ Output evaluate(Input input, double target) {
    Output result = {0, INFINITY, INFINITY, INFINITY};
    if (input.beta <= 0 || input.alpha / input.beta >= target) return result;
    double lower = 0, upper = 1;
    for (int trial = 0; trial < 50; ++trial) {
        double phi = input.alpha/input.beta + (log(2.0)+input.sumLogM+input.stages*log(6*upper))/(upper*input.beta);
        if (phi < target) break;
        upper *= 2;
    }
    if (upper >= 1125899906842624.0) return result;
    while (upper-lower > 1) {
        double middle = floor((upper+lower)/2);
        double phi = input.alpha/input.beta + (log(2.0)+input.sumLogM+input.stages*log(6*middle))/(middle*input.beta);
        if (phi < target) upper = middle; else lower = middle;
    }
    double extra = input.sumLogM+input.stages*log(6*upper);
    result.k = upper;
    result.logM = 6*upper*input.sumLogM;
    result.logR = upper*input.alpha+result.logM+extra;
    result.phi = (upper*input.alpha+extra+log(2.0))/(upper*input.beta);
    return result;
}

__global__ void scoreKernel(const Input* inputs, Output* outputs, int count, double target) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index < count) outputs[index] = evaluate(inputs[index], target);
}

API int gpu_info(int* major, int* minor, size_t* freeBytes, size_t* totalBytes) {
    cudaDeviceProp properties;
    cudaError_t status = cudaGetDeviceProperties(&properties,0);
    if (status != cudaSuccess) return status;
    *major=properties.major; *minor=properties.minor;
    return cudaMemGetInfo(freeBytes,totalBytes);
}

API int score_batch(const Input* inputs, Output* outputs, int count, double target, float* milliseconds) {
    if (count < 1 || count > 2000000) return -1;
    if (capacity < count) {
        cudaFree(deviceInput); cudaFree(deviceOutput);
        deviceInput=nullptr; deviceOutput=nullptr; capacity=0;
        cudaError_t status = cudaMalloc(&deviceInput,count*sizeof(Input));
        if (status != cudaSuccess) return status;
        status=cudaMalloc(&deviceOutput,count*sizeof(Output));
        if (status != cudaSuccess) return status;
        capacity=count;
    }
    cudaError_t status=cudaMemcpy(deviceInput,inputs,count*sizeof(Input),cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    cudaEvent_t start,stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);
    scoreKernel<<<(count+255)/256,256>>>(deviceInput,deviceOutput,count,target);
    cudaEventRecord(stop); status=cudaEventSynchronize(stop);
    cudaEventElapsedTime(milliseconds,start,stop);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    if (status != cudaSuccess) return status;
    return cudaMemcpy(outputs,deviceOutput,count*sizeof(Output),cudaMemcpyDeviceToHost);
}

API int score_batch_pinned(const Input* inputs, Output* outputs, int count, double target, float* milliseconds) {
    if(count<1||count>2000000)return -1;
    if(pinnedCapacity<count){
        cudaFreeHost(pinnedInput);cudaFreeHost(pinnedOutput);pinnedInput=nullptr;pinnedOutput=nullptr;pinnedCapacity=0;
        cudaError_t status=cudaMallocHost(&pinnedInput,count*sizeof(Input));if(status)return status;
        status=cudaMallocHost(&pinnedOutput,count*sizeof(Output));if(status)return status;
        pinnedCapacity=count;
    }
    std::memcpy(pinnedInput,inputs,count*sizeof(Input));
    int status=score_batch(pinnedInput,pinnedOutput,count,target,milliseconds);
    if(status==0)std::memcpy(outputs,pinnedOutput,count*sizeof(Output));
    return status;
}
