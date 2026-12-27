#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

#define API extern "C" EXPORT
using Word=unsigned long long;
struct Triple {Word a,b,c;};

__device__ unsigned nextRandom(unsigned& state){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
template<bool Packed> __device__ int nonzero(Word value){if constexpr(Packed)return __popc((unsigned)value);else {int count=0;for(int index=0;index<16;index++)count+=((value>>(4*index))&15)!=0;return count;}}
template<bool Packed> __device__ Word negate(Word value){if constexpr(Packed)return ((value&65535)<<16)|((value>>16)&65535);else{Word result=0;for(int index=0;index<16;index++){int entry=(value>>(4*index))&15;result|=(Word)((-entry)&15)<<(4*index);}return result;}}
template<bool Packed> __device__ bool negative(Word value){if constexpr(Packed){unsigned mask=(unsigned)((value&65535)|(value>>16));return mask&&(((value>>16)>>( __ffs(mask)-1))&1);}else{for(int index=0;index<16;index++){int entry=(value>>(4*index))&15;if(entry)return entry>=8;}return false;}}
template<bool Packed> __device__ Word sum(Word left,Word right,int sign,int bound,bool& allowed){
    if(sign<0)right=negate<Packed>(right);
    if constexpr(Packed){unsigned positiveLeft=left&65535,negativeLeft=(left>>16)&65535,positiveRight=right&65535,negativeRight=(right>>16)&65535;
        allowed=((positiveLeft&positiveRight)|(negativeLeft&negativeRight))==0;
        return ((positiveLeft&~negativeRight)|(positiveRight&~negativeLeft))|((Word)((negativeLeft&~positiveRight)|(negativeRight&~positiveLeft))<<16);
    }else{Word result=0;allowed=true;for(int index=0;index<16;index++){int first=(left>>(4*index))&15,second=(right>>(4*index))&15;if(first>=8)first-=16;if(second>=8)second-=16;int value=first+second;if(value>bound||value< -bound)allowed=false;result|=(Word)(value&15)<<(4*index);}return result;}
}
template<bool Packed> __device__ Word component(Word value,unsigned random){
    int population=nonzero<Packed>(value);if(population==0)return 0;int chosen=random%population;
    for(int index=0;index<16;index++){
        Word part;if constexpr(Packed)part=value&((1ULL<<index)|(1ULL<<(16+index)));else part=value&(15ULL<<(4*index));
        if(part&&chosen--==0)return part;
    }return 0;
}
__device__ Triple rotate(Triple value,int pivot){return pivot==0?value:(pivot==1?Triple{value.b,value.c,value.a}:Triple{value.c,value.a,value.b});}
__device__ Triple unrotate(Triple value,int pivot){return pivot==0?value:(pivot==1?Triple{value.c,value.a,value.b}:Triple{value.b,value.c,value.a});}

template<bool Packed> __global__ void walks(const Triple* initial,Triple* winners,unsigned long long* statistics,int rank,int dimension,int steps,unsigned seed,int bound,bool plus){
    unsigned lane=threadIdx.x&31,walk=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned state=seed^((walk+1)*747796405U)^((lane+1)*2891336453U);if(!state)state=1;
    Triple first=initial[lane],second=initial[lane+32];
    int bestScore=100000000,accepted=0;
    for(int step=0;step<=steps;step++){
        int localRank=(first.a&&first.b&&first.c)+(second.a&&second.b&&second.c);
        int localAdd=nonzero<Packed>(first.a)+nonzero<Packed>(first.b)+nonzero<Packed>(first.c)+nonzero<Packed>(second.a)+nonzero<Packed>(second.b)+nonzero<Packed>(second.c);
        for(int offset=16;offset;offset/=2){localRank+=__shfl_down_sync(0xffffffff,localRank,offset);localAdd+=__shfl_down_sync(0xffffffff,localAdd,offset);}
        int totalRank=__shfl_sync(0xffffffff,localRank,0),totalAdd=__shfl_sync(0xffffffff,localAdd,0);
        int score=totalRank*100000+totalAdd;
        if(score<bestScore){bestScore=score;winners[walk*64+lane]=first;winners[walk*64+lane+32]=second;}
        if(step==steps)break;
        unsigned random=nextRandom(state),shared=__shfl_sync(0xffffffff,random,0);
        if(plus&&(step%128==127)&&totalRank<rank+2){
            unsigned emptyFirst=__ballot_sync(0xffffffff,!(first.a&&first.b&&first.c)),emptySecond=__ballot_sync(0xffffffff,!(second.a&&second.b&&second.c));
            bool sourceSecond=(shared&1)!=0;
            Triple sourceValue=sourceSecond?second:first;
            unsigned active=__ballot_sync(0xffffffff,sourceValue.a&&sourceValue.b&&sourceValue.c);
            unsigned rotated=(active>>(shared%32))|(active<<((32-shared%32)%32));
            int source=(__ffs(rotated)-1+shared%32)%32;
            int destination=emptyFirst?__ffs(emptyFirst)-1:__ffs(emptySecond)-1;
            bool destinationSecond=!emptyFirst;
            Triple donor={__shfl_sync(0xffffffff,sourceValue.a,source),__shfl_sync(0xffffffff,sourceValue.b,source),__shfl_sync(0xffffffff,sourceValue.c,source)};
            if(active&&(emptyFirst||emptySecond)){
                Word part=component<Packed>(donor.a,shared>>5);bool allowed;Word rest=sum<Packed>(donor.a,part,-1,bound,allowed);
                if(rest&&part){
                    if((int)lane==source){if(sourceSecond)second.a=rest;else first.a=rest;}
                    if((int)lane==destination){Triple created={part,donor.b,donor.c};if(destinationSecond)second=created;else first=created;}
                }
            }
        }
        bool selectedSecond=(random&1)!=0;
        Triple value=rotate(selectedSecond?second:first,(shared>>1)%3);
        if(negative<Packed>(value.a)){value.a=negate<Packed>(value.a);value.b=negate<Packed>(value.b);}
        bool active=value.a&&value.b&&value.c;
        unsigned mask=__ballot_sync(0xffffffff,active),matches=0;
        if(active){if constexpr(Packed)matches=__match_any_sync(mask,(unsigned)value.a);else matches=__match_any_sync(mask,value.a);}
        int leader=__ffs(matches)-1,partner=leader>=0?__ffs(matches&~(1U<<leader))-1:-1;
        int safeLeader=leader<0?0:leader,safePartner=partner<0?0:partner;
        Word leaderB=__shfl_sync(0xffffffff,value.b,safeLeader),leaderC=__shfl_sync(0xffffffff,value.c,safeLeader),partnerB=__shfl_sync(0xffffffff,value.b,safePartner),partnerC=__shfl_sync(0xffffffff,value.c,safePartner);
        bool validB,validC;int sign=(shared&16)?1:-1;
        Word changedB=sum<Packed>(leaderB,partnerB,sign,bound,validB),changedC=sum<Packed>(partnerC,leaderC,-sign,bound,validC);
        if(partner>=0&&validB&&validC){if((int)lane==leader){value.b=changedB;accepted++;}if((int)lane==partner)value.c=changedC;}
        if(!(value.a&&value.b&&value.c))value={0,0,0};
        value=unrotate(value,(shared>>1)%3);
        if(selectedSecond)second=value;else first=value;
    }
    for(int offset=16;offset;offset/=2)accepted+=__shfl_down_sync(0xffffffff,accepted,offset);
    if(lane==0){statistics[walk*2]=accepted;statistics[walk*2+1]=bestScore;}
}

API int flip_batch(const Triple* initial,Triple* winners,unsigned long long* statistics,int rank,int dimension,int steps,int count,unsigned seed,int bound,int packed,int plus,float* milliseconds){
    if(count<4||count%4||count>65536||steps<1||steps>8192||rank>62||dimension>16)return -1;
    static Triple* deviceInitial=nullptr;static Triple* deviceWinners=nullptr;static unsigned long long* deviceStatistics=nullptr;
    static int capacity=0;static cudaEvent_t start=nullptr,stop=nullptr;
    cudaError_t status=cudaSuccess;
    if(!deviceInitial){status=cudaMalloc(&deviceInitial,64*sizeof(Triple));if(status)return status;cudaEventCreate(&start);cudaEventCreate(&stop);}
    if(capacity<count){
        cudaFree(deviceWinners);cudaFree(deviceStatistics);deviceWinners=nullptr;deviceStatistics=nullptr;capacity=0;
        status=cudaMalloc(&deviceWinners,count*64*sizeof(Triple));if(status)return status;
        status=cudaMalloc(&deviceStatistics,count*2*sizeof(unsigned long long));if(status)return status;
        capacity=count;
    }
    status=cudaMemcpy(deviceInitial,initial,64*sizeof(Triple),cudaMemcpyHostToDevice);
    cudaEventRecord(start);
    if(status==cudaSuccess){if(packed)walks<true><<<count/4,128>>>(deviceInitial,deviceWinners,deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);else walks<false><<<count/4,128>>>(deviceInitial,deviceWinners,deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);}
    cudaEventRecord(stop);status=cudaEventSynchronize(stop);cudaEventElapsedTime(milliseconds,start,stop);
    if(status==cudaSuccess)status=cudaMemcpy(winners,deviceWinners,count*64*sizeof(Triple),cudaMemcpyDeviceToHost);
    if(status==cudaSuccess)status=cudaMemcpy(statistics,deviceStatistics,count*2*sizeof(unsigned long long),cudaMemcpyDeviceToHost);
    return status;
}

__global__ void selectWinners(const Triple* winners,const unsigned long long* statistics,Triple* selected,int* indices,unsigned long long* summary,int count,unsigned sample){
    __shared__ unsigned long long scores[1024],moves[256];
    __shared__ int candidates[1024],chosen[5];
    unsigned long long bestScores[4]={~0ULL,~0ULL,~0ULL,~0ULL},accepted=0;
    int bestIndices[4]={count,count,count,count};
    for(int index=threadIdx.x;index<count;index+=blockDim.x){
        accepted+=statistics[index*2];
        unsigned long long score=statistics[index*2+1];int candidate=index;
        for(int slot=0;slot<4;slot++)if(score<bestScores[slot]||(score==bestScores[slot]&&candidate<bestIndices[slot])){
            unsigned long long previousScore=bestScores[slot];int previousIndex=bestIndices[slot];
            bestScores[slot]=score;bestIndices[slot]=candidate;score=previousScore;candidate=previousIndex;
        }
    }
    for(int slot=0;slot<4;slot++){scores[threadIdx.x*4+slot]=bestScores[slot];candidates[threadIdx.x*4+slot]=bestIndices[slot];}
    moves[threadIdx.x]=accepted;
    __syncthreads();
    for(int offset=128;offset;offset/=2){if(threadIdx.x<offset)moves[threadIdx.x]+=moves[threadIdx.x+offset];__syncthreads();}
    if(threadIdx.x==0){
        unsigned long long finalScores[4]={~0ULL,~0ULL,~0ULL,~0ULL};int finalIndices[4]={count,count,count,count};
        for(int index=0;index<1024;index++){
            unsigned long long score=scores[index];int candidate=candidates[index];
            for(int slot=0;slot<4;slot++)if(score<finalScores[slot]||(score==finalScores[slot]&&candidate<finalIndices[slot])){
                unsigned long long previousScore=finalScores[slot];int previousIndex=finalIndices[slot];
                finalScores[slot]=score;finalIndices[slot]=candidate;score=previousScore;candidate=previousIndex;
            }
        }
        for(int slot=0;slot<4;slot++)chosen[slot]=indices[slot]=finalIndices[slot];
        chosen[4]=indices[4]=sample%count;summary[0]=moves[0];
    }
    __syncthreads();
    for(int index=threadIdx.x;index<320;index+=blockDim.x)selected[index]=winners[chosen[index/64]*64+index%64];
}

API int flip_device_info(int* multiprocessors,int* maximumThreads){
    cudaDeviceProp properties;cudaError_t status=cudaGetDeviceProperties(&properties,0);
    if(status==cudaSuccess){*multiprocessors=properties.multiProcessorCount;*maximumThreads=properties.maxThreadsPerMultiProcessor;}
    return status;
}

API int flip_batch_selected(const Triple* initial,Triple* winners,int* indices,unsigned long long* summary,int rank,int dimension,int steps,int count,unsigned seed,int bound,int packed,int plus,float* milliseconds){
    if(count<4||count%4||count>65536||steps<1||steps>8192||rank<1||rank>62||dimension<1||dimension>16||bound<1||bound>3)return -1;
    static Triple* deviceInitial=nullptr;static Triple* deviceWinners=nullptr;static Triple* deviceSelected=nullptr;
    static unsigned long long* deviceStatistics=nullptr;static unsigned long long* deviceSummary=nullptr;static int* deviceIndices=nullptr;
    static int capacity=0;static cudaEvent_t start=nullptr,stop=nullptr;
    #define FLIP_CHECK(call) do{cudaError_t error=(call);if(error!=cudaSuccess)return (int)error;}while(0)
    if(!deviceInitial){
        FLIP_CHECK(cudaMalloc(&deviceInitial,64*sizeof(Triple)));FLIP_CHECK(cudaMalloc(&deviceSelected,320*sizeof(Triple)));
        FLIP_CHECK(cudaMalloc(&deviceSummary,sizeof(unsigned long long)));FLIP_CHECK(cudaMalloc(&deviceIndices,5*sizeof(int)));
        FLIP_CHECK(cudaEventCreate(&start));FLIP_CHECK(cudaEventCreate(&stop));
    }
    if(capacity<count){
        FLIP_CHECK(cudaFree(deviceWinners));FLIP_CHECK(cudaFree(deviceStatistics));deviceWinners=nullptr;deviceStatistics=nullptr;capacity=0;
        FLIP_CHECK(cudaMalloc(&deviceWinners,count*64*sizeof(Triple)));FLIP_CHECK(cudaMalloc(&deviceStatistics,count*2*sizeof(unsigned long long)));capacity=count;
    }
    FLIP_CHECK(cudaMemcpy(deviceInitial,initial,64*sizeof(Triple),cudaMemcpyHostToDevice));FLIP_CHECK(cudaEventRecord(start));
    if(packed)walks<true><<<count/4,128>>>(deviceInitial,deviceWinners,deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);
    else walks<false><<<count/4,128>>>(deviceInitial,deviceWinners,deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);
    FLIP_CHECK(cudaGetLastError());
    selectWinners<<<1,256>>>(deviceWinners,deviceStatistics,deviceSelected,deviceIndices,deviceSummary,count,seed);
    FLIP_CHECK(cudaGetLastError());FLIP_CHECK(cudaEventRecord(stop));FLIP_CHECK(cudaEventSynchronize(stop));FLIP_CHECK(cudaEventElapsedTime(milliseconds,start,stop));
    FLIP_CHECK(cudaMemcpy(winners,deviceSelected,320*sizeof(Triple),cudaMemcpyDeviceToHost));
    FLIP_CHECK(cudaMemcpy(indices,deviceIndices,5*sizeof(int),cudaMemcpyDeviceToHost));
    FLIP_CHECK(cudaMemcpy(summary,deviceSummary,sizeof(unsigned long long),cudaMemcpyDeviceToHost));
    #undef FLIP_CHECK
    return 0;
}
