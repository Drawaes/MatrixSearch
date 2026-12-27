#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <vector>
#define API extern "C" EXPORT
struct Order {unsigned long long first,second;int length,padding;};
struct Bounds {double lower,upper;};
struct Power {double low[4],high[4];};
__global__ void orderKernel(const Order* orders,Bounds* bounds,const Power* powers,int count,int variant){
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count)return;
    Order order=orders[index];unsigned long long first=order.first,second=order.second;
    int exact=order.length<96?order.length:96;
    for(int step=0;step<exact;step++){
        if(first>(~0ULL-second-2)/6){bounds[index]={NAN,NAN};return;}
        unsigned long long parent=(6*first+second+2)/4;first=second;second=parent;
    }
    if(order.length==exact){bounds[index]={__ull2double_rd(first+second-1),__ull2double_ru(first+second-1)};return;}
    if(variant==0){
        double firstLow=__ull2double_rd(first),secondLow=__ull2double_rd(second),firstHigh=__ull2double_ru(first),secondHigh=__ull2double_ru(second);
        for(int step=exact;step<order.length;step++){
            double nextLow=__dmul_rd(__dadd_rd(__dadd_rd(__dmul_rd(6,firstLow),secondLow),-1),.25);
            double nextHigh=__dmul_ru(__dadd_ru(__dadd_ru(__dmul_ru(6,firstHigh),secondHigh),2),.25);
            firstLow=secondLow;secondLow=nextLow;firstHigh=secondHigh;secondHigh=nextHigh;
        }
        bounds[index]={__dadd_rd(__dadd_rd(firstLow,secondLow),-1),__dadd_ru(__dadd_ru(firstHigh,secondHigh),-1)};
    }else{
        Power power=powers[order.length-exact];
        double firstLow=__dadd_rd(__dmul_rd(3,__ull2double_rd(first)),-1),secondLow=__dadd_rd(__dmul_rd(3,__ull2double_rd(second)),-1);
        double firstHigh=__dadd_ru(__dmul_ru(3,__ull2double_ru(first)),2),secondHigh=__dadd_ru(__dmul_ru(3,__ull2double_ru(second)),2);
        double lower=__dadd_rd(__dmul_rd(__dadd_rd(power.low[0],power.low[2]),firstLow),__dmul_rd(__dadd_rd(power.low[1],power.low[3]),secondLow));
        double upper=__dadd_ru(__dmul_ru(__dadd_ru(power.high[0],power.high[2]),firstHigh),__dmul_ru(__dadd_ru(power.high[1],power.high[3]),secondHigh));
        bounds[index]={__ddiv_rd(__dadd_rd(lower,-1),3),__ddiv_ru(__dadd_ru(upper,-7),3)};
    }
}
API int orders_batch(const Order* orders,Bounds* bounds,int count,int variant,float* milliseconds){
    if(count<1||count>1100000)return -1;
    std::vector<Power> powers(1261);powers[0]={{1,0,0,1},{1,0,0,1}};
    for(int step=1;step<=1260;step++){
        Power previous=powers[step-1];Power& current=powers[step];
        current.low[0]=previous.low[2];current.low[1]=previous.low[3];current.high[0]=previous.high[2];current.high[1]=previous.high[3];
        for(int column=0;column<2;column++){
            current.low[column+2]=std::nextafter(std::nextafter(1.5*previous.low[column],-INFINITY)+std::nextafter(.25*previous.low[column+2],-INFINITY),-INFINITY);
            current.high[column+2]=std::nextafter(std::nextafter(1.5*previous.high[column],INFINITY)+std::nextafter(.25*previous.high[column+2],INFINITY),INFINITY);
        }
    }
    Order* input=nullptr;Bounds* output=nullptr;Power* devicePowers=nullptr;
    cudaError_t status=cudaMalloc(&input,count*sizeof(Order));if(status)return status;
    status=cudaMalloc(&output,count*sizeof(Bounds));if(status){cudaFree(input);return status;}
    status=cudaMalloc(&devicePowers,powers.size()*sizeof(Power));if(status){cudaFree(input);cudaFree(output);return status;}
    cudaMemcpy(input,orders,count*sizeof(Order),cudaMemcpyHostToDevice);cudaMemcpy(devicePowers,powers.data(),powers.size()*sizeof(Power),cudaMemcpyHostToDevice);
    cudaEvent_t start,stop;cudaEventCreate(&start);cudaEventCreate(&stop);cudaEventRecord(start);
    for(int offset=0;offset<count;offset+=65536){int batch=count-offset<65536?count-offset:65536;orderKernel<<<(batch+255)/256,256>>>(input+offset,output+offset,devicePowers,batch,variant);}
    cudaEventRecord(stop);status=cudaEventSynchronize(stop);cudaEventElapsedTime(milliseconds,start,stop);
    if(!status)status=cudaMemcpy(bounds,output,count*sizeof(Bounds),cudaMemcpyDeviceToHost);
    cudaFree(input);cudaFree(output);cudaFree(devicePowers);cudaEventDestroy(start);cudaEventDestroy(stop);return status;
}
