#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
#include "core_exclusions.cuh"
template<class T> struct Allocation {
    T* data=nullptr;
    ~Allocation(){if(data)cudaFree(data);}
};
struct Event {
    cudaEvent_t handle=nullptr;
    ~Event(){if(handle)cudaEventDestroy(handle);}
};

template<class T> __device__ T sum8(T x){
    for(int d=4;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d,8);
    return x;
}

// Generate one length-eight vector per thread. Each lane has a distinct
// counter, so generation does not depend on block scheduling.
__device__ unsigned randomBits(unsigned& state){
    unsigned v=(state+=0x9e3779b9u);
    v=(v^(v>>16))*0x7feb352du;
    v=(v^(v>>15))*0x846ca68bu;
    return v^(v>>16);
}

__global__ void seedCore(float* out,const float* parents,int p,int count,unsigned seed,
                         int rotation,int warm,int guided){
    int legs=p?45:21;
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=count*legs)return;
    int lane=index/legs,leg=index%legs;
    unsigned state=seed^((unsigned)index*0x85ebca6bu);
    out+=8*index;
    if(!p){
        for(int i=0;i<8;i++)out[i]=float(randomBits(state)>>8)*(1.f/8388608.f)-1.f;
        return;
    }
    // Negative rotations encode a coordinated restart with 0..3 fixed terms.
    if(rotation<0){
        int fixedTerms=-1-rotation;
        int slot=(lane/4)%7;
        int base=384+360*slot+8*leg;
        bool any=false;
        for(int i=0;i<8;i++){
            unsigned bits=randomBits(state);
            int noise=lane%4==1?(lane<28?0:2+lane%9):lane%4==2?24:57;
            bool replace=leg/3>=fixedTerms && (lane%4==0 || bits%100<noise);
            int value=replace?int(randomBits(state)%p):int(parents[base+i]);
            out[i]=value;
            any|=value!=0;
        }
        if(!any)out[randomBits(state)%8]=1;
        return;
    }
    int skip=(lane+rotation)%16;
    int pos=8*leg+(leg/3>=skip?24:0);
    if(warm && lane%4==1){
        pos=384+8*leg;
        if(guided && lane%8==1)pos+=360*(1+(lane/8)%6);
    }
    bool any=false;
    for(int i=0;i<8;i++){
        unsigned bits=randomBits(state);
        bool fresh=lane%4==3 || ((rotation>=16 || lane>=16) && bits%100<2+lane%9);
        int value=fresh?int(randomBits(state)%p):int(parents[pos+i]);
        any|=value!=0;
        out[i]=value;
    }
    if(!any)out[randomBits(state)%8]=1;
}

// One block per decomposition. The slice chart has seven free products.
// Its other eight products determine the diagonal analytically. A modular
// batch uses all 512 entries, with a histogram of votes for each coefficient.
template<int P,bool Masked=false,bool Guard=false> __global__ void solve(const float* target,float* starts,float* scores,int count,int sweeps,int frozen=0,const signed char* locks=nullptr){
    constexpr int k=P?15:7;
    __shared__ float residual[512], f[k*24], cost[64];
    [[maybe_unused]] __shared__ int keep[8];
    [[maybe_unused]] __shared__ unsigned long long hist[8];
    int tid=threadIdx.x,i=tid/8,j=tid%8;
    float* lane=starts+blockIdx.x*k*24;
    for(int a=tid;a<k*24;a+=64)f[a]=lane[a];
    __syncthreads();
    for(int z=0;z<8;z++){
        int cell=z*64+tid;
        float value=target[cell];
        for(int t=0;t<k*24;t+=24)value-=f[t+z]*f[t+8+i]*f[t+16+j];
        residual[cell]=value;
    }
    __syncthreads();
    for(int pass=0;pass<sweeps;pass++)for(int term=Masked?0:frozen;term<k;term++){
        float* g=f+24*((pass&1)?k-1-term+(Masked?0:frozen):term);
        for(int z=0;z<8;z++)residual[z*64+tid]+=g[z]*g[8+i]*g[16+j];
        __syncthreads();
        for(int h=0;h<3;h++){
            int leg=(h+blockIdx.x)%3;
            if constexpr(Masked)if(leg!=0 && g<f+24*frozen)continue;
            float* v=g+8*leg;
            [[maybe_unused]] float dot=0,norm=0;
            [[maybe_unused]] unsigned long long votes=0;
            for(int l=0;l<8;l++){
                int x=leg==0?i:leg==1?l:j;
                int y=leg==0?j:leg==1?i:l;
                int z=leg==0?l:leg==1?j:i;
                float w=g[((leg+1)%3)*8+j]*g[((leg+2)%3)*8+l];
                float r=residual[x*64+y*8+z];
                if constexpr(P==0){
                    if(y!=z){ dot+=r*w; norm+=w*w; }
                }else{
                    int a=(int)w%P;
                    if(a){
                        int inv=P==3?a:(a==2?3:a==3?2:a);
                        int pick=(((int)r%P+P)*inv)%P;
                        // During initial sweeps emphasize the defining two slices.
                        int weight=1;
                        if constexpr(Masked)if(leg!=0 && pass<sweeps/3 && x<2 && (blockIdx.x&1))weight=5;
                        votes+=(unsigned long long)weight<<(8*pick);
                    }
                }
            }
            if constexpr(P==0){
                dot=sum8(dot);norm=sum8(norm);
                if(!j && norm>1.e-10f)v[i]=dot/(norm+1.e-8f);
            }else{
                votes=sum8(votes);
                if(!j){
                    int pick=(int)v[i],best=(votes>>(8*pick))&255;
                    int shift=(pass+blockIdx.x+term+i)%P;
                    for(int a=0;a<P;a++){
                        int b=(a+shift)%P,score=(votes>>(8*b))&255;
                        if(score>best || (a==0 && score==best && (pass&3)==1)){
                            pick=b; best=score;
                        }
                    }
                    if constexpr(Masked){
                        int fixed=locks[v-f+i];
                        if(fixed>=0)pick=fixed;
                    }
                    keep[i]=pick;
                    if constexpr(Guard) hist[i]=votes;
                }
                __syncthreads();
                if(!tid){
                    int any=0;
                    for(int a=0;a<8;a++)any|=keep[a];
                    if(!any){
                        int start=(pass+term+blockIdx.x)%8;
                        if constexpr(Masked){
                            for(int j=0;j<8;j++){
                                int k=(start+j)%8;
                                if(locks[v-f+k]<0){keep[k]=1;break;}
                            }
                        }else keep[start]=1;
                    }
                    if constexpr(Guard){
                        int code=0;
                        for(int i=7;i>=0;i--)code=3*code+keep[i];
                        unsigned moves=coreMoves[6561*leg+code];
                        if(moves>>16){
                            int fallback=moves>>16;
                            for(int i=0;i<8;i++,fallback/=3)keep[i]=fallback%3;
                        }else if(moves){
                            int best=-1000,pos=0,choice=0;
                            while(moves){
                                int index=__ffs(moves)-1, i=index>>1, c=index&1;
                                moves&=moves-1;
                                c+=c>=keep[i];
                                int gain=int((hist[i]>>(8*c))&255)-int((hist[i]>>(8*keep[i]))&255);
                                if(gain>best){best=gain;pos=i;choice=c;}
                            }
                            keep[pos]=choice;
                        }
                    }
                    for(int a=0;a<8;a++)v[a]=keep[a];
                }
            }
            __syncthreads();
        }
        for(int z=0;z<8;z++)residual[z*64+tid]-=g[z]*g[8+i]*g[16+j];
        __syncthreads();
    }
    float loss=0;
    for(int z=0;z<8;z++){
        float e=residual[z*64+tid];
        if constexpr(P==0){if(i!=j)loss+=e*e;}
        else loss+=(int)e%P!=0;
    }
    cost[tid]=loss;
    for(int a=tid;a<k*24;a+=64)lane[a]=f[a];
    __syncthreads();
    if(!tid){
        float total=0;
        for(int a=0;a<64;a++)total+=cost[a];
        scores[blockIdx.x]=total;
    }
}
}

#define GPU(x) do{auto e=(x);if(e!=cudaSuccess)return (int)e;}while(0)
extern "C" __declspec(dllexport) int core_fit_seeded(float* starts,const float* target,float* scores,int p,int count,
        int sweeps,float* ms,const float* parents,unsigned seed,int rotation,int warm,int guided){
    if(!starts||!target||!scores||!ms||(p!=0&&p!=3&&p!=5)||count<1||count>8192||sweeps<1||sweeps>128)return -1;
    int bytes=count*24*(p?15:7)*sizeof(float);
    if(seed && p && !parents)return -2;
    if(rotation < -4)return -3;
    int frozen=rotation<0?-rotation-1:0;
    Allocation<float> x,y,z,packed;
    Event begin,end;
    GPU(cudaMalloc(&x.data,bytes));GPU(cudaMalloc(&y.data,512*sizeof(float)));GPU(cudaMalloc(&z.data,count*sizeof(float)));
    if(seed && p)GPU(cudaMalloc(&packed.data,2904*sizeof(float)));
    GPU(cudaEventCreate(&begin.handle));GPU(cudaEventCreate(&end.handle));
    GPU(cudaEventRecord(begin.handle));
    if(seed){
        if(p)GPU(cudaMemcpy(packed.data,parents,2904*sizeof(float),cudaMemcpyHostToDevice));
        seedCore<<<(count*(p?45:21)+127)/128,128>>>(x.data,packed.data,p,count,seed,rotation,warm,guided&1);
        GPU(cudaGetLastError());
    }else GPU(cudaMemcpy(x.data,starts,bytes,cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(y.data,target,512*sizeof(float),cudaMemcpyHostToDevice));
    if(!p)solve<0><<<count,64>>>(y.data,x.data,z.data,count,sweeps);
    if(p==3&&(guided&2))solve<3,false,true><<<count,64>>>(y.data,x.data,z.data,count,sweeps,frozen);
    else if(p==3)solve<3><<<count,64>>>(y.data,x.data,z.data,count,sweeps,frozen);
    if(p==5)solve<5><<<count,64>>>(y.data,x.data,z.data,count,sweeps,frozen);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(starts,x.data,bytes,cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(scores,z.data,count*sizeof(float),cudaMemcpyDeviceToHost));
    GPU(cudaEventRecord(end.handle));GPU(cudaEventSynchronize(end.handle));
    GPU(cudaEventElapsedTime(ms,begin.handle,end.handle));
    return 0;
}

// Values -1,0,1,2 mean free or fixed in the transformed pencil coordinates.
__global__ void seedDeficient(float* out,const signed char* locks,const float* parent,
                              unsigned seed,int count,int guided){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*45)return;
    int leg=8*(i%45),lane=i/45;
    unsigned state=seed^(i*0x85ebca6bu);
    int first=-1,any=0;
    for(int j=0;j<8;j++){
        int x=locks[leg+j];
        if(x<0){
            if(first<0)first=j;
            unsigned r=randomBits(state);
            bool inherit=parent && (lane==0 || (lane<guided && r%100>=2+lane%31));
            x=inherit?(int)parent[leg+j]:int(randomBits(state)%3);
        }
        out[i*8+j]=(float)x;any|=x;
    }
    if(!any && first>=0)out[i*8+first]=1;
}

extern "C" __declspec(dllexport) int core_deficient_v2(float* starts,const float* target,float* scores,
        int count,int sweeps,const signed char* locks,const float* parent,unsigned seed,int guided,int visible){
    if(visible<0||visible>9||guided<0||guided>count||!starts||!target||!scores||!locks||count<1||count>8192||sweeps<1||sweeps>128)return -1;
    Allocation<float> x,y,z,prior;
    Allocation<signed char> mask;
    size_t bytes=count*360*sizeof(float);
    GPU(cudaMalloc(&x.data,bytes));GPU(cudaMalloc(&y.data,512*sizeof(float)));
    GPU(cudaMalloc(&z.data,count*sizeof(float)));GPU(cudaMalloc(&mask.data,360));
    GPU(cudaMemcpy(mask.data,locks,360,cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(y.data,target,512*sizeof(float),cudaMemcpyHostToDevice));
    if(parent){
        GPU(cudaMalloc(&prior.data,360*sizeof(float)));
        GPU(cudaMemcpy(prior.data,parent,360*sizeof(float),cudaMemcpyHostToDevice));
    }
    seedDeficient<<<(count*45+127)/128,128>>>(x.data,mask.data,prior.data,seed,count,guided);
    GPU(cudaGetLastError());
    solve<3,true><<<count,64>>>(y.data,x.data,z.data,count,sweeps,visible,mask.data);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(scores,z.data,count*sizeof(float),cudaMemcpyDeviceToHost));
    // Keep every exact hit plus the best three per arm. The other host
    // rows are intentionally unwritten and flagged with an impossible loss.
    if(count<=32){
        GPU(cudaMemcpy(starts,x.data,bytes,cudaMemcpyDeviceToHost));
    }else{
        for(int side=0;side<2;side++){
            int begin=side?guided:0,end=side?count:guided;
            int best[3]={-1,-1,-1};
            for(int i=begin;i<end;i++){
                int pos=i;
                for(int j=0;j<3 && pos!=-1;j++){
                    if(best[j]<0 || scores[pos]<scores[best[j]]){
                        int old=best[j];best[j]=pos;pos=old;
                    }
                }
            }
            for(int i=begin;i<end;i++){
                if(scores[i]==0 || i==best[0] || i==best[1] || i==best[2]){
                    GPU(cudaMemcpy(starts+i*360,x.data+i*360,360*sizeof(float),cudaMemcpyDeviceToHost));
                }else scores[i]=513;
            }
        }
    }
    return 0;
}

// One thread per projective left factor. If R is the RREF of a matrix
// space, membership of v*w^T requires X[j]=sum_i X[pivot_i]*R[i,j].
// For fixed v these homogeneous equations have only eight unknowns.
// A basis for each nullspace suffices to span all its rank-one matrices.
namespace {
template<int P> __global__ void spaceLines(const int* input,int* output,int directions,int capacity){
    __shared__ int r[1041],freeCols[64];
    int chart=blockIdx.y;
    for(int i=threadIdx.x;i<1041;i+=blockDim.x)r[i]=input[1041*chart+i];
    __syncthreads();
    int d=r[1040];
    if(!threadIdx.x){
        int n=0;
        for(int j=0;j<64;j++){
            bool pivot=false;
            for(int i=0;i<d;i++)pivot|=r[65*i+64]==j;
            if(!pivot)freeCols[n++]=j;
        }
    }
    __syncthreads();
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=directions)return;
    output+=chart*(1+2*capacity);
    int code=id,limit=1;
    while(code>=limit){code-=limit;limit*=P;}
    code+=limit;
    int v[8],w[8],g[8][8]={};
    for(int i=0,t=code;i<8;i++,t/=P)v[i]=t%P;
    unsigned mask=0;
    for(int h=0;h<64-d;h++){
        int j=freeCols[h];
        int row[8]={};
        row[j&7]=v[j>>3];
        for(int i=0;i<d;i++){
            int b=r[65*i+64];
            row[b&7]-=v[b>>3]*r[65*i+j];
        }
        for(int i=0;i<8;i++){
            int a=(row[i]%P+P)%P;
            if(!a)continue;
            if(mask&(1u<<i)){
                for(int k=i+1;k<8;k++)row[k]-=a*g[i][k];
            }else{
                int inv=P==3?a:(a==2?3:a==3?2:a);
                for(int k=i+1;k<8;k++)g[i][k]=((row[k]%P+P)*inv)%P;
                mask|=1u<<i;
                if(mask==255)return;
                break;
            }
        }
    }
    for(int j=0;j<8;j++)if(!(mask&(1u<<j))){
        int value=0;
        for(int i=7;i>=0;i--){
            int z=i==j;
            if(mask&(1u<<i))for(int k=i+1;k<8;k++)z-=g[i][k]*w[k];
            w[i]=(z%P+P)%P;
            value=P*value+w[i];
        }
        int at=atomicAdd(output,1);
        if(at<capacity){output[1+2*at]=code;output[2+2*at]=value;}
    }
}
}
extern "C" __declspec(dllexport) int core_space_lines(const int* input,int* output,int p,int count,int capacity){
    if(!input||!output||(p!=3&&p!=5)||count<1||count>128||capacity<16||capacity>8192)return -1;
    int n=p==3?3280:97656;
    int bytes=count*(1+2*capacity)*sizeof(int);
    Allocation<int> a,b;
    GPU(cudaMalloc(&a.data,count*1041*sizeof(int)));GPU(cudaMalloc(&b.data,bytes));
    GPU(cudaMemcpy(a.data,input,count*1041*sizeof(int),cudaMemcpyHostToDevice));
    GPU(cudaMemset(b.data,0,bytes));
    dim3 blocks((n+127)/128,count);
    if(p==3)spaceLines<3><<<blocks,128>>>(a.data,b.data,n,capacity);
    else spaceLines<5><<<blocks,128>>>(a.data,b.data,n,capacity);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(output,b.data,bytes,cudaMemcpyDeviceToHost));
    return 0;
}

#include "core_structural.cuh"
#include "core_contracts.cuh"
#include "core_debt.cuh"
#include "core_coupled.cuh"
#include "core_sections.cuh"
