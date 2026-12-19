#include <cuda_runtime.h>
#include <stdint.h>

// Each warp owns a sum of at most 64 simple tensors. Signed bytes hold
// residues or exact numerators with one fixed denominator per leg.
struct Form { uint64_t lo, hi; };
struct Sum { Form f[3][64]; };
__device__ bool same(Form a, Form b) { return a.lo==b.lo && a.hi==b.hi; }
__device__ bool zero(Form a) { return !(a.lo | a.hi); }
__device__ unsigned next(unsigned &s) {
    s^=s<<13; s^=s>>17; s^=s<<5; return s;
}
template<int P> __device__ Form add(Form a, Form b, int sign, bool &ok) {
    if constexpr(P==2) return {a.lo^b.lo,a.hi^b.hi};
    Form result{};
    #pragma unroll
    for(int i=0;i<16;i++){
        int v=((signed char*)&a)[i]+sign*((signed char*)&b)[i];
        if constexpr(P>0) v=(v+P*2)%P;
        else if constexpr(P==-1){if(v < -1 || v > 1)ok=false;}
        else if(v < -127 || v > 127) ok=false;
        ((signed char*)&result)[i]=(signed char)v;
    }
    return result;
}

// Split in a random cyclic order. A flip with a shared first factor
// performs a shear of the two remaining factors with inverse transpose.
// In paired mode term i^1 is the image under a fixed involution.
template<int P> __device__ bool change(Sum &s,int i,int j,int a,int n,bool split,
                                        int sign,int &drop){
    int b=(a+1)%3,c=(a+2)%3;
    bool ok=true;
    Form x=s.f[a][i], y=s.f[b][i], z=s.f[c][i];
    Form u=s.f[a][j], v=s.f[b][j], w=s.f[c][j];
    drop=-1;
    if(split){
        // (x-u)yz + u(v-y)w + uy(z+w)
        Form dx=add<P>(x,u,-1,ok), dv=add<P>(v,y,-1,ok), zw=add<P>(z,w,1,ok);
        if(!ok || zero(dx)||zero(dv)||zero(zw))return false;
        s.f[a][i]=dx; s.f[b][j]=dv;
        s.f[a][n]=u; s.f[b][n]=y; s.f[c][n]=zw;
    }else{
        if(same(y,v))sign=-1;
        else if(same(z,w))sign=1;
        Form yy=add<P>(y,v,sign,ok), ww=add<P>(w,z,-sign,ok);
        if(!ok || (zero(yy) && zero(ww)))return false;
        s.f[b][i]=yy;s.f[c][j]=ww;
        drop=zero(yy)?i:zero(ww)?j:-1;
    }
    return true;
}

template<int P> __global__ void walk(const Form *input,Form *output,int *stats,int rank,
                                     int limit,int steps,int pairs,int count,int seeds,unsigned random){
    __shared__ Sum sums[4];
    int lane=threadIdx.x%32,id=blockIdx.x*4+threadIdx.x/32;
    if(id>=count)return;
    Sum &s=sums[threadIdx.x/32];
    for(int i=lane;i<rank;i+=32)for(int a=0;a<3;a++)
        s.f[a][i]=input[((id%seeds)*rank+i)*3+a];
    int n=rank, stride=1+pairs, flips=0,plus=0,merges=0,rejected=0;
    unsigned rng=random^(0x9e3779b9u*(id+1));
    if(!rng)rng=1;
    __syncwarp();
    for(int step=0;step<steps;step++){
        int offset=next(rng)%n, axis=next(rng)%3, start=next(rng)%n;
        int i=(offset+lane)%n,j=-1,a=-1;
        bool descend=step>=steps/2;
        bool split=!descend && n+stride<=limit && next(rng)%9==0;
        if(!split){
            // Scan the shared-factor graph in parallel, then elect a single edge.
            bool merge=false;
            for(int k=0;k<n && (!descend?j<0:!merge);k++){
                int q=(start+k)%n;
                if(i/stride==q/stride)continue;
                for(int h=0;h<3;h++){
                    int b=(axis+h)%3;
                    if(same(s.f[b][i],s.f[b][q])){
                        if(j<0){j=q;a=b;}
                        if(descend && (same(s.f[(b+1)%3][i],s.f[(b+1)%3][q]) ||
                                        same(s.f[(b+2)%3][i],s.f[(b+2)%3][q]))){
                            j=q;a=b;merge=true;
                        }
                        break;
                    }
                }
            }
            unsigned mask=__ballot_sync(~0u,j>=0);
            unsigned best=__ballot_sync(~0u,merge);
            if(best)mask=best;
            if(!mask){
                if(descend || n+stride>limit)break;
                split=true;
            }else{
                int w=__ffs(mask)-1;
                i=__shfl_sync(~0u,i,w);j=__shfl_sync(~0u,j,w);a=__shfl_sync(~0u,a,w);
            }
        }
        if(split){
            i=offset;j=start;a=axis;
            if(i/stride==j/stride)j=(j+stride)%n;
        }
        int sign=(next(rng)&1)?1:-1;
        __syncwarp();
        int drop=-1,ok=0;
        if(lane<stride)ok=change<P>(s,i^lane,j^lane,a,n+lane,split,sign,drop);
        ok=__shfl_sync(~0u,ok,0);drop=__shfl_sync(~0u,drop,0);
        if(!ok){rejected++;continue;}
        if(split){n+=stride;plus+=stride;}
        else{
            flips+=stride;
            if(drop>=0){
                n-=stride;merges+=stride;
                if(lane<3*stride)s.f[lane%3][drop/stride*stride+lane/3]=s.f[lane%3][n+lane/3];
            }
        }
        __syncwarp();
        if(n<48 || (n<rank && rank<=49))break;
    }
    for(int i=lane;i<n;i+=32)for(int a=0;a<3;a++)
        output[(id*64+i)*3+a]=s.f[a][i];
    if(!lane){
        stats[5*id]=n;stats[5*id+1]=flips;stats[5*id+2]=plus;
        stats[5*id+3]=merges;stats[5*id+4]=rejected;
    }
}

// Form [B (columnwise Kronecker) C | T]. Each thread owns one row.
// After eliminating the first r columns count pivots in the last 16.
template<int P> __global__ void defect(const unsigned char *input,int *result,int r){
    __shared__ unsigned char m[64][256];
    __shared__ int pivot,errors;
    int i=threadIdx.x,b=i/16,c=i%16;
    auto src=input+blockIdx.x*r*48;
    for(int t=0;t<r;t++)m[t][i]=(src[48*t+16+b]*src[48*t+32+c])%P;
    for(int t=0;t<16;t++)m[r+t][i]=b%4==c/4 && t==4*(c%4)+b/4;
    if(!i)errors=0;
    __syncthreads();
    int bad=0;
    for(int a=0;a<16;a++){
        int v=0;
        for(int t=0;t<r;t++)v+=m[t][i]*src[48*t+a];
        bad+=v%P!=m[r+a][i];
    }
    atomicAdd(&errors,bad);
    bool live=true;
    int d=0;
    for(int k=0;k<r+16;k++){
        if(!i)pivot=256;
        __syncthreads();
        int a=m[k][i];
        if(live && a)atomicMin(&pivot,i);
        __syncthreads();
        int j=pivot;
        __syncthreads();
        if(j==256)continue;
        d+=k>=r;
        if(i==j)live=false;
        if(live && a){
            int u=m[k][j];
            for(int t=k+1;t<r+16;t++)
                m[t][i]=(m[t][i]*u+P*P-a*m[t][j])%P;
        }
    }
    if(!i)result[blockIdx.x]=d+32*errors;
}

template<class T> struct Buffer{
    T *ptr=nullptr;
    ~Buffer(){if(ptr)cudaFree(ptr);}
    cudaError_t alloc(size_t bytes){return cudaMalloc(&ptr,bytes);}
};
#define CHECK(x) do{auto err=(x);if(err!=cudaSuccess)return int(err);}while(0)
extern "C" __declspec(dllexport) int discover(int p,int rank,int limit,int steps,int paired,
                 int count,int seeds,unsigned random,void *input,void *out,int *stats,float *ms){
    if(count<1||seeds<1||rank<2||limit<rank||limit>64||(!steps&&rank>48))return -1;
    size_t inBytes=size_t(steps?seeds:count)*rank*48,outBytes=steps?size_t(count)*64*48:0,
           statBytes=size_t(count)*(steps?5:1)*sizeof(int);
    Buffer<Form> x,y;Buffer<int> z;
    CHECK(x.alloc(inBytes));if(steps)CHECK(y.alloc(outBytes));CHECK(z.alloc(statBytes));
    CHECK(cudaMemcpy(x.ptr,input,inBytes,cudaMemcpyHostToDevice));
    cudaEvent_t begin,end;
    CHECK(cudaEventCreate(&begin));CHECK(cudaEventCreate(&end));CHECK(cudaEventRecord(begin));
    #define WALK(P) case P: walk<P><<<(count+3)/4,128>>>(x.ptr,y.ptr,z.ptr,rank,limit,steps,paired,count,seeds,random);break
    #define SCORE(P) case P: defect<P><<<count,256>>>((unsigned char*)x.ptr,z.ptr,rank);break
    if(steps){switch(p){WALK(-1);WALK(0);WALK(2);WALK(3);WALK(5);WALK(7);default:return -2;}}
    else{switch(p){SCORE(3);SCORE(5);SCORE(101);default:return -3;}}
    CHECK(cudaGetLastError());CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));
    CHECK(cudaEventElapsedTime(ms,begin,end));cudaEventDestroy(end);cudaEventDestroy(begin);
    if(steps)CHECK(cudaMemcpy(out,y.ptr,outBytes,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(stats,z.ptr,statBytes,cudaMemcpyDeviceToHost));
    return 0;
}
