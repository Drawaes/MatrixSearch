#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace {
// On row i of any cyclic axis the target contains an identity at
// (4*(i%4)+x,4*y+i/4). The determinant after two rank-one changes is
// affine in each change separately. Four evaluations give all p^2 tests.
template<int P>
__device__ inline int cornerDet(const unsigned char *f,const unsigned char *r,
                               int axis,int b,int c,int i,int u,int v,bool both,int lane){
    int d=lane&1,e=both?((lane>>1)&1):0;
    int a[16];
    #pragma unroll
    for(int x=0;x<4;x++){
        int j=4*(i&3)+x;
        #pragma unroll
        for(int y=0;y<4;y++){
            int k=4*y+i/4;
            int id=(i<<(8-4*axis))+(j<<(8-4*b))+(k<<(8-4*c));
            a[x*4+y]=(P+(x==y)-r[id]+d*f[u+16*b+j]*f[u+16*c+k]+e*f[v+16*b+j]*f[v+16*c+k])%P;
        }
    }
    int z=(a[0]*a[5]-a[1]*a[4])*(a[10]*a[15]-a[11]*a[14])
         -(a[0]*a[6]-a[2]*a[4])*(a[9]*a[15]-a[11]*a[13])
         +(a[0]*a[7]-a[3]*a[4])*(a[9]*a[14]-a[10]*a[13])
         +(a[1]*a[6]-a[2]*a[5])*(a[8]*a[15]-a[11]*a[12])
         -(a[1]*a[7]-a[3]*a[5])*(a[8]*a[14]-a[10]*a[12])
         +(a[2]*a[7]-a[3]*a[6])*(a[8]*a[13]-a[9]*a[12]);
    return (z+P*1024)%P;
}

// One block per start. Half a warp cooperates on one coordinate, scoring
// all 256 equations affected by simultaneous changes to two products.
template<int P,int N=15,bool Guard=false> __global__ void repair(const unsigned char *source, unsigned char *starts,
                                      int *scores, int sweeps, unsigned seed,const unsigned char *locks=nullptr,const unsigned char *weights=nullptr,int bonus=0,bool matched=false) {
    __shared__ unsigned char f[(N*48)];
    __shared__ unsigned char residual[4096];
    __shared__ int finalCount[8];
    const int tid=threadIdx.x, i=tid>>4, j=tid&15, lane=blockIdx.x;
    const bool coupled=N==47||(lane&1)!=0;
    const bool variant=N==47&&(lane&1)!=0;
    starts+=lane*(N*48);
    for(int h=tid;h<(N*48);h+=256) f[h]=starts[h];
    __syncthreads();
    for(int h=tid;h<4096;h+=256){
        int r=source[h];
        for(int t=0;t<(N*48);t+=48) r-=f[t+h/256]*f[t+16+h/16%16]*f[t+32+h%16];
        residual[h]=(r+P*1024)%P;
    }
    __syncthreads();
    unsigned state=seed+static_cast<unsigned>(lane/2)*2654435761U;
    for(int sweep=0;sweep<sweeps;sweep++){
        state=state*1664525U+1013904223U;
        int offset=state%N, stride=(state>>8)&3;
        stride=stride==0?1:stride==1?2:stride==2?4:7;
        for(int a=0;a<3;a++){
            int axis=(a+sweep+int(state%3))%3;
            int b=(axis+1)%3, c=(axis+2)%3;
            int base=(256>>(4*axis))*i+(256>>(4*b))*j, step=256>>(4*c);
            // Control and treatment each visit all 15 slots exactly once.
            for(int pair=0;pair<(N+1)/2;pair++){
                int u=48*((offset+stride*2*pair)%N),v=48*((offset+stride*(2*pair+1))%N);
                bool both=coupled && pair<N/2;
                int first=f[u+16*b+j], second=both?f[v+16*b+j]:0;
                bool holdU=variant && locks[u+16*axis+i]!=0;
                bool holdV=variant && both && locks[v+16*axis+i]!=0;
                int votes[P*P]={};
                #pragma unroll 1
                for(int k=0;k<16;k++){
                    int x=first*f[u+16*c+k]%P,y=second*f[v+16*c+k]%P;
                    if((x|y)==0)continue;
                    int r=residual[base+k*step];
                    int w=variant && sweep<sweeps/2?weights[base+k*step]:1;
                    #pragma unroll
                    for(int d=0;d<P;d++){
                        #pragma unroll
                        for(int e=0;e<P;e++)
                            votes[d*P+e]+=((d*x+e*y)%P==r)?w:0;
                    }
                }
                [[maybe_unused]] int t0=0,t1=0,t2=0,t3=0;
                if constexpr(Guard){
                    if(variant||matched){
                        __syncwarp();
                        int z=j<4?cornerDet<P>(f,residual,axis,b,c,i,u,v,both,j):0;
                        t0=__shfl_sync(0xffffffff,z,0,16);
                        t1=__shfl_sync(0xffffffff,z,1,16)-t0;
                        t2=__shfl_sync(0xffffffff,z,2,16)-t0;
                        t3=__shfl_sync(0xffffffff,z,3,16)-t0-t1-t2;
                        __syncwarp();
                    }
                }
                int win=-1,du=0,dv=0;
                #pragma unroll
                for(int n=0;n<P*P;n++){
                    int value=votes[n];
                    #pragma unroll
                    for(int l=8;l>0;l>>=1)value+=__shfl_xor_sync(0xffffffff,value,l,16);
                    if constexpr(Guard){
                        int det=t0+t1*(n/P)+t2*(n%P)+t3*(n/P)*(n%P);
                        if(det%P!=0)value+=bonus;
                    }
                    if(value>win && (!holdU||n/P==0) && (!holdV||n%P==0)){win=value;du=n/P;dv=n%P;}
                }
                if(!both)dv=0;
                if(j==0){
                    f[u+16*axis+i]=(f[u+16*axis+i]+du)%P;
                    if(both)f[v+16*axis+i]=(f[v+16*axis+i]+dv)%P;
                }
                for(int k=0;k<16;k++){
                    int id=base+k*step;
                    int change=du*first*f[u+16*c+k]+dv*second*f[v+16*c+k];
                    residual[id]=(residual[id]+P*64-change)%P;
                }
                // The single-coordinate control visits the second product
                // after committing the first update to its own residual row.
                if(!coupled && pair<N/2){
                    int count[P]={};
                    int scale=f[v+16*b+j];
                    for(int k=0;k<16;k++){
                        int x=scale*f[v+16*c+k]%P;
                        int r=residual[base+k*step];
                        #pragma unroll
                        for(int d=0;d<P;d++)count[d]+=(d*x)%P==r;
                    }
                    win=-1;dv=0;
                    #pragma unroll
                    for(int d=0;d<P;d++){
                        int value=count[d];
                        #pragma unroll
                        for(int l=8;l>0;l>>=1)value+=__shfl_xor_sync(0xffffffff,value,l,16);
                        if(value>win){win=value;dv=d;}
                    }
                    if(j==0)f[v+16*axis+i]=(f[v+16*axis+i]+dv)%P;
                    for(int k=0;k<16;k++){
                        int id=base+k*step;
                        residual[id]=(residual[id]+P*16-dv*scale*f[v+16*c+k])%P;
                    }
                }
            }
            // Until the axis changes each thread exclusively owns its 16
            // entries. The other two legs stay read-only during this phase.
            __syncthreads();
        }
    }
    for(int h=tid;h<(N*48);h+=256)starts[h]=f[h];
    int n=0;
    for(int h=tid;h<4096;h+=256)n+=residual[h]!=0;
    if constexpr(Guard){
        // Encode the final count separately from Hamming loss, in both
        // arms. Each slice is owned by a different thread.
        if(tid<48){
            int axis=tid/16;
            if(cornerDet<P>(f,residual,axis,(axis+1)%3,(axis+2)%3,tid%16,0,0,false,0)==0)n+=4097;
        }
    }
    for(int l=16;l>0;l>>=1)n+=__shfl_xor_sync(0xffffffff,n,l);
    if((tid&31)==0)finalCount[tid/32]=n;
    __syncthreads();
    if(tid==0){
        int total=0;
        for(int k=0;k<8;k++)total+=finalCount[k];
        scores[lane]=total;
    }
}
struct DeviceData {
    unsigned char *data=nullptr;
    ~DeviceData(){if(data)cudaFree(data);}
};
}

extern "C" __declspec(dllexport) int rank_pair_repair(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed) {
    if(count<=0||count>4096||(count&1)||sweeps<=0||sweeps>32||(p!=3&&p!=5))return -1;
    DeviceData buf;
    size_t size=size_t(count)*720;
    #define CHECK(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    CHECK(cudaMalloc(&buf.data,4096+size+count*sizeof(int)));
    unsigned char *f=buf.data+4096;
    int *cost=reinterpret_cast<int*>(f+size);
    CHECK(cudaMemcpy(buf.data,source,4096,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(f,starts,size,cudaMemcpyHostToDevice));
    if(p==3)repair<3><<<count,256>>>(buf.data,f,cost,sweeps,seed);
    else repair<5><<<count,256>>>(buf.data,f,cost,sweeps,seed);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(starts,f,size,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(scores,cost,count*sizeof(int),cudaMemcpyDeviceToHost));
    #undef CHECK
    return 0;
}
// Each r supplies 21 alternating matrix products. Test the rank of
// their images on a projective q. Packed ternary vectors use 2 bytes.
namespace {
__device__ inline int add3v(int a,int b){
    int u=a&255,v=a>>8,x=b&255,y=b>>8;
    int mask=~(x|y),none=~(u|v);
    return (u&mask)|(x&none)|(v&y)|(((v&mask)|(y&none)|(u&x))<<8);
}
__device__ inline int neg3v(int a){return ((a&255)<<8)|(a>>8);}
__global__ void comm3rank(const int *data,const int *dirs,unsigned char *out,int n){
    int j=threadIdx.x+blockIdx.x*blockDim.x;
    if(j>=n)return;
    int q=dirs[j],qn=neg3v(q),piv[8]={},rank=0;
    const int *a=data+blockIdx.y*168;
    for(int pair=0;pair<21&&rank<8;pair++){
        int x=0;
        #pragma unroll
        for(int k=0;k<8;k++){
            int row=a[pair*8+k];
            int v=(9+__popc(row&q)-__popc(row&qn))%3;
            if(v)x|=1<<(k+(v-1)*8);
        }
        while(x){
            int b=__ffs((x&255)|(x>>8))-1;
            bool pos=(x>>b)&1;
            if(!piv[b]){piv[b]=pos?x:neg3v(x);rank++;break;}
            x=add3v(x,pos?neg3v(piv[b]):piv[b]);
        }
    }
    out[blockIdx.y*n+j]=rank;
}
}
extern "C" __declspec(dllexport) int rank_comm3(int *data,int *dirs,unsigned char *out,int m,int n){
    if(m<=0||m>3280||n<=0||n>3280)return -1;
    DeviceData buf;
    #ifndef CHECK
    #define CHECK(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    #endif
    int ds=m*168*sizeof(int),qs=n*sizeof(int);
    CHECK(cudaMalloc(&buf.data,ds+qs+m*n));
    CHECK(cudaMemcpy(buf.data,data,ds,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(buf.data+ds,dirs,qs,cudaMemcpyHostToDevice));
    comm3rank<<<dim3((n+127)/128,m),128>>>(reinterpret_cast<int*>(buf.data),reinterpret_cast<int*>(buf.data+ds),buf.data+ds+qs,n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out,buf.data+ds+qs,m*n,cudaMemcpyDeviceToHost));
    return 0;
}
// Three independent warp reductions on the residual of a full 47-product batch.
// The ranks fit in five bits each. No projection of the 256 columns is used.
template<int P>
__global__ void defectRanks47(const unsigned char *target,const unsigned char *data,int *out){
    __shared__ unsigned char mat[3][16][256];
    __shared__ int ranks[3];
    int lane=threadIdx.x&31,a=threadIdx.x>>5;
    const unsigned char *f=data+2256*blockIdx.x;
    for(int j=threadIdx.x;j<4096;j+=96){
        int x=j>>8,y=(j>>4)&15,z=j&15;
        int s=0;
        #pragma unroll 4
        for(int t=0;t<47;t++)
            s+=int(f[t*48+x])*f[t*48+16+y]*f[t*48+32+z];
        int r=(int(target[j])+P-s%P)%P;
        mat[0][x][16*y+z]=r;
        mat[1][y][16*z+x]=r;
        mat[2][z][16*x+y]=r;
    }
    __syncthreads();
    int rank=0;
    for(int i=0;i<16;i++){
        unsigned char *pivot=mat[a][i];
        int col=-1;
        #pragma unroll
        for(int t=0;t<256;t+=32){
            unsigned active=__ballot_sync(0xffffffff,pivot[t+lane]!=0);
            if(active){col=t+__ffs(active)-1;break;}
        }
        if(col<0)continue;
        rank++;
        int d=pivot[col];
        for(int h=i+1;h<16;h++){
            auto row=mat[a][h];
            int w=row[col];
            __syncwarp();
            if(w!=0){
                #pragma unroll
                for(int k=lane;k<256;k+=32)
                    row[k]=(d*int(row[k])+(P-w)*int(pivot[k]))%P;
            }
        }
        __syncwarp();
    }
    if(lane==0)ranks[a]=rank;
    __syncthreads();
    if(threadIdx.x==0)out[blockIdx.x]=ranks[0]+32*ranks[1]+1024*ranks[2];
}
static int runFree47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus,bool matched=false,int *modes=nullptr){
    if(count<=0||count>4096||(count&1)||sweeps<=0||sweeps>32||(p!=3&&p!=5))return -1;
    DeviceData buf;
    size_t size=size_t(count)*2256;
    #define TRY47(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    TRY47(cudaMalloc(&buf.data,8192+2256+size+count*sizeof(int)));
    unsigned char *w=buf.data+4096,*l=w+4096,*f=l+2256;
    int *cost=reinterpret_cast<int*>(f+size);
    TRY47(cudaMemcpy(buf.data,source,4096,cudaMemcpyHostToDevice));
    TRY47(cudaMemcpy(w,weights,4096,cudaMemcpyHostToDevice));
    TRY47(cudaMemcpy(l,locks,2256,cudaMemcpyHostToDevice));
    TRY47(cudaMemcpy(f,starts,size,cudaMemcpyHostToDevice));
    if(bonus>0){
        if(p==3)repair<3,47,true><<<count,256>>>(buf.data,f,cost,sweeps,seed,l,w,bonus,matched);
        else repair<5,47,true><<<count,256>>>(buf.data,f,cost,sweeps,seed,l,w,bonus,matched);
    }
    else if(p==3)repair<3,47><<<count,256>>>(buf.data,f,cost,sweeps,seed,l,w);
    else repair<5,47><<<count,256>>>(buf.data,f,cost,sweeps,seed,l,w);
    TRY47(cudaGetLastError());
    TRY47(cudaMemcpy(starts,f,size,cudaMemcpyDeviceToHost));
    TRY47(cudaMemcpy(scores,cost,count*sizeof(int),cudaMemcpyDeviceToHost));
    if(modes){
        if(p==3)defectRanks47<3><<<count,96>>>(buf.data,f,cost);
        else defectRanks47<5><<<count,96>>>(buf.data,f,cost);
        TRY47(cudaGetLastError());
        TRY47(cudaMemcpy(modes,cost,count*sizeof(int),cudaMemcpyDeviceToHost));
    }
    #undef TRY47
    return 0;
}
extern "C" __declspec(dllexport) int rank_modes47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus,int matched,int *modes){
    if(bonus<1||bonus>256||!modes)return -1;
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,bonus,matched!=0,modes);
}
extern "C" __declspec(dllexport) int rank_free47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights){
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,0);
}
extern "C" __declspec(dllexport) int rank_corner47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus){
    if(bonus<1||bonus>256)return -1;
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,bonus);
}
// Both sides protect the same determinant blocks. Locks still apply
// only on the perturbed treatment side.
extern "C" __declspec(dllexport) int rank_matched47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus){
    if(bonus<1||bonus>256)return -1;
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,bonus,true);
}
// Half a warp row-reduces one exact 16 x 16 matrix. The shift table
// encodes zero, one or two rank-one donors with independent coefficients.
namespace {
template<int P> __global__ void rankShifts(const unsigned char *data,const int *codes,int n,unsigned char *ranks){
    int row=threadIdx.x&15,slot=(threadIdx.x+blockIdx.x*blockDim.x)/16;
    if(slot>=n)return;
    unsigned mask=0xffffu<<((threadIdx.x&16)?16:0);
    int code=codes[slot];
    int x=code&63,y=(code>>6)&63,a=(code>>12)&7,b=(code>>15)&7;
    int v[16];
    #pragma unroll
    for(int k=0;k<16;k++){
        int i=16*row+k;
        v[k]=(data[i]+a*data[256*x+i]+b*data[256*y+i])%P;
    }
    bool used=false;
    int rank=0;
    #pragma unroll 1
    for(int j=0;j<16;j++){
        unsigned active=__ballot_sync(mask,!used && v[j]!=0);
        if((active&mask)==0)continue;
        int pick=(__ffs(active&mask)-1)&15;
        int pivot=__shfl_sync(mask,v[j],pick,16);
        int mult=v[j];
        used|=row==pick;
        // Multiplying by an invertible pivot avoids field division.
        #pragma unroll
        for(int k=0;k<16;k++){
            int w=__shfl_sync(mask,v[k],pick,16);
            if(!used&&k>j)v[k]=(pivot*v[k]+P*P-mult*w)%P;
        }
        rank++;
    }
    if(row==0)ranks[slot]=rank;
}
}
extern "C" __declspec(dllexport) int rank_shifts(unsigned char *data,int *codes,int n,int prime,unsigned char *ranks){
    if(n<=0||n>65536||(prime!=3&&prime!=5&&prime!=7))return -1;
    DeviceData buf;
    #define TRYSHIFT(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    TRYSHIFT(cudaMalloc(&buf.data,48*256+5*n));
    int *c=reinterpret_cast<int*>(buf.data+48*256);
    unsigned char *o=buf.data+48*256+4*n;
    TRYSHIFT(cudaMemcpy(buf.data,data,48*256,cudaMemcpyHostToDevice));
    TRYSHIFT(cudaMemcpy(c,codes,4*n,cudaMemcpyHostToDevice));
    if(prime==3)rankShifts<3><<<(n+7)/8,128>>>(buf.data,c,n,o);
    else if(prime==5)rankShifts<5><<<(n+7)/8,128>>>(buf.data,c,n,o);
    else rankShifts<7><<<(n+7)/8,128>>>(buf.data,c,n,o);
    TRYSHIFT(cudaGetLastError());
    TRYSHIFT(cudaMemcpy(ranks,o,n,cudaMemcpyDeviceToHost));
    #undef TRYSHIFT
    return 0;
}
// One block per ternary parent. Each thread tests a different deletion
// set. A 64-bit mask holds a full 8x8 row of a tensor flattening.
namespace {
struct Tri64 {unsigned long long a,b;};
__device__ inline Tri64 plus64(Tri64 x,Tri64 y){
    auto a=~(x.a|x.b),b=~(y.a|y.b);
    return {(x.a&b)|(y.a&a)|(x.b&y.b),(x.b&b)|(y.b&a)|(x.a&y.a)};
}
__device__ inline Tri64 scale64(Tri64 x,int d){
    return d==0?Tri64{0,0}:d==1?x:Tri64{x.b,x.a};
}
__global__ void tail3(const float *starts,const unsigned char *target,unsigned *result){
    __shared__ Tri64 outer[3][15],err[3][8];
    __shared__ unsigned best[2],flags[4];
    const int tid=threadIdx.x;
    const float *x=starts+blockIdx.x*360;
    if(tid<2)best[tid]=0xffffffffu;
    if(tid<4)flags[tid]=0;
    if(tid<45){
        int a=tid/15,t=tid%15;
        int b=t*24+8*((a+1)%3),c=t*24+8*((a+2)%3);
        Tri64 v={0,0};
        for(int k=0;k<64;k++){
            int z=int(x[b+k/8])*int(x[c+k%8])%3;
            v.a|=static_cast<unsigned long long>(z==1)<<k;
            v.b|=static_cast<unsigned long long>(z==2)<<k;
        }
        outer[a][t]=v;
    }
    __syncthreads();
    if(tid<24){
        int a=tid/8,i=tid%8;
        Tri64 v={0,0};
        for(int k=0;k<64;k++){
            int j=(i<<(6-3*a))+((k/8)<<(6-3*((a+1)%3)))+((k%8)<<(6-3*((a+2)%3)));
            v.a|=static_cast<unsigned long long>(target[j]==1)<<k;
            v.b|=static_cast<unsigned long long>(target[j]==2)<<k;
        }
        for(int t=0;t<15;t++)v=plus64(v,scale64(outer[a][t],(3-int(x[24*t+8*a+i]))%3));
        err[a][i]=v;
    }
    __syncthreads();
    if(tid<120){
        int u=tid,v=-1;
        if(tid>=15){v=tid-15;u=1;while(v>=u){v-=u;u++;}}
        int sum=0,largest=0;
        for(int a=0;a<3;a++){
            Tri64 rows[8];
            #pragma unroll
            for(int j=0;j<8;j++){
                Tri64 r=plus64(err[a][j],scale64(outer[a][u],int(x[24*u+8*a+j])));
                if(v>=0)r=plus64(r,scale64(outer[a][v],int(x[24*v+8*a+j])));
                rows[j]=r;
            }
            int rank=0;
            #pragma unroll
            for(int j=0;j<8;j++){
                Tri64 r=rows[j];
                auto nz=r.a|r.b;
                if(!nz)continue;
                rank++;
                auto bit=nz&(-nz);
                Tri64 pivot=scale64(r,(r.a&bit)?2:1);
                #pragma unroll
                for(int k=j+1;k<8;k++){
                    int d=(rows[k].a&bit)?1:(rows[k].b&bit)?2:0;
                    rows[k]=plus64(rows[k],scale64(pivot,d));
                }
            }
            sum+=rank;largest=max(rank,largest);
        }
        atomicMin(&best[tid>=15],unsigned(sum*256+tid));
        if(largest<=(tid<15?1:2))atomicOr(&flags[tid/32],1u<<(tid%32));
    }
    __syncthreads();
    if(tid<6)result[6*blockIdx.x+tid]=tid<2?best[tid]:flags[tid-2];
}
}
extern "C" __declspec(dllexport) int rank_tail3(float *starts,unsigned char *target,int n,unsigned *result){
    if(n<=0||n>65536)return -1;
    DeviceData buf;
    #define TRYT(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    size_t bytes=n*360*sizeof(float);
    TRYT(cudaMalloc(&buf.data,bytes+512+24*n));
    auto out=reinterpret_cast<unsigned*>(buf.data+bytes+512);
    TRYT(cudaMemcpy(buf.data,starts,bytes,cudaMemcpyHostToDevice));
    TRYT(cudaMemcpy(buf.data+bytes,target,512,cudaMemcpyHostToDevice));
    tail3<<<n,128>>>(reinterpret_cast<float*>(buf.data),buf.data+bytes,out);
    TRYT(cudaGetLastError());
    TRYT(cudaMemcpy(result,out,n*24,cudaMemcpyDeviceToHost));
    #undef TRYT
    return 0;
}

// Meet in the middle over the two halves of a ternary 4x4 contraction.
// Entry i of a mask is one product. Opposite signs cancel on addition.
namespace {
struct Signed47 { unsigned long long pos,neg; };
__global__ void halfWords47(const unsigned char *f,Signed47 *table){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    if(z>=6561)return;
    int half=blockIdx.y,off=16*(half/2)+8*(half%2);
    int d[8],q=z;
    #pragma unroll
    for(int j=0;j<8;j++){d[j]=q%3;q/=3;}
    unsigned long long pos=0,neg=0;
    for(int t=0;t<47;t++){
        int sum=0;
        #pragma unroll
        for(int j=0;j<8;j++)sum+=d[j]*f[t*48+off+j];
        if(sum%3==1)pos|=1ULL<<t;
        if(sum%3==2)neg|=1ULL<<t;
    }
    table[half*6561+z]={pos,neg};
}
__device__ int contractionRank47(int q){
    unsigned basis[4]={};int rank=0;
    for(int row=0;row<4;row++){
        int x=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            int v=q%3;q/=3;
            if(v)x|=1<<(j+8*(v-1));
        }
        while(x){
            int j=__ffs((x|(x>>8))&15)-1;
            bool plus=(x>>j)&1;
            if(!basis[j]){basis[j]=plus?x:neg3v(x);rank++;break;}
            x=add3v(x,plus?neg3v(basis[j]):basis[j]);
        }
    }
    return rank;
}
__global__ void scanWords47(const Signed47 *data,const int *unit,int *out){
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t>=21523360)return;
    int a=blockIdx.y;
    int x=t<3280?0:unit[(t-3280)/6561],y=t<3280?unit[t]:(t-3280)%6561;
    const Signed47 l=data[2*a*6561+x],r=data[(2*a+1)*6561+y];
    int support=__popcll((l.pos|l.neg|r.pos|r.neg)&~((l.pos&r.neg)|(l.neg&r.pos)));
    if(support>=16)return;
    int id=x+y*6561;
    int rank=contractionRank47(id),shortage=4*rank-support;
    if(shortage>0){
        atomicAdd(out+8*a+rank,1);
        atomicMax(out+8*a,(shortage<<26)|id);
    }
}
}
extern "C" __declspec(dllexport) int rank_support47(unsigned char *terms,int *unit,int *out){
    DeviceData buf;
    #define SUPPORT(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    const size_t bytes=6*6561*sizeof(Signed47);
    SUPPORT(cudaMalloc(&buf.data,bytes+2256+(3280+24)*sizeof(int)));
    auto table=reinterpret_cast<Signed47*>(buf.data);
    unsigned char *f=buf.data+bytes;
    int *directions=reinterpret_cast<int*>(f+2256);
    int *results=directions+3280;
    SUPPORT(cudaMemcpy(f,terms,2256,cudaMemcpyHostToDevice));
    SUPPORT(cudaMemcpy(directions,unit,3280*sizeof(int),cudaMemcpyHostToDevice));
    SUPPORT(cudaMemset(results,0,24*sizeof(int)));
    halfWords47<<<dim3((6561+255)/256,6),256>>>(f,table);
    SUPPORT(cudaGetLastError());
    scanWords47<<<dim3((21523360+255)/256,3),256>>>(table,directions,results);
    SUPPORT(cudaGetLastError());
    SUPPORT(cudaMemcpy(out,results,24*sizeof(int),cudaMemcpyDeviceToHost));
    #undef SUPPORT
    return 0;
}

// Gather the weakest contractions of each mode, including those one
// product above the lower bound. IDs are projective base-three vectors.
namespace {
constexpr int watchCap=4096, watchBase=43046721;
__global__ void collect47(const Signed47 *data,const int *unit,int *out){
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t>=21523360)return;
    int a=blockIdx.y;
    int x=t<3280?0:unit[(t-3280)/6561],y=t<3280?unit[t]:(t-3280)%6561;
    const Signed47 l=data[2*a*6561+x],r=data[(2*a+1)*6561+y];
    int support=__popcll((l.pos|l.neg|r.pos|r.neg)&~((l.pos&r.neg)|(l.neg&r.pos)));
    if(support>17)return;
    int id=x+y*6561,gap=4*contractionRank47(id)-support;
    if(gap>=-1){
        int slot=atomicAdd(out+a,1);
        if(slot<watchCap)out[3+a*watchCap+slot]=(gap+1)*watchBase+id;
    }
}
// Score one signed change in each group of eight threads. Every step
// updates the full residual and all watched codewords exactly.
__global__ void watch47(const unsigned char *target,unsigned char *starts,const int *list,
                        int *out,unsigned seed,int strength,int steps){
    __shared__ unsigned char f[2256],e[4096],words[384][47],dir[384][16];
    __shared__ int gap[384],choices[32],pick;
    int tid=threadIdx.x,lane=blockIdx.x;
    starts+=lane*2256;
    for(int i=tid;i<2256;i+=256)f[i]=starts[i];
    __syncthreads();
    for(int i=tid;i<4096;i+=256){
        int z=target[i]+3*256;
        for(int t=0;t<2256;t+=48)z-=f[t+i/256]*f[t+16+(i/16)%16]*f[t+32+i%16];
        e[i]=z%3;
    }
    for(int s=tid;s<384;s+=256){
        int id=list[s],val=id;
        for(int i=0;i<16;i++){dir[s][i]=val%3;val/=3;}
        int deficit=4*contractionRank47(id);
        for(int t=0;t<47;t++){
            int z=0;
            for(int i=0;i<16;i++)z+=dir[s][i]*f[t*48+16*(s/128)+i];
            words[s][t]=z%3;
            deficit-=z%3!=0;
        }
        gap[s]=deficit;
    }
    __syncthreads();
    int factor=(lane&1)?(strength<0?1:strength):0;
    int scale=strength<0?-strength:1;
    unsigned state=seed+2654435761u*unsigned(lane/2);
    state=1664525u*state+1013904223u;
    int start=state%141;
    for(int step=0;step<steps;step++){
        int leg=(start+step*53)%141;
        int a=leg%3,b=(a+1)%3,c=(a+2)%3,t=leg/3,base=t*48;
        int h=tid/8,i=h/2,d=h%2+1,j=tid%8;
        int gain=0;
        for(int k=j;k<256;k+=8){
            int pos=(i<<(8-4*a))+((k/16)<<(8-4*b))+((k%16)<<(8-4*c));
            int change=f[base+16*b+k/16]*f[base+16*c+k%16]*d;
            gain+=int(e[pos]!=0)-int((e[pos]+9-change)%3!=0);
        }
        if(j==0){
            int old=cornerDet<3>(f,e,a,b,c,i,base,0,false,0);
            int add=cornerDet<3>(f,e,a,b,c,i,base,0,false,1);
            int now=(old+(add-old)*d)%3;
            gain+=128*(int(now!=0)-int(old!=0));
        }
        gain*=scale;
        if(factor)for(int s=128*a+j;s<128*(a+1);s+=8){
            int prev=words[s][t],next=(prev+d*dir[s][i])%3;
            int cur=gap[s],after=cur+int(prev!=0)-int(next!=0);
            gain+=factor*(max(0,cur)-max(0,after));
        }
        for(int l=4;l>0;l/=2)gain+=__shfl_xor_sync(0xffffffff,gain,l,8);
        state=1664525u*state+1013904223u;
        if(j==0)choices[h]=gain*1024+int((state+h*71u)%32)*32+h;
        __syncthreads();
        if(tid==0){
            int best=0;
            for(int k=0;k<32;k++)best=max(best,choices[k]);
            pick=best>=1024?best%32:-1;
        }
        __syncthreads();
        if(pick>=0){
            int row=pick/2,inc=1+pick%2;
            int pos=(row<<(8-4*a))+((tid/16)<<(8-4*b))+((tid%16)<<(8-4*c));
            int change=f[base+16*b+tid/16]*f[base+16*c+tid%16]*inc;
            e[pos]=(e[pos]+9-change)%3;
            if(tid==0)f[base+16*a+row]=(f[base+16*a+row]+inc)%3;
            if(tid<128){
                int s=a*128+tid,prev=words[s][t],next=(prev+inc*dir[s][row])%3;
                words[s][t]=next;
                gap[s]+=int(prev!=0)-int(next!=0);
            }
        }
        __syncthreads();
    }
    for(int i=tid;i<2256;i+=256)starts[i]=f[i];
    int bad=0,pen=0;
    if(tid<48){
        int axis=tid/16;
        if(cornerDet<3>(f,e,axis,(axis+1)%3,(axis+2)%3,tid%16,0,0,false,0)==0)bad+=4097;
    }
    for(int i=tid;i<4096;i+=256)bad+=e[i]!=0;
    for(int i=tid;i<384;i+=256)pen+=max(0,gap[i]);
    for(int l=16;l>0;l/=2){
        bad+=__shfl_xor_sync(0xffffffff,bad,l);
        pen+=__shfl_xor_sync(0xffffffff,pen,l);
    }
    if(tid%32==0){atomicAdd(out+2*lane,bad);atomicAdd(out+2*lane+1,pen);}
}
}
extern "C" __declspec(dllexport) int rank_watch47(unsigned char *parent,int *unit,unsigned char *target,
    unsigned char *starts,int count,int *selected,int *scores,unsigned seed,int strength,int steps){
    if(count<2||count>4096||count%2||strength< -256||strength>256||steps<1||steps>1024)return -1;
    DeviceData buf;
    #define WATCH(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    size_t tableBytes=6*6561*sizeof(Signed47);
    int bytes=4*(3+3*watchCap);
    size_t work=tableBytes+2256+4*3280+bytes;
    size_t lanes=4096+2256*count+4*384+8*count;
    WATCH(cudaMalloc(&buf.data,work>lanes?work:lanes));
    auto table=reinterpret_cast<Signed47*>(buf.data);
    auto terms=buf.data+tableBytes;
    auto codes=reinterpret_cast<int*>(terms+2256);
    auto raw=codes+3280;
    WATCH(cudaMemcpy(terms,parent,2256,cudaMemcpyHostToDevice));
    WATCH(cudaMemcpy(codes,unit,3280*4,cudaMemcpyHostToDevice));
    WATCH(cudaMemset(raw,0,12));
    halfWords47<<<dim3((6561+255)/256,6),256>>>(terms,table);
    WATCH(cudaGetLastError());
    collect47<<<dim3((21523360+255)/256,3),256>>>(table,codes,raw);
    WATCH(cudaGetLastError());
    int host[3+3*watchCap];
    WATCH(cudaMemcpy(host,raw,bytes,cudaMemcpyDeviceToHost));
    for(int a=0;a<3;a++){
        int *line=host+3+a*watchCap;
        int n=host[a]>watchCap?watchCap:host[a];
        std::sort(line,line+n);
        for(int i=0;i<128;i++)selected[a*128+i]=i<n?line[n-1-i]%watchBase:0;
    }
    auto f=buf.data+4096;
    auto list=reinterpret_cast<int*>(f+count*2256);
    auto out=list+384;
    WATCH(cudaMemcpy(buf.data,target,4096,cudaMemcpyHostToDevice));
    WATCH(cudaMemcpy(f,starts,count*2256,cudaMemcpyHostToDevice));
    WATCH(cudaMemcpy(list,selected,384*4,cudaMemcpyHostToDevice));
    WATCH(cudaMemset(out,0,8*count));
    watch47<<<count,256>>>(buf.data,f,list,out,seed,strength,steps);
    WATCH(cudaGetLastError());
    WATCH(cudaMemcpy(starts,f,count*2256,cudaMemcpyDeviceToHost));
    WATCH(cudaMemcpy(scores,out,count*8,cudaMemcpyDeviceToHost));
    #undef WATCH
    return 0;
}





// If d independent slices admit r products, the slice space is spanned
// by matrices of rank <= r-d+1. Enumerate projective directions once.
namespace {
template<int P>
__global__ void sliceLines(const unsigned char* input,int* output){
    int task=blockIdx.y;
    auto data=input+1004*task;
    int d=data[0],rows=data[1],cols=data[2],cap=data[3];
    int* dst=output+257*task;
    __shared__ unsigned char cube[1000];
    for(int j=threadIdx.x;j<d*rows*cols;j+=blockDim.x)cube[j]=data[4+j];
    __syncthreads();
    int limit=0;
    for(int i=0;i<d;i++)limit=limit*P+1;
    for(int id=blockIdx.x*blockDim.x+threadIdx.x;id<limit;id+=blockDim.x*gridDim.x){
        int n=id,power=1;
        while(n>=power){n-=power;power*=P;}
        int code=power+n;
        int line[10],basis[30],pivot[3],rank=0;
        for(int j=0;j<rows&&rank<=cap;j++){
            #pragma unroll
            for(int k=0;k<10;k++)line[k]=0;
            int z=code;
            for(int i=0;z;i++,z/=P){
                int v=z%P;
                if(v)for(int k=0;k<cols;k++)line[k]+=v*cube[(i*rows+j)*cols+k];
            }
            for(int i=0;i<rank;i++){
                int w=line[pivot[i]]%P;
                if(w)for(int k=0;k<cols;k++)line[k]+=(P-w)*basis[10*i+k];
            }
            int h=0;
            while(h<cols&&line[h]%P==0)h++;
            if(h==cols)continue;
            if(rank==cap){rank++;break;}
            int inv=1;
            while((inv*line[h])%P!=1)inv++;
            pivot[rank]=h;
            for(int k=0;k<cols;k++)basis[10*rank+k]=line[k]*inv%P;
            rank++;
        }
        if(rank<=cap){
            int idx=atomicAdd(dst,1);
            if(idx<256)dst[idx+1]=code;
        }
    }
}
}
extern "C" __declspec(dllexport) int rank_slice_lines(unsigned char* input,int* output,int count,int p){
    if(!input||!output||count<1||count>128||(p!=3&&p!=5&&p!=7))return -1;
    int biggest=0;
    for(int i=0;i<count;i++){
        auto data=input+i*1004;
        for(int j=0;j<4;j++)if(data[j]<1||data[j]>(j==3?3:10))return -2;
        if(p==7&&data[0]>8)return -2;
        int n=0;
        for(int j=0;j<data[0];j++)n=n*p+1;
        if(n>biggest)biggest=n;
    }
    DeviceData buf;
    int bytes=count*1004,results=count*257*sizeof(int);
    #define SLINE(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    SLINE(cudaMalloc(&buf.data,bytes+results));
    int* dst=reinterpret_cast<int*>(buf.data+bytes);
    SLINE(cudaMemcpy(buf.data,input,bytes,cudaMemcpyHostToDevice));
    SLINE(cudaMemset(dst,0,results));
    dim3 grid(std::min(256,(biggest+127)/128),count);
    if(p==3)sliceLines<3><<<grid,128>>>(buf.data,dst);
    else if(p==5)sliceLines<5><<<grid,128>>>(buf.data,dst);
    else sliceLines<7><<<grid,128>>>(buf.data,dst);
    SLINE(cudaGetLastError());
    SLINE(cudaMemcpy(output,dst,results,cudaMemcpyDeviceToHost));
    #undef SLINE
    return 0;
}
