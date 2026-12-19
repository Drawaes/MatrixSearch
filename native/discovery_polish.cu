#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <map>
#include <mutex>

namespace {
constexpr int H=12;
constexpr int CachedRank=48;
constexpr int VectorStride=3*48+3; // iterate, trial, direction and three squared leg norms
__host__ __device__ constexpr int workStride(int rank,bool history,bool cached){
    return rank*((2+(history?2*H:0))*48+(cached?0:VectorStride));
}
__device__ double sum(double v){
    __shared__ double s[8];
    int id=threadIdx.x;
    for(int i=16;i;i/=2)v+=__shfl_down_sync(0xffffffff,v,i);
    if(id%32==0)s[id/32]=v;
    __syncthreads();
    double a=0;
    for(int i=0;i<8;i++)a+=s[i];
    __syncthreads();
    return a;
}
#define EACH(i,n) for(int i=threadIdx.x;i<(n);i+=256)
__device__ double dot(double *x,double *y,int n){
    double v=0;
    EACH(i,n)v+=x[i]*y[i];
    return sum(v);
}
// Pad both tensor strides so a warp reading along any leg spreads across banks.
constexpr int Plane=16*17+1;
struct Loss {
    double sse,objective;
};
// Direct residuals keep the loss meaningful when two products nearly cancel.
__device__ Loss loss(const double *x,double *e,int n,double lambda,double *norm){
    double v=0;
    int b=threadIdx.x/16,c=threadIdx.x%16;
    // Reuse the second and third legs across four independent accumulators.
    for(int a=0;a<16;a+=4){
        double w[4];
        #pragma unroll
        for(int j=0;j<4;j++)w[j]=-double(j==b/4 && b%4==c/4 && c%4==a/4);
        for(int t=0;t<n;t+=48){
            double y=x[t+16+b],z=x[t+32+c];
            #pragma unroll
            for(int j=0;j<4;j++)w[j]+=x[t+a+j]*y*z;
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            e[(a+j)*Plane+b*17+c]=w[j];
            v+=w[j]*w[j];
        }
    }
    double sse=sum(v),penalty=0;
    if(lambda){
        EACH(i,n){
            double q=x[i]*x[i];
            // Each leg occupies exactly half a warp, including the last partial warp.
            unsigned mask=0xffffu<<(threadIdx.x&16);
            for(int d=8;d;d/=2)q+=__shfl_down_sync(mask,q,d,16);
            if(i%16==0)norm[i/16]=q;
        }
        __syncthreads();
        EACH(t,n/48)penalty+=norm[3*t]*norm[3*t+1]*norm[3*t+2];
        penalty=lambda*sum(penalty);
    }
    return {sse,0.5*(sse+penalty)};
}
__device__ void gradient(const double *x,const double *e,double *g,int n,double lambda,const double *norm){
    EACH(i,n){
        int t=i/48*48,l=i%48/16,a=i%16;
        int stride=l==0?Plane:l==1?17:1;
        int sb=l==0?17:l==1?1:Plane,sc=l==0?1:l==1?Plane:17;
        double v=0;
        for(int b=0;b<16;b++){
            double u=0;
            #pragma unroll
            for(int c=0;c<16;c++)u+=x[t+(l+2)%3*16+c]*e[a*stride+b*sb+c*sc];
            v+=u*x[t+(l+1)%3*16+b];
        }
        // Differentiate the half objective directly, including at a zero leg.
        if(lambda)v+=lambda*x[i]*norm[t/16+(l+1)%3]*norm[t/16+(l+2)%3];
        g[i]=v;
    }
    __syncthreads();
}

// The orthonormal columns Q span a catalog template. Store Q^T, Q in
// consecutive CSR rows. Apply Q Q^T to each gradient before the two-loop update.
struct Projection {
    const int *offset,*index;
    const double *weight;
    int dim;
    __device__ void apply(double *g,double *temp,int n){
        if(!dim)return;
        EACH(i,dim){
            double v=0;
            for(int t=offset[i];t<offset[i+1];t++)v+=weight[t]*g[index[t]];
            temp[i]=v;
        }
        __syncthreads();
        EACH(i,n){
            double v=0;
            for(int t=offset[i+dim];t<offset[i+dim+1];t++)v+=weight[t]*temp[index[t]];
            g[i]=v;
        }
        __syncthreads();
    }
};
__global__ void optimize(double *data,double *work,double *report,int n,int steps,int history,
                         Projection proj,double lambda,bool cached){
    __shared__ double e[16*Plane],rho[H],alpha[H];
    extern __shared__ double vectors[];
    int lane=blockIdx.x;
    int stride=workStride(n/48,history!=0,cached);
    double *g=work+size_t(lane)*stride,*gz=g+n;
    double *x=cached?vectors:gz+n,*z=x+n,*p=z+n,*norm=p+n;
    double *S=cached?gz+n:norm+n/16,*Y=S+(history?H*n:0);
    data+=size_t(lane)*n;
    EACH(i,n)x[i]=data[i];
    __syncthreads();
    double gamma=1;
    int next=0,used=0,calls=1,accepted=0;
    Loss f=loss(x,e,n,lambda,norm);
    double initial=f.sse;
    gradient(x,e,g,n,lambda,norm);
    proj.apply(g,p,n);
    double g0=dot(g,g,n);
    for(int k=0;k<steps && f.objective>1.e-24;k++){
        EACH(i,n)p[i]=g[i];
        for(int h=1;h<=used;h++){
            int j=(next+H-h)%H;
            double a=rho[j]*dot(S+j*n,p,n);
            if(threadIdx.x==0)alpha[j]=a;
            EACH(i,n)p[i]-=a*Y[j*n+i];
        }
        EACH(i,n)p[i]*=gamma;
        for(int h=used;h>=1;h--){
            int j=(next+H-h)%H;
            double beta=rho[j]*dot(Y+j*n,p,n);
            EACH(i,n)p[i]+=(alpha[j]-beta)*S[j*n+i];
        }
        double slope=dot(g,p,n);
        if(!(slope>0) || !isfinite(slope) || !isfinite(f.objective))break;
        double a=used?1.:min(1.,1./sqrt(slope));
        Loss trial{};
        bool ok=false;
        for(int h=0;h<60;h++){
            EACH(i,n)z[i]=x[i]-a*p[i];
            __syncthreads();
            trial=loss(z,e,n,lambda,norm);calls++;
            if(trial.objective<=f.objective-1.e-4*a*slope){ok=true;break;}
            a*=.5;
        }
        if(!ok)break;
        gradient(z,e,gz,n,lambda,norm);
        proj.apply(gz,p,n);
        double sy=0,yy=0;
        EACH(i,n){
            double y=gz[i]-g[i];sy+=(z[i]-x[i])*y;yy+=y*y;
        }
        sy=sum(sy);yy=sum(yy);
        if(history && sy>1.e-24 && yy>0 && isfinite(sy) && isfinite(yy)){
            EACH(i,n){S[next*n+i]=z[i]-x[i];Y[next*n+i]=gz[i]-g[i];}
            if(threadIdx.x==0)rho[next]=1./sy;
            gamma=sy/yy;
            next=(next+1)%H;used=min(used+1,H);
        }
        EACH(i,n){x[i]=z[i];g[i]=gz[i];}
        __syncthreads();
        f=trial;accepted++;
    }
    EACH(i,n)data[i]=x[i];
    if(threadIdx.x==0){
        report[5*lane]=initial;report[5*lane+1]=f.sse;report[5*lane+2]=g0;
        report[5*lane+3]=accepted;report[5*lane+4]=calls;
    }
}
// CUDA owns these allocations and events until context teardown. Calls are
// synchronous, so one workspace per device serves different host threads.
struct Buffer {
    double *ptr=nullptr;
    size_t capacity=0;
    cudaError_t reserve(size_t bytes){
        if(bytes<=capacity)return cudaSuccess;
        if(ptr){
            cudaError_t rc=cudaFree(ptr);
            if(rc!=cudaSuccess)return rc;
            ptr=nullptr;
            capacity=0;
        }
        cudaError_t rc=cudaMalloc(&ptr,bytes);
        if(rc==cudaSuccess)capacity=bytes;
        return rc;
    }
};
struct Workspace {
    Buffer batch,sparse;
    cudaEvent_t begin=nullptr,end=nullptr;
    bool cacheVectors=false;
};
#define CHECK(x) do{auto err=(x);if(err!=cudaSuccess)return int(err);}while(0)
int run(double *data,double *stats,int r,int count,int steps,int history,float *ms,double lambda,
        int dim=0,int *offset=nullptr,int *index=nullptr,double *weight=nullptr){
    if(!data||!stats||!ms||r<1||r>INT_MAX/workStride(1,true,false)||count<1||count>INT_MAX/5||
       steps<0||steps>(INT_MAX-1)/60||!std::isfinite(lambda)||lambda<0||dim<0||dim>48*r||
       (dim&&(!offset||!weight||!index)))return int(cudaErrorInvalidValue);
    static std::mutex lock;
    static std::map<int,Workspace> devices;
    std::lock_guard<std::mutex> guard(lock);
    int device;
    CHECK(cudaGetDevice(&device));
    Workspace &ws=devices[device];
    if(!ws.begin){
        int limit;
        CHECK(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
        ws.cacheVectors=limit>=96*1024;
        if(ws.cacheVectors)
            CHECK(cudaFuncSetAttribute(optimize,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       CachedRank*VectorStride*sizeof(double)));
        CHECK(cudaEventCreate(&ws.begin));
    }
    if(!ws.end)CHECK(cudaEventCreate(&ws.end));
    Projection projection{};
    int n=r*48;
    if(dim){
        int rows=dim+n,nnz=offset[rows];
        if(nnz<=0)return int(cudaErrorInvalidValue);
        size_t a=sizeof(double)*nnz,b=sizeof(int)*nnz,c=sizeof(int)*(rows+1);
        CHECK(ws.sparse.reserve(a+b+c));
        double *w=ws.sparse.ptr;
        int *ix=(int*)(w+nnz);
        CHECK(cudaMemcpy(w,weight,a,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ix,index,b,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ix+nnz,offset,c,cudaMemcpyHostToDevice));
        projection={ix+nnz,ix,w,dim};
    }
    bool cached=ws.cacheVectors && r<=CachedRank;
    size_t shared=cached?VectorStride*r*sizeof(double):0;
    size_t elements=size_t(count)*n,sb=count*5*sizeof(double);
    size_t scratch=size_t(count)*workStride(r,history!=0,cached);
    CHECK(ws.batch.reserve((elements+scratch)*sizeof(double)+sb));
    double *x=ws.batch.ptr,*work=x+elements,*report=work+scratch;
    CHECK(cudaMemcpy(x,data,elements*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(ws.begin));
    optimize<<<count,256,shared>>>(x,work,report,n,steps,history,projection,lambda,cached);
    CHECK(cudaGetLastError());CHECK(cudaEventRecord(ws.end));CHECK(cudaEventSynchronize(ws.end));
    CHECK(cudaEventElapsedTime(ms,ws.begin,ws.end));
    CHECK(cudaMemcpy(data,x,elements*sizeof(double),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(stats,report,sb,cudaMemcpyDeviceToHost));
    return 0;
}
}
extern "C" __declspec(dllexport) int polish_projected_regularized(double *data,double *stats,int r,int count,
        int steps,int history,float *ms,int dim,int *offset,int *index,double *weight,double lambda){
    return run(data,stats,r,count,steps,history,ms,lambda,dim,offset,index,weight);
}
extern "C" __declspec(dllexport) int polish_projected(double *data,double *stats,int r,int count,int steps,int history,float *ms,
                int dim,int *offset,int *index,double *weight){
    return run(data,stats,r,count,steps,history,ms,0,dim,offset,index,weight);
}
extern "C" __declspec(dllexport) int polish_regularized(double *data,double *stats,int r,int count,int steps,int history,float *ms,double lambda){
    return run(data,stats,r,count,steps,history,ms,lambda);
}
extern "C" __declspec(dllexport) int polish(double *data,double *stats,int r,int count,int steps,int history,float *ms){
    return run(data,stats,r,count,steps,history,ms,0);
}
