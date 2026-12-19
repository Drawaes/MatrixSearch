#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr int H=5;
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
// Direct residuals keep the loss meaningful when two products nearly cancel.
__device__ double loss(double *x,double *e,int n){
    double v=0;
    EACH(h,4096){
        int a=h>>8,b=(h>>4)&15,c=h&15;
        double w=-double(a%4==b/4 && b%4==c/4 && c%4==a/4);
        for(int t=0;t<n;t+=48)w+=x[t+a]*x[t+16+b]*x[t+32+c];
        e[h]=w;v+=w*w;
    }
    return sum(v)*0.5;
}
__device__ void gradient(double *x,double *e,double *g,int n){
    EACH(i,n){
        int t=i/48*48,l=i%48/16,a=i%16;
        int stride=l==0?256:l==1?16:1;
        int sb=l==0?16:l==1?1:256,sc=l==0?1:l==1?256:16;
        double v=0;
        for(int b=0;b<16;b++){
            double u=0;
            #pragma unroll
            for(int c=0;c<16;c++)u+=x[t+(l+2)%3*16+c]*e[a*stride+b*sb+c*sc];
            v+=u*x[t+(l+1)%3*16+b];
        }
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
__global__ void optimize(double *data,double *work,double *report,int n,int steps,int history,Projection proj){
    int lane=blockIdx.x;
    double *x=data+lane*n,*p=work+lane*((5+2*H)*n+4096);
    double *g=p+n,*z=g+n,*gz=z+n,*S=gz+n,*Y=S+H*n,*e=Y+H*n;
    double rho[H],alpha[H],gamma=1;
    int next=0,used=0,calls=1,accepted=0;
    double f=loss(x,e,n),initial=f;
    gradient(x,e,g,n);
    proj.apply(g,e,n);
    double g0=dot(g,g,n);
    for(int k=0;k<steps && f>1.e-24;k++){
        EACH(i,n)p[i]=g[i];
        __syncthreads();
        for(int h=1;h<=used;h++){
            int j=(next+H-h)%H;
            alpha[j]=rho[j]*dot(S+j*n,p,n);
            EACH(i,n)p[i]-=alpha[j]*Y[j*n+i];
            __syncthreads();
        }
        EACH(i,n)p[i]*=gamma;
        __syncthreads();
        for(int h=used;h>=1;h--){
            int j=(next+H-h)%H;
            double beta=rho[j]*dot(Y+j*n,p,n);
            EACH(i,n)p[i]+=(alpha[j]-beta)*S[j*n+i];
            __syncthreads();
        }
        double slope=dot(g,p,n),a=used?1.:min(1.,1./sqrt(slope)),trial=0;
        if(!(slope>0))break;
        bool ok=false;
        for(int h=0;h<60;h++){
            EACH(i,n)z[i]=x[i]-a*p[i];
            __syncthreads();
            trial=loss(z,e,n);calls++;
            if(trial<=f-1.e-4*a*slope){ok=true;break;}
            a*=.5;
        }
        if(!ok)break;
        gradient(z,e,gz,n);
        proj.apply(gz,e,n);
        double sy=0,yy=0;
        EACH(i,n){
            double y=gz[i]-g[i];sy+=(z[i]-x[i])*y;yy+=y*y;
        }
        sy=sum(sy);yy=sum(yy);
        if(history && sy>1.e-24 && yy>0){
            EACH(i,n){S[next*n+i]=z[i]-x[i];Y[next*n+i]=gz[i]-g[i];}
            rho[next]=1./sy;gamma=sy/yy;
            next=(next+1)%H;used=min(used+1,H);
        }
        EACH(i,n){x[i]=z[i];g[i]=gz[i];}
        __syncthreads();
        f=trial;accepted++;
    }
    if(threadIdx.x==0){
        report[5*lane]=2*initial;report[5*lane+1]=2*f;report[5*lane+2]=g0;
        report[5*lane+3]=accepted;report[5*lane+4]=calls;
    }
}
struct Memory{
    double *ptr=nullptr;
    ~Memory(){if(ptr)cudaFree(ptr);}
};
}
#define CHECK(x) do{auto err=(x);if(err!=cudaSuccess)return int(err);}while(0)
extern "C" __declspec(dllexport) int polish_projected(double *data,double *stats,int r,int count,int steps,int history,float *ms,
                int dim,int *offset,int *index,double *weight){
    Memory x,work,s,sparse;
    Projection projection{};
    if(dim){
        int rows=dim+r*48,nnz=offset[rows];
        size_t a=sizeof(double)*nnz,b=sizeof(int)*nnz,c=sizeof(int)*(rows+1);
        CHECK(cudaMalloc(&sparse.ptr,a+b+c));
        int *ix=(int*)(sparse.ptr+nnz);
        CHECK(cudaMemcpy(sparse.ptr,weight,a,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ix,index,b,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ix+nnz,offset,c,cudaMemcpyHostToDevice));
        projection={ix+nnz,ix,sparse.ptr,dim};
    }
    size_t bytes=count*r*48*sizeof(double),sb=count*5*sizeof(double);
    CHECK(cudaMalloc(&x.ptr,bytes));CHECK(cudaMalloc(&work.ptr,bytes*(5+2*H)+count*4096*sizeof(double)));
    CHECK(cudaMalloc(&s.ptr,sb));CHECK(cudaMemcpy(x.ptr,data,bytes,cudaMemcpyHostToDevice));
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));CHECK(cudaEventRecord(a));
    optimize<<<count,256>>>(x.ptr,work.ptr,s.ptr,r*48,steps,history,projection);
    CHECK(cudaGetLastError());CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));
    CHECK(cudaEventElapsedTime(ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);
    CHECK(cudaMemcpy(data,x.ptr,bytes,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(stats,s.ptr,sb,cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" __declspec(dllexport) int polish(double *data,double *stats,int r,int count,int steps,int history,float *ms){
    return polish_projected(data,stats,r,count,steps,history,ms,0,nullptr,nullptr,nullptr);
}
