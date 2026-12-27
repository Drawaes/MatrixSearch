// Independent restarts of a finite-field linear mode subproblem. A block
// owns one RHS. Each caller checks the full tensor and rank conditions.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using byte = unsigned char;

__device__ unsigned draw(unsigned &x){
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

// Odd restarts solve a randomized minor before voting. All 16 fibres
// share its row order and active columns. Wider orbit systems cycle through
// blocks of 47 variables. Dependent columns stay at zero. A minor can be
// inconsistent, so always score the resulting point on ALL equations.
template<int P>
__device__ void minorSolve(const int *offset,const int *terms,byte *error,byte *point,
                           int rows,int cols,unsigned seed){
    constexpr int width=47;
    __shared__ byte a[width][width+1];
    __shared__ int row[width], pivot[width], source, inverse;
    int lane=threadIdx.x, n=min(rows,width), k=min(cols,width);
    int start=draw(seed)%cols;
    if(!lane){
        // Floyd sampling without replacement, including for non-power-of-two sizes.
        for(int i=0;i<n;i++){
            int last=rows-n+i, pick=draw(seed)%(last+1);
            for(int j=0;j<i;j++)if(row[j]==pick){pick=last;break;}
            row[i]=pick;
        }
    }
    __syncthreads();
    if(lane<n)a[lane][k]=error[row[lane]];
    for(int pos=lane;pos<n*k;pos+=blockDim.x){
        int i=pos/k, j=pos%k, col=(start+j)%cols;
        int lo=offset[col], hi=offset[col+1];
        while(lo<hi){
            int mid=(lo+hi)/2;
            if((terms[mid]>>8)<row[i])lo=mid+1;else hi=mid;
        }
        a[i][j]=lo<offset[col+1] && (terms[lo]>>8)==row[i]?(terms[lo]>>4)&15:0;
    }
    __syncthreads();
    int r=0;
    for(int j=0;j<k && r<n;j++){
        if(!lane){
            int h=r;
            while(h<n && !a[h][j])h++;
            source=h;
            if(h<n){
                pivot[r]=j;
                int inv=1;
                while(inv*a[h][j]%P!=1)inv++;
                inverse=inv;
            }
        }
        __syncthreads();
        int h=source;
        if(h<n && lane>=j && lane<=k){
            int v=a[h][lane];
            a[h][lane]=a[r][lane];
            a[r][lane]=v*inverse%P;
        }
        __syncthreads();
        if(h>=n)continue;
        if(lane<n && lane!=r){
            int mult=P-a[lane][j];
            for(int c=j;c<=k;c++)a[lane][c]=(a[lane][c]+mult*a[r][c])%P;
        }
        __syncthreads();
        r++;
    }
    if(lane<r)point[(start+pivot[lane])%cols]=a[lane][k];
    __syncthreads();
    // CSC columns can overlap. Complete one before starting the next.
    for(int i=0;i<r;i++){
        int col=(start+pivot[i])%cols, step=point[col];
        if(step)for(int t=offset[col]+lane;t<offset[col+1];t+=blockDim.x){
            int h=terms[t];
            error[h>>8]=(error[h>>8]+P*P-step*((h>>4)&15))%P;
        }
        __syncthreads();
    }
}

template<int P>
__global__ void votes(const int *offset,const int *terms,const byte *rhs,
                      int rows,int cols,int sides,int passes,unsigned seed,
                      byte *delta,int *scores,int first){
    const int id=first+blockIdx.x, lane=threadIdx.x;
    unsigned rng=seed ^ (0x9e3779b9u*(1+id));
    draw(rng);
    // Restarts range from complete sweeps to sparse edits. Each restart
    // shares its order and frozen fraction across the 16 untied fibres.
    unsigned order=seed ^ (0x85ebca6bu*(1+id/sides));
    int start=draw(order)%cols, reverse=draw(order)&1, freeze=(id/sides)%8;
    __shared__ byte error[4096], point[384];
    __shared__ int hist[P], best, sum;
    if(!lane)sum=0;
    for(int j=lane;j<rows;j+=blockDim.x)error[j]=rhs[(id%sides)*rows+j];
    for(int j=lane;j<cols;j+=blockDim.x)point[j]=0;
    __syncthreads();
    bool solve=(id/sides)&1;
    if(solve)minorSolve<P>(offset,terms,error,point,rows,cols,order);
    // Generate coordinated edits on device for tied or mixed-mode
    // windows. Keep an unperturbed control and score the full tensor.
    if(sides==1 && cols>=192 && id%8==4){
        for(int t=0;t<4;t++){
            int j=(start+t*16)%cols, step=1+draw(order)%(P-1);
            if(!lane)point[j]=(point[j]+step)%P;
            for(int i=offset[j]+lane;i<offset[j+1];i+=blockDim.x){
                int h=terms[i];
                error[h>>8]=(error[h>>8]+P*P-step*((h>>4)&15))%P;
            }
            __syncthreads();
        }
    }
    for(int pass=0;pass<passes;pass++){
        for(int k=0;k<cols;k++){
            int j=(start+(reverse?cols-k:k))%cols;
            if(int(draw(order)&7)<freeze)continue;
            int from=offset[j], to=offset[j+1];
            if(lane<P)hist[lane]=0;
            __syncthreads();
            for(int i=from+lane;i<to;i+=blockDim.x){
                int h=terms[i];
                atomicAdd(hist+error[h>>8]*(h&15)%P,1);
            }
            __syncthreads();
            if(!lane){
                int winner=0;
                // A fraction of first passes perturb one coordinate to
                // cross a plateau. Later passes only take strict gains.
                if(!solve && !pass && !k && (id/sides)%3==2)winner=1+draw(rng)%(P-1);
                else for(int v=1;v<P;v++)if(hist[v]>hist[winner])winner=v;
                point[j]=(point[j]+winner)%P;
                best=winner;
            }
            __syncthreads();
            int step=best;
            if(step)for(int i=from+lane;i<to;i+=blockDim.x){
                int h=terms[i];
                error[h>>8]=(error[h>>8]+P*P-step*((h>>4)&15))%P;
            }
            __syncthreads();
        }
        reverse^=1;
    }
    for(int j=lane;j<cols;j+=blockDim.x)delta[id*cols+j]=point[j];
    int count=0;
    for(int j=lane;j<rows;j+=blockDim.x)count+=error[j]!=0;
    atomicAdd(&sum,count);
    __syncthreads();
    if(!lane)scores[id]=sum;
}

struct Workspace {
    byte *mem=nullptr;
    cudaEvent_t start=nullptr, stop=nullptr;
    ~Workspace(){
        if(start)cudaEventDestroy(start);
        if(stop)cudaEventDestroy(stop);
        if(mem)cudaFree(mem);
    }
};
}

#define TRY(x) do {auto rc=(x); if(rc!=cudaSuccess)return int(rc);} while(0)

extern "C" __declspec(dllexport) int field_modes_timed(int prime,int rows,int cols,int sides,int trials,
        int passes,unsigned seed,const int *offset,const int *terms,const byte *rhs,byte *delta,int *scores,float *ms){
    if(rows<1 || rows>4096 || cols<1 || cols>384 || sides<1 || sides>16 ||
       trials<1 || trials>131072 || passes<1 || passes>16 || !offset || !terms || !rhs ||
       !delta || !scores || offset[0]!=0 || (prime!=7 && prime!=11 && prime!=13))return -1;
    for(int i=0;i<cols;i++){
        if(offset[i+1]<offset[i] || offset[i+1]-offset[i]>rows)return -1;
        int last=-1;
        for(int k=offset[i];k<offset[i+1];k++){
            int h=terms[k];
            if((h>>8)<=last || (h>>8)>=rows || (h&15)*((h>>4)&15)%prime!=1)return -1;
            last=h>>8;
        }
    }
    Workspace w;
    int blocks=trials*sides;
    size_t bytes=sizeof(int)*(cols+1+offset[cols]+blocks)+rows*sides+blocks*cols;
    TRY(cudaMalloc(&w.mem,bytes));
    auto off=reinterpret_cast<int*>(w.mem);
    auto nz=off+cols+1;
    auto result=nz+offset[cols];
    auto b=reinterpret_cast<byte*>(result+blocks);
    auto x=b+rows*sides;
    TRY(cudaMemcpy(off,offset,(cols+1)*sizeof(int),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(nz,terms,offset[cols]*sizeof(int),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(b,rhs,rows*sides,cudaMemcpyHostToDevice));
    if(ms){
        TRY(cudaEventCreate(&w.start));
        TRY(cudaEventCreate(&w.stop));
        TRY(cudaEventRecord(w.start));
    }
    // Bound each invocation on a display device.
    for(int i=0;i<blocks;i+=8192){
        int n=blocks-i<8192?blocks-i:8192;
        #define RUN(P) case P: votes<P><<<n,128>>>(off,nz,b,rows,cols,sides,passes,seed,x,result,i);break
        switch(prime){RUN(7);RUN(11);RUN(13);}
        #undef RUN
        TRY(cudaGetLastError());
    }
    if(ms){
        TRY(cudaEventRecord(w.stop));
        TRY(cudaEventSynchronize(w.stop));
        TRY(cudaEventElapsedTime(ms,w.start,w.stop));
    }
    TRY(cudaMemcpy(delta,x,blocks*cols,cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(scores,result,blocks*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}

// Preserve the original entry point for the standalone Python controls.
extern "C" __declspec(dllexport) int field_modes(int prime,int rows,int cols,int sides,int trials,
        int passes,unsigned seed,const int *offset,const int *terms,const byte *rhs,byte *delta,int *scores){
    return field_modes_timed(prime,rows,cols,sides,trials,passes,seed,offset,terms,rhs,delta,scores,nullptr);
}
