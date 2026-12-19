#include <cuda_runtime.h>
#include <cmath>
#include <map>
#include <mutex>

namespace {
using Z = double2;
constexpr int Threads = 256, MaxRank = 48, History = 10;
constexpr int Stride = 64;  // triangular factor and 16 transformed right sides
constexpr int Tile = 188, StepTile = 64;
constexpr int Free = MaxRank * 32;
constexpr int Scratch = 256 * Stride + (5 + 2 * History) * Free + MaxRank * 16;
#define EACH(i,n) for (int i = threadIdx.x; i < (n); i += Threads)

__device__ inline Z operator+(Z a, Z b) { return {a.x+b.x, a.y+b.y}; }
__device__ inline Z operator-(Z a, Z b) { return {a.x-b.x, a.y-b.y}; }
__device__ inline Z operator*(Z a, double s) { return {a.x*s, a.y*s}; }
__device__ inline Z operator*(Z a, Z b) { return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x}; }
__device__ inline Z conjZ(Z a) { return {a.x, -a.y}; }
__device__ inline double dot(Z a, Z b) { return a.x*b.x + a.y*b.y; }
__device__ inline double sq(Z a) { return dot(a,a); }

__device__ inline double warpSum(double v) {
    #pragma unroll
    for (int d=16; d; d/=2) v += __shfl_xor_sync(0xffffffffu,v,d);
    return v;
}

__device__ inline double sum(double v) {
    __shared__ double part[Threads/32];
    v = warpSum(v);
    if (threadIdx.x%32 == 0) part[threadIdx.x/32] = v;
    __syncthreads();
    double result = 0;
    #pragma unroll
    for (int j=0; j<Threads/32; j++) result += part[j];
    __syncthreads();
    return result;
}

// The free vectors run in half warps. A block always has 32*rank active
// coordinates, including for odd ranks, so shuffles have a complete warp.
__device__ inline double legSum(double v) {
    #pragma unroll
    for (int d=8; d; d/=2) v += __shfl_xor_sync(0xffffffffu,v,d,16);
    return v;
}

__device__ double inner(const Z* a, const Z* b, int n) {
    double v = 0;
    EACH(i,n) v += dot(a[i],b[i]);
    return sum(v);
}

struct Shared {
    Z factors[Free];                  // unit A, B
    Z temp[16*272];                   // R and reflector, then padded tensor
    double scale[2*MaxRank];
    double rho[History], alpha[History];
    double beta, inv;
};

// D has columns A_t tensor B_t. Factor [sqrt(ridge) I ; D] while applying
// the same complex Householder reflectors to [0 ; T]. Before pivot k the
// top row k still has just sqrt(ridge) in column k. The active reflector
// is therefore (sqrt(ridge)+d, u), d=sqrt(ridge+u^H u), with u a column
// of the bottom 256 rows. Negate each finished top row to keep R_kk > 0.
__device__ double project(Shared& s, Z* matrix, const Z* x, int r, double ridge) {
    const int id = threadIdx.x, lane = id%32, warp = id/32;
    Z* f = s.factors;
    Z* R = s.temp;
    Z* pivot = R + MaxRank*Stride;
    EACH(i,32*r) {
        Z z = x[i];
        double scale = 1.0/sqrt(legSum(sq(z)));
        f[i] = z*scale;
        if (i%16 == 0) s.scale[i/16] = scale;
    }
    __syncthreads();
    int a = id/16, b = id%16;
    for (int j=0; j<r; j++) matrix[256*j+id] = f[32*j+a]*f[32*j+16+b];
    for (int c=0; c<16; c++)
        matrix[256*(r+c)+id] = {double(a%4 == b/4 && b%4 == c/4 && c%4 == a/4),0};
    __syncthreads();

    for (int k=0; k<r; k++) {
        if (warp == 0) {
            double norm = 0;
            #pragma unroll
            for (int i=0; i<8; i++) {
                Z z = matrix[k*256+32*i+lane];
                pivot[32*i+lane] = z;
                norm += sq(z);
            }
            double d = sqrt(warpSum(norm)+ridge);
            if (lane == 0) {
                R[k*Stride+k] = {d,0};
                s.beta = 1.0/(d*(sqrt(ridge)+d));
                s.inv = 1.0/d;
            }
        }
        __syncthreads();
        Z u[8];
        #pragma unroll
        for (int i=0; i<8; i++) u[i] = pivot[32*i+lane];
        for (int j=k+1+warp; j<r+16; j+=Threads/32) {
            Z v[8], z = {};
            #pragma unroll
            for (int i=0; i<8; i++) {
                v[i] = matrix[j*256+32*i+lane];
                z = z + conjZ(u[i])*v[i];
            }
            z = {warpSum(z.x),warpSum(z.y)};
            if (!lane) R[k*Stride+j] = z*s.inv;
            Z multiplier = z*s.beta;
            #pragma unroll
            for (int i=0; i<8; i++) matrix[j*256+32*i+lane] = v[i]-u[i]*multiplier;
        }
        __syncthreads();
    }
    // Orthogonality makes the lower RHS block's squared norm equal to the
    // minimized SSE plus ridge*||W||^2, even for dependent design columns.
    double loss = 0;
    for (int c=0; c<16; c++) loss += sq(matrix[(r+c)*256+id]);
    return 0.5*sum(loss);
}

// Use the upper RHS rows as scratch. Each thread owns one column and
// updates disjoint rows, with a barrier before the next pivot is read.
__device__ void solve(Shared& s, Z* w, int r) {
    Z* R = s.temp;
    int i = threadIdx.x/16, c = threadIdx.x%16;
    for (int k=r-1; k>=0; k--) {
        Z z = R[k*Stride+r+c]*(1.0/R[k*Stride+k].x);
        if (!i) w[k*16+c] = z;
        for (int j=i; j<k; j+=16)
            R[j*Stride+r+c] = R[j*Stride+r+c] - R[j*Stride+k]*z;
        __syncthreads();
    }
}

// W is stationary for the augmented problem. Differentiate the unaugmented
// residual at fixed W, then pull back through normalization of each free leg.
__device__ void gradient(Shared& s, const Z* w, Z* g, int r) {
    int a = threadIdx.x/16, b = threadIdx.x%16;
    const Z* f = s.factors;
    Z* e = s.temp;
    for (int k=0; k<16; k+=4) {
        Z v[4] = {};
        for (int t=0; t<r; t++) {
            Z ab = f[32*t+a]*f[32*t+16+b];
            #pragma unroll
            for (int j=0; j<4; j++) v[j] = v[j] + ab*w[16*t+k+j];
        }
        #pragma unroll
        for (int j=0; j<4; j++) {
            int c = k+j;
            v[j].x -= double(a%4 == b/4 && b%4 == c/4 && c%4 == a/4);
            e[272*c+17*a+b] = v[j];
        }
    }
    __syncthreads();
    EACH(i,32*r) {
        int t = i/32, u = i%16;
        bool second = i%32 >= 16;
        Z value = {};
        for (int j=0; j<16; j++) {
            int offset = second ? 17*j+u : 17*u+j;
            Z v = {};
            #pragma unroll
            for (int c=0; c<16; c++) v = v + e[272*c+offset]*conjZ(w[16*t+c]);
            value = value + v*conjZ(f[32*t+(second ? 0 : 16)+j]);
        }
        double radial = legSum(dot(f[i],value));
        g[i] = (value-f[i]*radial)*s.scale[i/16];
    }
    __syncthreads();
}

__device__ void save(const Shared& s, const Z* w, Z* out, int r) {
    EACH(i,48*r) {
        int t = i/48, j = i%48;
        out[i] = j<32 ? s.factors[32*t+j] : w[16*t+j-32];
    }
    __syncthreads();
}

__global__ void optimize(const double* re, const double* im, Z* out, Z* scratch,
                         double* objectives, int r, int steps, double ridge, const double* ridges) {
    if (ridges) ridge = ridges[blockIdx.x];
    extern __shared__ Z storage[];
    Shared& s = *reinterpret_cast<Shared*>(storage);
    int n = 32*r, base = blockIdx.x*48*r;
    out += base;
    Z* matrix = scratch + size_t(blockIdx.x)*Scratch;
    Z* x = matrix + 256*Stride;
    Z* g = x+n; Z* p = g+n; Z* trial = p+n; Z* h = trial+n;
    Z* S = h+n; Z* Y = S+History*n; Z* w = Y+History*n;
    EACH(i,n) {
        int j = base + 48*(i/32)+i%32;
        Z z = {re[j],im[j]};
        x[i] = z*(1.0/sqrt(legSum(sq(z))));
    }
    __syncthreads();
    double value = project(s,matrix,x,r,ridge);
    solve(s,w,r);
    save(s,w,out,r);
    if (steps) gradient(s,w,g,r);

    // The largest solved product provides the initial curvature scale.
    // Subsequent iterations use the L-BFGS secant pairs in real coordinates.
    if (threadIdx.x<r) {
        int t = threadIdx.x;
        double v = 0;
        for (int j=0; j<16; j++) v += sq(w[16*t+j]);
        s.temp[t].x = v;
    }
    __syncthreads();
    double peak = 0;
    for (int t=0; t<r; t++) peak = fmax(peak,s.temp[t].x);
    __syncthreads();
    double gamma = 1.0/fmax(1.0,2*peak);
    int used = 0, next = 0, budget = steps + steps/2 + 20;
    for (int step=0; step<steps && value>1e-26; step++) {
        EACH(i,n) p[i] = g[i];
        for (int l=1; l<=used; l++) {
            int j = (next+History-l)%History;
            double a = s.rho[j]*inner(S+j*n,p,n);
            if (!threadIdx.x) s.alpha[j] = a;
            EACH(i,n) p[i] = p[i]-Y[j*n+i]*a;
        }
        EACH(i,n) p[i] = p[i]*gamma;
        for (int l=used; l>0; l--) {
            int j = (next+History-l)%History;
            double b = s.rho[j]*inner(Y+j*n,p,n);
            EACH(i,n) p[i] = p[i]+S[j*n+i]*(s.alpha[j]-b);
        }
        double slope = inner(g,p,n);
        if (!(slope>0) || !isfinite(slope)) break;
        double scale = fmin(1.0,1.0/sqrt(inner(p,p,n)));
        bool accepted = false;
        for (int line=0; line<24 && budget>0; line++, scale*=0.5) {
            budget--;
            EACH(i,n) trial[i] = x[i]-p[i]*scale;
            double cost = project(s,matrix,trial,r,ridge);
            if (!(cost < value && cost <= value-1.e-4*scale*slope)) continue;
            solve(s,w,r);
            save(s,w,out,r);
            gradient(s,w,h,r);
            double sy = 0, yy = 0;
            EACH(i,n) {
                Z y = h[i]-g[i];
                sy += dot(trial[i]-x[i],y);
                yy += sq(y);
            }
            sy = sum(sy);
            yy = sum(yy);
            if (sy>1.e-30 && yy>0 && isfinite(sy/yy)) {
                EACH(i,n) {
                    S[next*n+i] = trial[i]-x[i];
                    Y[next*n+i] = h[i]-g[i];
                }
                if (!threadIdx.x) s.rho[next] = 1.0/sy;
                gamma = sy/yy;
                next = (next+1)%History;
                used = min(History,used+1);
            }
            EACH(i,n) { x[i] = trial[i]; g[i] = h[i]; }
            __syncthreads();
            value = cost;
            accepted = true;
            break;
        }
        if (!accepted) break;
    }
    if (!threadIdx.x) objectives[blockIdx.x] = 2*value;
}

// Independent of the QR residual and gradient. Reassociate the products and
// reverse term order. Compare the regularized objective using all leg norms,
// including for the input, whose individual scales are arbitrary.
__global__ void replay(double* re, double* im, const Z* out, const double* objectives,
                       int r, double ridge, int* status, Z* metrics, const double* ridges) {
    if (ridges) ridge = ridges[blockIdx.x];
    __shared__ Z x[MaxRank*48];
    int base = blockIdx.x*48*r;
    re += base; im += base; out += base;
    double costs[2];
    Z scores[2];
    for (int pass=0; pass<2; pass++) {
        EACH(i,48*r) x[i] = pass ? out[i] : Z{re[i],im[i]};
        __syncthreads();
        int b = threadIdx.x/16, c = threadIdx.x%16;
        double loss = 0;
        for (int i=0; i<16; i+=4) {
            Z v[4] = {};
            for (int t=48*(r-1); t>=0; t-=48) {
                Z bc = x[t+16+b]*x[t+32+c];
                #pragma unroll
                for (int j=0; j<4; j++) v[j] = v[j] + x[t+i+j]*bc;
            }
            #pragma unroll
            for (int j=0; j<4; j++) {
                v[j].x -= double(j==b/4 && b%4==c/4 && c%4==i/4);
                loss += sq(v[j]);
            }
        }
        double penalty = 0, norm = 0;
        EACH(t,r) {
            double u=0, v=0, w=0;
            for (int j=0; j<16; j++) {
                u += sq(x[t*48+j]);
                v += sq(x[t*48+16+j]);
                w += sq(x[t*48+32+j]);
            }
            double product = u*v*w;
            penalty += ridge*product;
            norm += sqrt(product);
        }
        scores[pass].x = sum(loss);
        scores[pass].y = sum(norm)/8;
        costs[pass] = scores[pass].x + sum(penalty);
    }
    double objective = objectives[blockIdx.x];
    if (!isfinite(costs[0]) || !isfinite(costs[1]) || !isfinite(objective) ||
        fabs(sqrt(costs[1])-sqrt(objective)) > 1.e-8*fmax(1.0,sqrt(costs[1]))) {
        if (!threadIdx.x) atomicExch(status,1);
        return;
    }
    // Store the unpenalized SSE and combined norm ratio of the factors that
    // actually leave this tile, including when the input wins the comparison.
    bool accept = costs[1] <= costs[0];
    if (metrics && !threadIdx.x) metrics[blockIdx.x] = scores[accept ? 1 : 0];
    if (accept) {
        EACH(i,48*r) { re[i] = x[i].x; im[i] = x[i].y; }
    }
}

// Calls use a private stream. CUDA releases the cached per-device allocations
// at context teardown. Serialize the host API to reuse the workspace safely.
struct Workspace {
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    Z* buffer = nullptr;
    size_t capacity = 0;
};
}

#define CHECK(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) return int(rc); } while (0)
static int run(double* re, double* im, int rank, int count, int steps, double ridge,
               float* ms, double* metrics, const double* ridges) {
    if (!re || !im || re==im || !ms || rank<1 || rank>MaxRank || count<1 || steps<0 ||
        !(ridge>0 && std::isfinite(ridge))) return int(cudaErrorInvalidValue);
    static std::mutex lock;
    static std::map<int,Workspace> devices;
    std::lock_guard<std::mutex> guard(lock);
    int device;
    CHECK(cudaGetDevice(&device));
    auto& ws = devices[device];
    if (!ws.stream) {
        CHECK(cudaFuncSetAttribute(optimize,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Shared)));
        CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    }
    if (!ws.begin) CHECK(cudaEventCreate(&ws.begin));
    if (!ws.end) CHECK(cudaEventCreate(&ws.end));
    int lanes = count<Tile ? count : Tile;
    size_t size = size_t(rank)*48*count;
    size_t tail = (size_t(lanes)+count)*sizeof(double) + sizeof(int);
    size_t need = 2*size + size_t(lanes)*Scratch + count + (tail+sizeof(Z)-1)/sizeof(Z);
    if (need>ws.capacity) {
        if (ws.buffer) CHECK(cudaFree(ws.buffer));
        ws.buffer = nullptr;
        ws.capacity = 0;
        CHECK(cudaMalloc(&ws.buffer,need*sizeof(Z)));
        ws.capacity = need;
    }
    Z* out = ws.buffer;
    double* a = reinterpret_cast<double*>(out+size);
    double* b = a+size;
    Z* scratch = out+2*size;
    Z* scores = scratch+size_t(lanes)*Scratch;
    double* costs = reinterpret_cast<double*>(scores+count);
    double* penalties = costs+lanes;
    int* status = reinterpret_cast<int*>(penalties+count);
    cudaStream_t stream = ws.stream;
    // Complete any queued host transfer before returning through an error
    // path and releasing the caller's pinned arrays.
    struct Pending {
        cudaStream_t stream;
        ~Pending() { if (stream) cudaStreamSynchronize(stream); }
    } pending{stream};
    CHECK(cudaMemcpyAsync(a,re,size*sizeof(double),cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(b,im,size*sizeof(double),cudaMemcpyHostToDevice,stream));
    if (ridges) CHECK(cudaMemcpyAsync(penalties,ridges,count*sizeof(double),cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemsetAsync(status,0,sizeof(int),stream));
    CHECK(cudaEventRecord(ws.begin,stream));
    for (int start=0; start<count; start+=lanes) {
        int batch = (count-start)<lanes ? count-start : lanes;
        size_t off = size_t(start)*rank*48;
        const double* lambda = ridges ? penalties+start : nullptr;
        // Restart L-BFGS from replayed factors between bounded launches so
        // a large step budget cannot turn into a single long display kernel.
        int remaining = steps;
        do {
            int iterations = remaining < StepTile ? remaining : StepTile;
            optimize<<<batch,Threads,sizeof(Shared),stream>>>(a+off,b+off,out+off,scratch,costs,rank,iterations,ridge,lambda);
            CHECK(cudaGetLastError());
            Z* report = metrics && iterations==remaining ? scores+start : nullptr;
            replay<<<batch,Threads,0,stream>>>(a+off,b+off,out+off,costs,rank,ridge,status,report,lambda);
            CHECK(cudaGetLastError());
            remaining -= iterations;
        } while (remaining>0);
    }
    CHECK(cudaEventRecord(ws.end,stream));
    int failed = 0;
    CHECK(cudaMemcpyAsync(&failed,status,sizeof(int),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaEventElapsedTime(ms,ws.begin,ws.end));
    if (failed) return -1;
    if (metrics) CHECK(cudaMemcpyAsync(metrics,scores,count*sizeof(Z),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(re,a,size*sizeof(double),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(im,b,size*sizeof(double),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    pending.stream = nullptr;
    return 0;
}

extern "C" __declspec(dllexport) int complex_varpro(double* re, double* im, int rank, int count,
                                                    int steps, double ridge, float* ms) {
    return run(re,im,rank,count,steps,ridge,ms,nullptr,nullptr);
}

extern "C" __declspec(dllexport) int complex_varpro_stats(double* re, double* im, int rank, int count,
                                                         int steps, double ridge, float* ms, double* metrics,
                                                         const double* ridges) {
    if (!metrics) return int(cudaErrorInvalidValue);
    if (ridges) for (int i=0; i<count; i++)
        if (!(ridges[i]>0 && std::isfinite(ridges[i]))) return int(cudaErrorInvalidValue);
    return run(re,im,rank,count,steps,ridge,ms,metrics,ridges);
}
