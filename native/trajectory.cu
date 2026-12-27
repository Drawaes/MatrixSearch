#include "export.h"
#include <cuda_runtime.h>
#include <cmath>

namespace {
using Mask = unsigned long long;
constexpr double damping = 1e-8;

struct Lane {
    double image[4096], unit[64 * 48], delta[64 * 48], scale[64 * 3];
    double gram[64 * 64 * 3];
    double loss, budget;
    Mask active;
};

template<int width>
__device__ inline double sumGroup(double v)
{
    #pragma unroll
    for (int d = width / 2; d; d /= 2)
        v += __shfl_xor_sync(width == 32 ? 0xffffffffu : 0xffffu << (threadIdx.x & 16), v, d, width);
    return v;
}

__device__ inline double sumBlock(double v)
{
    __shared__ double sums[32];
    int tid = threadIdx.x;
    v = sumGroup<32>(v);
    __syncthreads();
    if (!(tid & 31)) sums[tid / 32] = v;
    __syncthreads();
    int k = tid & 31;
    return sumGroup<32>(k < blockDim.x / 32 ? sums[k] : 0.);
}

__device__ inline double lengths(const double* x, double* len)
{
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        double d = 0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) d += x[16*a+k] * x[16*a+k];
        len[a] = sqrt(d);
    }
    return len[0] * len[1] * len[2];
}

// Establish feasibility before the first solve. Later trials use the same
// active weight budget and backtrack against the full nonlinear residual.
template<bool initial>
__global__ void replay(int rank, double* factors, const double* targets, const Mask* masks, Lane* work)
{
    __shared__ double trial[64*48], size[64*3], mass[64], stretch;
    Lane& w = work[blockIdx.x];
    double* x = factors + blockIdx.x * rank * 48;
    int tid = threadIdx.x;
    bool constrained = targets[blockIdx.x] > 0;
    Mask mask = initial ? masks[blockIdx.x] : w.active;
    if (rank < 64) mask &= (1ull << rank) - 1;
    if (initial && !tid) w.active = 0;
    if (!mask) return;

    for (int attempt = 0; attempt < (initial ? 1 : 9); ++attempt) {
        for (int i = tid; i < rank*48; i += blockDim.x)
            trial[i] = initial || !(mask >> (i/48) & 1) ? x[i] :
                x[i] - w.delta[i] * (w.scale[i/16] / (1 << attempt));
        __syncthreads();
        if (tid < rank) mass[tid] = lengths(trial + 48*tid, size + 3*tid);
        __syncthreads();
        if (!tid) {
            double mobile = 0, frozen = 0;
            for (int t = 0; t < rank; ++t) {
                if (mask >> t & 1) mobile += mass[t];
                else frozen += mass[t];
            }
            if (initial) w.budget = 8 * targets[blockIdx.x] - frozen;
            stretch = constrained ? (mobile > 0 && w.budget > 0 ? cbrt(w.budget / mobile) : 0) : 1;
        }
        __syncthreads();
        if (!(stretch > 0 && isfinite(stretch))) break;
        for (int i = tid; i < rank*48; i += blockDim.x)
            if (mask >> (i/48) & 1) trial[i] *= stretch;
        __syncthreads();

        double loss = 0;
        for (int i = tid; i < 4096; i += blockDim.x) {
            int a = i/256, b = i/16%16, c = i%16;
            double r = (a%4 == b/4 && b%4 == c/4 && c%4 == a/4) ? -1 : 0;
            for (int t = 0; t < 48*rank; t += 48)
                r += trial[t+a] * trial[t+16+b] * trial[t+32+c];
            w.image[i] = r;
            loss += r*r;
        }
        loss = sumBlock(loss);
        if (isfinite(loss) && (initial || loss < w.loss)) {
            // All warps must finish comparing with the previous loss.
            __syncthreads();
            if (!tid) {
                w.loss = loss;
                w.active = loss > 0 ? mask : 0;
            }
            for (int i = tid; i < rank*48; i += blockDim.x) {
                int t = i/48;
                bool active = (mask >> t & 1) != 0;
                if (active) x[i] = trial[i];
                bool valid = active && mass[t] > 0;
                w.unit[i] = valid ? trial[i] / (size[i/16]*stretch) : 0;
                if (!(i & 15)) w.scale[i/16] = valid ? size[i/16] / mass[t] / (stretch*stretch) : 0;
            }
            return;
        }
        __syncthreads();
    }
    if (!tid) w.active = 0;
}

// Adjoint of the unit-column Jacobian, applied to the full trace residual.
// Each half warp contracts a 16x16 slice for one scalar coefficient.
__global__ void adjoint(int rank, Lane* work)
{
    Lane& w = work[blockIdx.y];
    int i = blockIdx.x*16 + threadIdx.x/16, j = threadIdx.x%16;
    if (!w.active || i >= rank*48) return;
    int t = i/48, a = (i/16)%3, k = i%16;
    const double* u = w.unit + 48*t;
    double v = 0;
    #pragma unroll
    for (int l = 0; l < 16; ++l) {
        int row = a == 0 ? 256*k+16*l+j : a == 1 ? 256*l+16*k+j : 256*l+16*j+k;
        v += w.image[row] * u[(a == 0 ? 16 : 0)+l];
    }
    v = sumGroup<16>(v * u[(a == 2 ? 16 : 32)+j]);
    if (!j) w.delta[i] = v;
}

__global__ void grams(int rank, Lane* work)
{
    Lane& w = work[blockIdx.y];
    int i = blockIdx.x*16 + threadIdx.x/16, k = threadIdx.x%16;
    if (!w.active || i >= rank*rank*3) return;
    int a = (i%3)*16+k;
    double v = sumGroup<16>(w.unit[48*(i/3/rank)+a] * w.unit[48*(i/3%rank)+a]);
    if (!k) w.gram[i] = v;
}

// One block per lane. A half warp owns a term, with one register vector
// per coordinate across the three legs. In tensor units the gradient of
// total mass is u, so projection is I - u u' / (u' u).
template<int threads>
__global__ void __launch_bounds__(threads) solve(int rank, const double* targets, Lane* work)
{
    extern __shared__ double buf[];
    double* unit = buf;
    double* direction = buf + rank*48;
    Lane& w = work[blockIdx.x];
    Mask mask = w.active;
    if (!mask) return;
    int t = threadIdx.x/16, k = threadIdx.x%16;
    bool active = t < rank && (mask >> t & 1);
    double u[3], p[3], r[3], step[3] = {};
    double gg = 0, gr = 0;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        int i = 48*t+16*a+k;
        u[a] = active ? w.unit[i] : 0;
        r[a] = active ? w.delta[i] : 0;
        gg += u[a]*u[a];
        gr += u[a]*r[a];
        if (t < rank) unit[i] = u[a];
    }
    gg = sumBlock(gg);
    double inv = targets[blockIdx.x] > 0 && gg > 0 ? 1/gg : 0;
    double proj = sumBlock(gr)*inv;
    double rr = 0;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        r[a] -= proj*u[a];
        p[a] = r[a];
        rr += r[a]*r[a];
    }
    rr = sumBlock(rr);
    double stop = rr*1e-20;
    for (int iter = 0; iter < 128 && rr > stop; ++iter) {
        #pragma unroll
        for (int a = 0; a < 3; ++a)
            if (t < rank) direction[48*t+16*a+k] = p[a];
        __syncthreads();

        // Contract J'J p without forming J. For each source term s,
        // g_a=<u_ta,u_sa>, d_a=<u_ta,p_sa>. The same-leg derivative
        // contributes g_b g_c p_sa, the others (d_b g_c + g_b d_c) u_sa.
        double q[3] = {};
        if (active) {
            for (Mask bits = mask; bits; bits &= bits-1) {
                int s = __ffsll(bits)-1;
                double g[3], d[3], us[3], ps[3];
                #pragma unroll
                for (int a = 0; a < 3; ++a) {
                    g[a] = w.gram[3*(t*rank+s)+a];
                    us[a] = unit[48*s+16*a+k];
                    ps[a] = direction[48*s+16*a+k];
                    d[a] = sumGroup<16>(u[a]*ps[a]);
                }
                #pragma unroll
                for (int a = 0; a < 3; ++a) {
                    int b = (a+1)%3, c = (a+2)%3;
                    q[a] += g[b]*g[c]*ps[a] + (g[b]*d[c]+g[c]*d[b])*us[a];
                }
            }
        }
        double gq = 0, pq = 0;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            q[a] += damping*p[a];
            gq += u[a]*q[a];
        }
        proj = sumBlock(gq)*inv;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            q[a] -= proj*u[a];
            pq += p[a]*q[a];
        }
        double alpha = rr/sumBlock(pq);
        if (!(alpha > 0 && isfinite(alpha))) break;
        double next = 0;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            step[a] += alpha*p[a];
            r[a] -= alpha*q[a];
            next += r[a]*r[a];
        }
        next = sumBlock(next);
        #pragma unroll
        for (int a = 0; a < 3; ++a) p[a] = r[a] + next/rr*p[a];
        rr = next;
    }
    double gs = 0;
    #pragma unroll
    for (int a = 0; a < 3; ++a) gs += u[a]*step[a];
    proj = sumBlock(gs)*inv;
    if (active) {
        #pragma unroll
        for (int a = 0; a < 3; ++a) w.delta[48*t+16*a+k] = step[a] - proj*u[a];
    }
}

struct Run {
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    Lane* work{};
    ~Run() {
        if (work) cudaFreeAsync(work, stream);
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
};
}

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return int(e); } while (0)

extern "C" EXPORT int trajectory_refine(int rank, int steps, int lanes,
    double* factors, const double* targets, const Mask* masks, float* ms)
{
    if (rank < 1 || rank > 64 || steps < 1 || lanes < 1 || lanes > 65535 ||
        !factors || !targets || !masks || !ms) return cudaErrorInvalidValue;

    Run run;
    CHECK(cudaStreamCreateWithFlags(&run.stream, cudaStreamNonBlocking));
    CHECK(cudaEventCreate(&run.begin));
    CHECK(cudaEventCreate(&run.end));
    cudaStream_t stream = run.stream;
    size_t bytes = size_t(lanes)*rank*48*sizeof(double);
    size_t shared = 2*rank*48*sizeof(double);
    if (rank == 64)
        CHECK(cudaFuncSetAttribute(solve<1024>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)));
    CHECK(cudaMallocAsync(&run.work, sizeof(Lane)*lanes + bytes + 16*lanes, stream));
    Lane* work = run.work;
    double* x = reinterpret_cast<double*>(work + lanes);
    double* norm = x + rank*48*lanes;
    Mask* bits = reinterpret_cast<Mask*>(norm + lanes);
    CHECK(cudaEventRecord(run.begin, stream));
    CHECK(cudaMemcpyAsync(x, factors, bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(norm, targets, 8*lanes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(bits, masks, 8*lanes, cudaMemcpyHostToDevice, stream));

    replay<true><<<lanes,512,0,stream>>>(rank, x, norm, bits, work);
    for (int i = 0; i < steps; ++i) {
        adjoint<<<dim3(rank*3,lanes),256,0,stream>>>(rank, work);
        grams<<<dim3((rank*rank*3+15)/16,lanes),256,0,stream>>>(rank, work);
        int threads = ((rank+1)/2)*32;
        if (rank <= 48) solve<768><<<lanes,threads,shared,stream>>>(rank, norm, work);
        else solve<1024><<<lanes,threads,shared,stream>>>(rank, norm, work);
        replay<false><<<lanes,512,0,stream>>>(rank, x, norm, bits, work);
        CHECK(cudaGetLastError());
    }
    CHECK(cudaMemcpyAsync(factors, x, bytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaEventRecord(run.end, stream));
    CHECK(cudaEventSynchronize(run.end));
    CHECK(cudaEventElapsedTime(ms, run.begin, run.end));
    return 0;
}
