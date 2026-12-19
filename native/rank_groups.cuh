namespace {
constexpr int groupPrime = 1000003;
// Each input plane is an integer 16 x 16 projection of one unfolding.
// Independent columns after projection certify a lower bound before projection.
__global__ void groupFilter(const int* planes, const int* slots, int rank, int k, int* output) {
    __shared__ int m[256], pivot;
    int tid = threadIdx.x, row = tid/16, col = tid%16;
    const int* subset = slots + blockIdx.x*k;
    for (int mode = 0; mode < 3; ++mode) {
        const int* p = planes + mode*(rank+1)*256 + tid;
        int a = p[rank*256];
        for (int t = 0; t < k; ++t) a += p[subset[t]*256];
        m[tid] = a%groupPrime;
        __syncthreads();
        for (int j = 0; j <= k; ++j) {
            if (!tid) {
                int r = 0;
                while (r < 16 && !m[16*r+j]) ++r;
                pivot = r;
            }
            __syncthreads();
            int q = pivot;
            if (q == 16) break;
            if (j == k) {
                if (!tid) output[blockIdx.x] = mode+1;
                return;
            }
            // Also eliminate the pivot row itself. No modular division needed.
            int w = m[row*16+j], u = m[q*16+j], b = m[q*16+col];
            __syncthreads();
            if (col > j && col <= k)
                m[tid] = (int)(((long long)u*m[tid] - (long long)w*b)%groupPrime);
            __syncthreads();
        }
        __syncthreads();
    }
    if (!tid) output[blockIdx.x] = 0;
}

template<int Width>
__device__ float groupSum(float x) {
    for (int delta = Width/2; delta; delta >>= 1) x += __shfl_down_sync(0xffffffff,x,delta,Width);
    return x;
}

// One independent block per start. Store only the local tensor and k products.
// Coordinates outside the active fibers have already been removed by the host.
template<int Width>
__global__ void fitGroup(float* starts, const float* target, float* loss, int k,
                         int x, int y, int zdim, int sweeps) {
    constexpr int block = Width*Width;
    // The eight-coordinate case uses two warps, with eight threads per dot product.
    const int nx=Width==8?8:x, ny=Width==8?8:y, nz=Width==8?8:zdim;
    __shared__ float r[Width*Width*Width], v[32*48], sum[block];
    int tid = threadIdx.x, size = nx*ny*nz;
    float* f = starts + blockIdx.x*k*48;
    for (int i = tid; i < k*48; i += block) v[i] = f[i];
    __syncthreads();
    for (int n = tid; n < size; n += block) {
        int i = n/(ny*nz), j = (n/nz)%ny, l = n%nz;
        float a = target[n];
        for (int t = 0; t < k*48; t += 48) a -= v[t+i]*v[t+16+j]*v[t+32+l];
        r[n] = a;
    }
    __syncthreads();
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        for (int z = 0; z < k; ++z) {
            int t = ((sweep&1) ? k-1-z : z)*48;
            float* g = v+t;
            for (int n = tid; n < size; n += block)
                r[n] += g[n/(ny*nz)]*g[16+(n/nz)%ny]*g[32+n%nz];
            __syncthreads();
            for (int h = 0; h < 3; ++h) {
                int leg = (h+blockIdx.x)%3;
                int b = leg == 0 ? ny : leg == 1 ? nz : nx;
                int c = leg == 0 ? nz : leg == 1 ? nx : ny;
                int length = leg == 0 ? nx : leg == 1 ? ny : nz;
                int i = tid/Width;
                float dot = 0, norm = 0;
                if (i < length) {
                    for (int p = tid%Width; p < b*c; p += Width) {
                        int j = p/c, l = p%c;
                        float w = g[((leg+1)%3)*16+j]*g[((leg+2)%3)*16+l];
                        int n = leg == 0 ? (i*ny+j)*nz+l : leg == 1 ? (l*ny+i)*nz+j : (j*ny+l)*nz+i;
                        dot += w*r[n]; norm += w*w;
                    }
                }
                dot = groupSum<Width>(dot); norm = groupSum<Width>(norm);
                if (tid%Width == 0 && i < length && norm > 1.e-10f)
                    g[leg*16+i] = dot/(norm+1.e-8f);
                __syncthreads();
            }
            for (int n = tid; n < size; n += block)
                r[n] -= g[n/(ny*nz)]*g[16+(n/nz)%ny]*g[32+n%nz];
            __syncthreads();
        }
    }
    float a = 0;
    for (int n = tid; n < size; n += block) a += r[n]*r[n];
    for (int i = tid; i < k*48; i += block) f[i] = v[i];
    sum[tid] = a;
    for (int off = block/2; off; off >>= 1) {
        __syncthreads();
        if (tid < off) sum[tid] += sum[tid+off];
    }
    if (!tid) loss[blockIdx.x] = sum[0];
}
}

extern "C" __declspec(dllexport) int rank_groups(const int* planes, const int* slots, int rank, int k,
                                                 int count, int* result, float* ms) {
    if (!planes || !slots || !result || !ms || rank < 12 || rank > 48 || k < 1 || k > 15 ||
        count < 1 || count > 65536) return -1;
    for (int i = 0; i < count*k; ++i) if ((unsigned)slots[i] >= (unsigned)rank) return -2;
    Buffer<int> m, g, o;
    TimerEvent start, stop;
    int len = 768*(rank+1);
    CHECK_CUDA(m.allocate(len)); CHECK_CUDA(g.allocate(count*k)); CHECK_CUDA(o.allocate(count));
    CHECK_CUDA(cudaEventCreate(&start.handle)); CHECK_CUDA(cudaEventCreate(&stop.handle));
    CHECK_CUDA(cudaEventRecord(start.handle));
    CHECK_CUDA(cudaMemcpy(m.data,planes,len*sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(g.data,slots,count*k*sizeof(int),cudaMemcpyHostToDevice));
    groupFilter<<<count,256>>>(m.data,g.data,rank,k,o.data);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(result,o.data,count*sizeof(int),cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(stop.handle)); CHECK_CUDA(cudaEventSynchronize(stop.handle));
    CHECK_CUDA(cudaEventElapsedTime(ms,start.handle,stop.handle));
    return 0;
}

extern "C" __declspec(dllexport) int rank_group_fit(float* starts, const float* target, float* loss, int k,
        int x, int y, int z, int count, int sweeps, float* ms) {
    if (!starts || !target || !loss || !ms || k < 1 || k > 32 || x < 1 || x > 16 || y < 1 || y > 16 ||
        z < 1 || z > 16 || count < 1 || count > 4096 || sweeps < 1 || sweeps > 96) return -1;
    Buffer<float> a,b,c;
    TimerEvent begin, end;
    int len = count*k*48;
    CHECK_CUDA(a.allocate(len)); CHECK_CUDA(b.allocate(x*y*z)); CHECK_CUDA(c.allocate(count));
    CHECK_CUDA(cudaEventCreate(&begin.handle)); CHECK_CUDA(cudaEventCreate(&end.handle));
    CHECK_CUDA(cudaEventRecord(begin.handle));
    CHECK_CUDA(cudaMemcpy(a.data,starts,len*sizeof(float),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b.data,target,x*y*z*sizeof(float),cudaMemcpyHostToDevice));
    if (x==8 && y==8 && z==8)
        fitGroup<8><<<count,64>>>(a.data,b.data,c.data,k,x,y,z,sweeps);
    else
        fitGroup<16><<<count,256>>>(a.data,b.data,c.data,k,x,y,z,sweeps);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(starts,a.data,len*sizeof(float),cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(loss,c.data,count*sizeof(float),cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(end.handle)); CHECK_CUDA(cudaEventSynchronize(end.handle));
    CHECK_CUDA(cudaEventElapsedTime(ms,begin.handle,end.handle));
    return 0;
}
