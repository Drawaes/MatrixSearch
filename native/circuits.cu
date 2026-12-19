#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>

namespace {
using Mask = std::uint64_t;
using Word = std::uint32_t;
constexpr int Tile = 1 << 19;
constexpr int Threads = 256;
constexpr int Groups = 6;
static_assert(Tile % 32 == 0 && Threads % 32 == 0);

// The axis-independent kernel receives the two remaining 16-bit legs.
struct Pairs { Word term[48]; };
struct Matrix { uint4 lo, hi; };
static_assert(sizeof(Matrix) == 32);

__device__ __forceinline__ Word rows(Word left, Word right) {
    return ((0u - (left & 1u)) & right) |
           ((0u - ((left >> 1) & 1u)) & (right << 16));
}

// One block builds eight rows of all subset sums for eight products.
// Both halves of a lookup share one 32-byte memory sector.
__global__ void prepare(Pairs pairs, Matrix* table, Word* invalid) {
    int group = blockIdx.x / 2, half = blockIdx.x % 2;
    Word bits = threadIdx.x;
    uint4 v = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        Word term = pairs.term[8 * group + j];
        Word left = term >> (half * 8);
        Word right = (term >> 16) & (0u - ((bits >> j) & 1u));
        v.x ^= rows(left, right);
        v.y ^= rows(left >> 2, right);
        v.z ^= rows(left >> 4, right);
        v.w ^= rows(left >> 6, right);
    }
    Matrix& entry = table[group * 256 + bits];
    if (half) entry.hi = v;
    else entry.lo = v;
    if (!blockIdx.x && !bits) *invalid = 0;
}

// Set the high bit of each nonzero halfword, without cross-halfword carry.
__device__ __forceinline__ Word nonzero(Word x) {
    return ((x & 0x7fff7fffu) + 0x7fff7fffu) | x;
}

__device__ __forceinline__ bool rankOne(const Matrix* table, Mask mask) {
    Word x[8] = {};
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        Matrix v = table[g * 256 + ((mask >> (8 * g)) & 255)];
        x[0] ^= v.lo.x; x[1] ^= v.lo.y; x[2] ^= v.lo.z; x[3] ^= v.lo.w;
        x[4] ^= v.hi.x; x[5] ^= v.hi.y; x[6] ^= v.hi.z; x[7] ^= v.hi.w;
    }
    // Over F2 all nonzero rows must equal their bitwise union. Exclude
    // the zero matrix even when the support itself is nonempty.
    Word pattern = 0, bad = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) pattern |= x[j];
    pattern |= (pattern >> 16) | (pattern << 16);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        bad |= nonzero(x[j]) & nonzero(x[j] ^ pattern);
    return pattern != 0 && !(bad & 0x80008000u);
}

__global__ void search(const Matrix* __restrict__ table, const Mask* __restrict__ masks,
                       int count, Word* flags, Word* invalid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Mask mask = i < count ? masks[i] : 0;
    if (__any_sync(0xffffffffu, (mask >> 48) != 0) && !(i & 31)) atomicExch(invalid, 1u);
    Word hits = __ballot_sync(0xffffffffu, rankOne(table, mask));
    if (!(i & 31) && i < count) flags[i / 32] = hits;
}

constexpr int RootBatch = 64;
constexpr Word W = 0xffffffffu;
struct AxisRows {
    Mask left[16], right[16], mixed[8];
    Word value[48];
};
struct Enumeration {
    Mask roots[RootBatch * 48];
    AxisRows axes[RootBatch * 3];
    Word counts[RootBatch * 3];
    Mask hits[RootBatch * 3 * 256];
};

// Store columns as bitsets of products. Mixing rows avoids large nullspaces
// when the first few coordinates of a root happen to be very sparse.
__global__ void encode(Enumeration* batch) {
    int id = blockIdx.x, axis = id % 3, i = threadIdx.x;
    const Mask* root = batch->roots + 48 * (id / 3);
    AxisRows& a = batch->axes[id];
    int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
    if (i < 48) a.value[i] = Word(root[i] >> c) & 65535;
    if (i >= 32) return;
    Mask column = 0;
    for (int t = 0; t < 48; ++t)
        column |= ((root[t] >> ((i < 16 ? b : c) + (i % 16))) & 1) << t;
    if (i < 16) a.left[i] = column;
    else a.right[i - 16] = column;
    __syncwarp();
    if (i < 8) {
        constexpr Word mix[] = {0xa691,0x378e,0xf153,0x7cc4,0x256f,0x89fa,0xd4b1,0x4b3d};
        Mask row = 0;
        for (Word x = mix[i]; x; x &= x - 1) row ^= a.left[__ffs(x) - 1];
        a.mixed[i] = row;
    }
}

__device__ __forceinline__ Mask broadcast(Mask x, int source) {
    return __shfl_sync(W, x, source);
}

// One warp handles one possible left-factor pattern on the mixed rows.
// A zero bit forces that row to zero. A one forces equality to the first
// marked row, which must itself be nonzero when accepting a solution.
template<int Bits>
__global__ void enumerate(Enumeration* batch, unsigned capacity) {
    constexpr int Rows = Bits / 2;
    int id = blockIdx.y, lane = threadIdx.x % 32;
    int pattern = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const AxisRows& a = batch->axes[id];
    Mask ref = pattern ? a.mixed[__ffs(pattern) - 1] : 0;
    Mask right = a.right[lane % 16];
    Mask row[Rows], pivot[Rows] = {};
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        int i = 2 * j + lane / 16;
        row[j] = (a.mixed[i] ^ ((pattern >> i) & 1 ? ref : 0)) & right;
    }
    // Gauss-Jordan reduction. Each equation stays in its original lane.
    // Once pivoted it still participates in clearing later pivot columns.
    Mask free = (Mask(1) << 48) - 1;
    for (int step = 0; step < 48; ++step) {
        Mask choice = 0;
        #pragma unroll
        for (int j = 0; j < Rows; ++j)
            if (!pivot[j] && row[j]) choice = row[j];
        Word any = __ballot_sync(W, choice != 0);
        if (!any) break;
        int source = __ffs(any) - 1;
        Mask equation = broadcast(choice, source);
        Mask bit = equation & -equation;
        free ^= bit;
        bool take = source == lane;
        #pragma unroll
        for (int j = Rows - 1; j >= 0; --j) {
            if (take && !pivot[j] && row[j]) {
                pivot[j] = bit;
                take = false;
            } else if (row[j] & bit) row[j] ^= equation;
        }
    }
    if (!free) return;
    // Fail the whole axis on either bound, never publish a partial set.
    if (__popcll(free) > 7) {
        if (!lane) atomicMax(batch->counts + id, capacity + 1);
        return;
    }
    Mask selected = lane < 16 ? a.left[lane] : ref;
    for (Mask x = free; x; x = (x - 1) & free) {
        Mask parts = 0;
        #pragma unroll
        for (int j = 0; j < Rows; ++j)
            if (__popcll(row[j] & x) & 1) parts |= pivot[j];
        Mask mask = x | __reduce_or_sync(W, Word(parts)) |
                    (Mask(__reduce_or_sync(W, Word(parts >> 32))) << 32);
        if (!(mask & (mask - 1))) continue;
        // Verify every original row. The zero pattern also covers rank-one
        // images whose left factor lies in the projection kernel.
        Word value = 0;
        for (Mask m = mask & selected; m; m &= m - 1) value ^= a.value[__ffsll(m) - 1];
        Word common = __reduce_or_sync(W, lane < 16 ? value : 0u);
        bool ok = lane < 16 ? (!value || value == common) : (!pattern || value != 0);
        if (__all_sync(W, ok) && common && !lane) {
            Word k = atomicAdd(batch->counts + id, 1u);
            if (k < capacity) batch->hits[id * capacity + k] = mask;
        }
    }
}

// Keep the device workspace bounded regardless of input size. CUDA releases
// these resources at context teardown. Calls on one device share a stream.
struct Workspace {
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    Matrix* buffer = nullptr;
    Mask* staging = nullptr;
    Enumeration* batch = nullptr;
    std::mutex gate;
};
Workspace& workspace(int device) {
    static std::map<int, Workspace> devices;
    static std::mutex gate;
    std::lock_guard<std::mutex> lock(gate);
    return devices[device];
}
}

#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) return int(rc); } while (0)

extern "C" __declspec(dllexport) int circuit_enumerate(const Mask* roots, int count, int bits,
        int capacity, Word* counts, Mask* masks, float* ms) {
    if (!roots || !counts || !masks || !ms || count < 1 || count > RootBatch ||
        capacity < 1 || capacity > 256 || (bits != 6 && bits != 8)) return int(cudaErrorInvalidValue);
    int device;
    CHECK(cudaGetDevice(&device));
    Workspace& ws = workspace(device);
    std::lock_guard<std::mutex> lock(ws.gate);
    if (!ws.stream) CHECK(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.begin) CHECK(cudaEventCreate(&ws.begin));
    if (!ws.end) CHECK(cudaEventCreate(&ws.end));
    if (!ws.batch) CHECK(cudaMalloc(&ws.batch, sizeof(Enumeration)));
    cudaStream_t stream = ws.stream;
    struct Drain {
        cudaStream_t stream;
        ~Drain() { if (stream) cudaStreamSynchronize(stream); }
    } pending{stream};
    Enumeration* batch = ws.batch;
    size_t countBytes = 3 * count * sizeof(Word), maskBytes = 3 * count * capacity * sizeof(Mask);
    CHECK(cudaMemcpyAsync(batch->roots, roots, 48 * count * sizeof(Mask), cudaMemcpyHostToDevice, stream));
    CHECK(cudaEventRecord(ws.begin, stream));
    CHECK(cudaMemsetAsync(batch->counts, 0, countBytes, stream));
    CHECK(cudaMemsetAsync(batch->hits, 0, maskBytes, stream));
    encode<<<3 * count, 64, 0, stream>>>(batch);
    CHECK(cudaGetLastError());
    dim3 grid((1 << bits) / 4, 3 * count);
    if (bits == 6) enumerate<6><<<grid, 128, 0, stream>>>(batch, capacity);
    else enumerate<8><<<grid, 128, 0, stream>>>(batch, capacity);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(ws.end, stream));
    CHECK(cudaMemcpyAsync(counts, batch->counts, countBytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaMemcpyAsync(masks, batch->hits, maskBytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    pending.stream = nullptr;
    CHECK(cudaEventElapsedTime(ms, ws.begin, ws.end));
    return 0;
}

// flags has ceil(count/32) output words. The trailing validity word stays
// in the native workspace. Event time covers table construction and search.
extern "C" __declspec(dllexport) int circuit_search(const Mask* terms, int axis, const Mask* masks,
                                                    int count, Word* flags, float* ms) {
    if (!terms || unsigned(axis) >= 3 || !masks || count <= 0 || !flags || !ms)
        return int(cudaErrorInvalidValue);
    Pairs pairs;
    int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
    for (int i = 0; i < 48; ++i)
        pairs.term[i] = (Word(terms[i] >> b) & 65535u) | (Word(terms[i] >> c) << 16);

    int device;
    CHECK(cudaGetDevice(&device));
    Workspace& ws = workspace(device);
    std::lock_guard<std::mutex> lock(ws.gate);
    if (!ws.stream) CHECK(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.begin) CHECK(cudaEventCreate(&ws.begin));
    if (!ws.end) CHECK(cudaEventCreate(&ws.end));
    constexpr int Entries = Groups * 256;
    constexpr size_t TransferBytes = Tile * sizeof(Mask) + (Tile / 32 + 1) * sizeof(Word);
    if (!ws.buffer) CHECK(cudaMalloc(&ws.buffer, Entries * sizeof(Matrix) + TransferBytes));
    if (!ws.staging) CHECK(cudaMallocHost(&ws.staging, TransferBytes));
    Matrix* table = ws.buffer;
    Mask* input = reinterpret_cast<Mask*>(table + Entries);
    Word* output = reinterpret_cast<Word*>(input + Tile);
    Word* hostOutput = reinterpret_cast<Word*>(ws.staging + Tile);
    cudaStream_t stream = ws.stream;
    // Do not reuse the staging buffers with transfers outstanding, including
    // on a kernel launch or event error.
    struct Pending {
        cudaStream_t stream;
        ~Pending() { if (stream) cudaStreamSynchronize(stream); }
    } pending{stream};
    *ms = 0;
    while (count > 0) {
        int n = count < Tile ? count : Tile;
        int words = (n + 31) / 32;
        std::memcpy(ws.staging, masks, n * sizeof(Mask));
        CHECK(cudaMemcpyAsync(input, ws.staging, n * sizeof(Mask), cudaMemcpyHostToDevice, stream));
        CHECK(cudaEventRecord(ws.begin, stream));
        prepare<<<2 * Groups, 256, 0, stream>>>(pairs, table, output + words);
        CHECK(cudaGetLastError());
        search<<<(n + Threads - 1) / Threads, Threads, 0, stream>>>(table, input, n, output, output + words);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(ws.end, stream));
        CHECK(cudaMemcpyAsync(hostOutput, output, (words + 1) * sizeof(Word), cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (hostOutput[words]) return -1;
        std::memcpy(flags, hostOutput, words * sizeof(Word));
        float elapsed;
        CHECK(cudaEventElapsedTime(&elapsed, ws.begin, ws.end));
        *ms += elapsed;
        count -= n;
        masks += n;
        flags += words;
    }
    pending.stream = nullptr;
    return 0;
}
