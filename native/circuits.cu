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

// Keep the device workspace bounded regardless of input size. CUDA releases
// these resources at context teardown. Calls on one device share a stream.
struct Workspace {
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    Matrix* buffer = nullptr;
    Mask* staging = nullptr;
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
