#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

#define API extern "C" EXPORT
#define CUDA_RETURN(call) do { cudaError_t error = (call); if (error != cudaSuccess) return (int)error; } while (0)

struct DyadicOperation {
    int kind, first, second, leg, other, reserved;
    long long numerator, denominator;
    int auxiliary[48];
};
static_assert(sizeof(DyadicOperation) == 232);

struct WalkState {
    long long score, bestScore, steps, bestStep, accepted[6], rankReductions, restarts;
    int slots, bestTerms, peakSlots, guided, slack, restartPeriod;
    int bridge, pending, previousFirst, previousSecond, previousLeg, previousRatio;
    unsigned long long* visited;
    unsigned long long skipped;
    unsigned random;
};

struct RuleScratch {
    DyadicOperation operation;
    int before[96], after[96];
    int invalid, oldSlots, beforeCount, afterCount;
};

template<class Value> struct DeviceBuffer {
    Value* pointer = nullptr;
    size_t capacity = 0;
    ~DeviceBuffer() { cudaFree(pointer); }
    cudaError_t resize(size_t count) {
        if (capacity >= count) return cudaSuccess;
        cudaError_t status = cudaFree(pointer);
        pointer = nullptr; capacity = 0;
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&pointer, count * sizeof(Value));
        if (status == cudaSuccess) capacity = count;
        return status;
    }
};

__device__ unsigned advance(unsigned& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}

__device__ bool zeroTerm(const int* term) {
    for (int leg = 0; leg < 3; leg++) {
        bool nonzero = false;
        for (int coordinate = 0; coordinate < 16; coordinate++) nonzero |= term[leg * 16 + coordinate] != 0;
        if (!nonzero) return true;
    }
    return false;
}

__device__ long long termScore(const int* term) {
    if (zeroTerm(term)) return 0;
    long long result = 1000000;
    for (int index = 0; index < 48; index++) result += term[index] != 0;
    return result;
}

__device__ unsigned long long appendHash(unsigned long long hash, int value) {
    return (hash ^ (unsigned)value) * 1099511628211ULL;
}

__device__ unsigned long long factorHash(const int* factor) {
    unsigned long long result = 1469598103934665603ULL;
    for (int coordinate = 0; coordinate < 16; coordinate++) result = appendHash(result, factor[coordinate]);
    return result;
}

__device__ void updateHashes(const int* terms, unsigned long long* hashes, int slot) {
    if (threadIdx.x < 3) hashes[slot * 3 + threadIdx.x] = factorHash(terms + slot * 48 + threadIdx.x * 16);
}

__device__ bool applyRule(int* terms, unsigned long long* hashes, WalkState& state, int capacity, int magnitude, int denominator, RuleScratch& scratch) {
    DyadicOperation& operation = scratch.operation;
    if (threadIdx.x == 0) {
        scratch.invalid = 0; scratch.oldSlots = state.slots;
        int kind = operation.kind;
        scratch.beforeCount = kind == 5 ? 0 : (kind == 1 || kind == 3 ? 2 : 1);
        scratch.afterCount = kind == 4 ? 0 : (kind == 0 || kind == 3 ? 2 : 1);
        if (kind < 0 || kind > 5 || operation.leg < 0 || operation.leg > 2) scratch.invalid = 1;
        if (scratch.beforeCount && (operation.first < 0 || operation.first >= state.slots)) scratch.invalid = 1;
        if (scratch.beforeCount == 2 && (operation.second < 0 || operation.second >= state.slots || operation.first == operation.second)) scratch.invalid = 1;
        if (state.slots - scratch.beforeCount + scratch.afterCount > capacity) scratch.invalid = 1;
        if ((kind == 2 || kind == 3) && (!operation.denominator || operation.denominator > INT_MAX || operation.denominator < -INT_MAX || operation.numerator > INT_MAX || operation.numerator < -INT_MAX)) scratch.invalid = 1;
        if (kind == 2 && (!operation.numerator || operation.other < 0 || operation.other > 2 || operation.other == operation.leg)) scratch.invalid = 1;
    }
    __syncthreads();
    if (scratch.invalid) return false;
    for (int index = threadIdx.x; index < scratch.beforeCount * 48; index += blockDim.x) {
        int slot = index < 48 ? operation.first : operation.second;
        scratch.before[index] = terms[slot * 48 + index % 48];
    }
    __syncthreads();
    if (threadIdx.x == 0 && operation.kind == 4 && !zeroTerm(scratch.before)) atomicOr(&scratch.invalid, 1);
    if (threadIdx.x == 0 && operation.kind == 5 && !zeroTerm(operation.auxiliary)) atomicOr(&scratch.invalid, 1);
    for (int index = threadIdx.x; index < scratch.afterCount * 48; index += blockDim.x) {
        int coordinate = index % 16, leg = (index % 48) / 16, output = index / 48;
        long long value = 0;
        if (operation.kind == 0) {
            value = scratch.before[index % 48];
            if (leg == operation.leg) value = output == 0 ? operation.auxiliary[coordinate] : value - operation.auxiliary[coordinate];
        } else if (operation.kind == 1) {
            value = scratch.before[index];
            if (leg == operation.leg) value += scratch.before[index + 48];
            else if (scratch.before[index] != scratch.before[index + 48]) atomicOr(&scratch.invalid, 1);
        } else if (operation.kind == 2) {
            value = scratch.before[index];
            long long numerator = 1, divisor = 1;
            if (leg == operation.leg) { numerator = operation.numerator; divisor = operation.denominator; }
            if (leg == operation.other) { numerator = operation.denominator; divisor = operation.numerator; }
            value *= numerator;
            if (value % divisor) atomicOr(&scratch.invalid, 1);
            value /= divisor;
        } else if (operation.kind == 3) {
            value = scratch.before[index];
            if (leg == operation.leg && scratch.before[index % 48] != scratch.before[index % 48 + 48]) atomicOr(&scratch.invalid, 1);
            if (output == 0 && leg == (operation.leg + 1) % 3) {
                long long product = (long long)scratch.before[index + 48] * operation.numerator;
                if (product % operation.denominator) atomicOr(&scratch.invalid, 1);
                value += product / operation.denominator;
            }
            if (output == 1 && leg == (operation.leg + 2) % 3) {
                long long product = (long long)scratch.before[index - 48] * operation.numerator;
                if (product % operation.denominator) atomicOr(&scratch.invalid, 1);
                value -= product / operation.denominator;
            }
        } else if (operation.kind == 5) value = operation.auxiliary[index];
        if (value < -magnitude * 512LL || value > magnitude * 512LL || value % (512 / denominator)) atomicOr(&scratch.invalid, 1);
        scratch.after[index] = value >= INT_MIN && value <= INT_MAX ? (int)value : 0;
    }
    __syncthreads();
    if (scratch.invalid) return false;
    if (threadIdx.x == 0) {
        long long previousRank = state.score / 1000000;
        for (int index = 0; index < scratch.beforeCount; index++) state.score -= termScore(scratch.before + index * 48);
        for (int index = 0; index < scratch.afterCount; index++) state.score += termScore(scratch.after + index * 48);
        state.rankReductions += state.score / 1000000 < previousRank;
    }
    for (int index = threadIdx.x; index < scratch.afterCount * 48; index += blockDim.x) {
        int slot = operation.first;
        if (operation.kind == 5) slot = scratch.oldSlots;
        else if (index >= 48) slot = operation.kind == 0 ? scratch.oldSlots : operation.second;
        terms[slot * 48 + index % 48] = scratch.after[index];
    }
    __syncthreads();
    if (scratch.afterCount) updateHashes(terms, hashes, operation.kind == 5 ? scratch.oldSlots : operation.first);
    if (scratch.afterCount == 2) updateHashes(terms, hashes, operation.kind == 0 ? scratch.oldSlots : operation.second);
    __syncthreads();
    if (operation.kind == 1 || operation.kind == 4) {
        int removed = operation.kind == 1 ? operation.second : operation.first;
        int last = scratch.oldSlots - 1;
        if (removed != last) {
            for (int index = threadIdx.x; index < 48; index += blockDim.x) terms[removed * 48 + index] = terms[last * 48 + index];
            if (threadIdx.x < 3) hashes[removed * 3 + threadIdx.x] = hashes[last * 3 + threadIdx.x];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        state.slots += scratch.afterCount - scratch.beforeCount;
        state.peakSlots = max(state.peakSlots, state.slots);
        state.accepted[operation.kind]++;
    }
    __syncthreads();
    return true;
}

constexpr int historySize = 1024;

__global__ void initialize(const int* initial, int initialTerms, int* terms, unsigned long long* hashes, int* best, WalkState* states, int capacity, unsigned seed, unsigned walkOffset, int policy, unsigned long long* history = nullptr) {
    int walk = blockIdx.x;
    int* current = terms + (size_t)walk * capacity * 48;
    unsigned long long* currentHashes = hashes + (size_t)walk * capacity * 3;
    if (policy == 4)
        for (int index = threadIdx.x; index < historySize; index += blockDim.x) history[walk * historySize + index] = 0;
    for (int index = threadIdx.x; index < initialTerms * 48; index += blockDim.x) current[index] = initial[index];
    __syncthreads();
    for (int index = threadIdx.x; index < initialTerms * 3; index += blockDim.x) currentHashes[index] = factorHash(current + (index / 3) * 48 + (index % 3) * 16);
    if (threadIdx.x == 0) {
        WalkState state = {};
        state.slots = state.peakSlots = initialTerms;
        unsigned identity = walk + walkOffset;
        state.bridge = policy >= 3;
        if (policy == 4) state.visited = history + walk * historySize;
        state.guided = state.bridge || policy == 1 || (policy == 2 && identity % 32 != 31);
        int tier = (identity / 8) % 4;
        state.slack = tier == 0 ? 0 : 1 << (tier - 1);
        state.restartPeriod = 2048 << (identity % 3);
        if (state.bridge) {
            state.slack = 1 << min(tier, 2);
            state.restartPeriod = 64 << (identity % 4);
        }
        state.random = seed ^ ((walk + walkOffset + 1) * 747796405U);
        if (!state.random) state.random = 1;
        for (int index = 0; index < initialTerms; index++) {
            state.score += termScore(current + index * 48);
            if (!zeroTerm(current + index * 48)) {
                if (best) for (int coordinate = 0; coordinate < 48; coordinate++) best[((size_t)walk * initialTerms + state.bestTerms) * 48 + coordinate] = current[index * 48 + coordinate];
                state.bestTerms++;
            }
        }
        state.bestScore = state.score; states[walk] = state;
    }
}

__device__ void propose(const int* terms, const unsigned long long* hashes, WalkState& state, int magnitude, int denominator, DyadicOperation& operation) {
    operation = {};
    operation.kind = -1;
    if (!state.slots) return;
    unsigned& random = state.random;
    int first = advance(random) % state.slots, leg = advance(random) % 3, kind = advance(random) % 6;
    bool broad = advance(random) % 100 == 0;
    operation.first = first; operation.leg = leg; operation.denominator = 1;
    const int* source = terms + first * 48;
    if (zeroTerm(source)) { operation.kind = 4; return; }
    int quantum = 512 / denominator, limit = magnitude * denominator;
    if (kind == 0) {
        operation.kind = 0;
        if (broad) {
            for (int coordinate = 0; coordinate < 16; coordinate++) operation.auxiliary[coordinate] = ((int)(advance(random) % (2 * limit + 1)) - limit) * quantum;
        } else {
            bool half = advance(random) % 2 == 0;
            for (int coordinate = 0; coordinate < 16; coordinate++) half &= source[leg * 16 + coordinate] % (2 * quantum) == 0;
            if (half) for (int coordinate = 0; coordinate < 16; coordinate++) operation.auxiliary[coordinate] = source[leg * 16 + coordinate] / 2;
            else {
                int coordinate = advance(random) % 16;
                operation.auxiliary[coordinate] = advance(random) % 2 ? ((int)(advance(random) % 17) - 8) * 64 : source[leg * 16 + coordinate];
            }
        }
        return;
    }
    if (kind == 1) {
        operation.kind = 2; operation.other = (leg + 1 + advance(random) % 2) % 3;
        operation.numerator = broad ? 1 + advance(random) % 512 : 1 << (advance(random) % 4);
        operation.denominator = broad ? 1 + advance(random) % 512 : 1 << (advance(random) % 4);
        if (advance(random) % 2) operation.numerator = -operation.numerator;
        return;
    }
    if (kind == 5) {
        if (!broad) return;
        operation.kind = 5;
        for (int coordinate = 0; coordinate < 48; coordinate++) operation.auxiliary[coordinate] = coordinate / 16 == leg ? 0 : ((int)(advance(random) % (2 * limit + 1)) - limit) * quantum;
        return;
    }
    int start = advance(random) % state.slots, partner = -1;
    for (int offset = 0; offset < state.slots; offset++) {
        int candidate = (start + offset) % state.slots;
        if (candidate == first) continue;
        bool equal = true;
        for (int factor = 0; factor < 3; factor++)
            if ((kind == 2 && factor != leg) || (kind != 2 && factor == leg)) equal &= hashes[first * 3 + factor] == hashes[candidate * 3 + factor];
        if (equal) { partner = candidate; break; }
    }
    if (partner < 0) return;
    operation.second = partner;
    operation.kind = kind == 2 ? 1 : 3;
    if (operation.kind == 3) {
        operation.numerator = 1 << (advance(random) % 4);
        if (advance(random) % 2) operation.numerator = -operation.numerator;
        operation.denominator = 1 << (advance(random) % 4);
    }
}

__device__ void proposeGuided(const int* terms, const unsigned long long* hashes, WalkState& state, int magnitude, int denominator, DyadicOperation& operation) {
    operation = {};
    operation.kind = -1;
    if (!state.slots) return;
    unsigned& random = state.random;
    int first = advance(random) % state.slots, leg = advance(random) % 3;
    operation.first = first; operation.leg = leg; operation.denominator = 1;
    if (state.steps % 4 == 0) {
        for (int offset = 0; offset < state.slots; offset++) {
            int candidate = (first + offset) % state.slots;
            if (zeroTerm(terms + candidate * 48)) { operation.kind = 4; operation.first = candidate; return; }
        }
    }
    const int* source = terms + first * 48;
    if (zeroTerm(source)) { operation.kind = 4; return; }
    int choice = advance(random) % 100;
    bool canGrow = state.slots < state.bestTerms + state.slack;
    if (choice < 8 && canGrow) {
        operation.kind = 0;
        int split = advance(random) % 4;
        if (split == 0) {
            int partner = advance(random) % state.slots;
            for (int coordinate = 0; coordinate < 16; coordinate++) operation.auxiliary[coordinate] = terms[partner * 48 + leg * 16 + coordinate];
        } else if (split == 1) {
            for (int coordinate = 0; coordinate < 16; coordinate++) {
                int value = source[leg * 16 + coordinate];
                if (value % 2) { operation.kind = -1; return; }
                operation.auxiliary[coordinate] = value / 2;
            }
        } else {
            int start = advance(random) % 16;
            for (int offset = 0; offset < 16; offset++) {
                int coordinate = (start + offset) % 16;
                if (source[leg * 16 + coordinate]) { operation.auxiliary[coordinate] = source[leg * 16 + coordinate]; break; }
            }
        }
        return;
    }
    if (choice >= 8 && choice < 20) {
        operation.kind = 2; operation.other = (leg + 1 + advance(random) % 2) % 3;
        if (advance(random) % 4 != 0) {
            for (int coordinate = 0; coordinate < 16; coordinate++) if (source[leg * 16 + coordinate]) {
                operation.numerator = 512; operation.denominator = source[leg * 16 + coordinate];
                if (operation.numerator == operation.denominator) operation.kind = -1;
                return;
            }
        }
        operation.numerator = 1 << (advance(random) % 4);
        if (advance(random) % 2) operation.numerator = -operation.numerator;
        operation.denominator = 1 << (advance(random) % 4);
        return;
    }
    if (choice == 99 && canGrow && advance(random) % 100 == 0) {
        int quantum = 512 / denominator, limit = magnitude * denominator;
        operation.kind = 5;
        for (int coordinate = 0; coordinate < 48; coordinate++) operation.auxiliary[coordinate] = coordinate / 16 == leg ? 0 : ((int)(advance(random) % (2 * limit + 1)) - limit) * quantum;
        return;
    }
    int start = advance(random) % state.slots, partner = -1;
    for (int offset = 0; offset < state.slots; offset++) {
        int candidate = (start + offset) % state.slots;
        if (candidate == first) continue;
        bool same[3];
        int shared = 0;
        for (int factor = 0; factor < 3; factor++) { same[factor] = hashes[first * 3 + factor] == hashes[candidate * 3 + factor]; shared += same[factor]; }
        if (shared >= 2) {
            operation.kind = 1; operation.second = candidate;
            for (int factor = 0; factor < 3; factor++) if (!same[factor]) operation.leg = factor;
            return;
        }
        if (partner < 0 && same[leg]) partner = candidate;
        if (partner >= 0 && choice >= 50) break;
    }
    if (partner < 0) return;
    operation.kind = 3; operation.second = partner;
    if (advance(random) % 4 != 0) {
        bool input = advance(random) % 2 == 0;
        int factor = (leg + (input ? 1 : 2)) % 3;
        int coordinateStart = advance(random) % 16;
        for (int offset = 0; offset < 16; offset++) {
            int coordinate = (coordinateStart + offset) % 16;
            int left = source[factor * 16 + coordinate], right = terms[partner * 48 + factor * 16 + coordinate];
            if (left && right) { operation.numerator = input ? -left : right; operation.denominator = input ? right : left; return; }
        }
    }
    operation.numerator = 1 << (advance(random) % 4);
    if (advance(random) % 2) operation.numerator = -operation.numerator;
    operation.denominator = 1 << (advance(random) % 4);
}

__device__ unsigned bridgeNoise(unsigned seed, unsigned index) {
    unsigned value = seed ^ (index * 0x9e3779b9U);
    value ^= value >> 16;
    value *= 0x7feb352dU;
    return value ^ (value >> 15);
}

__device__ int bridgeRatio(int lane) {
    return (lane < 4 ? 2 : lane < 8 ? 1 : 4) * (lane & 2 ? -1 : 1);
}

__device__ unsigned long long termKey(const unsigned long long* factors, int leg = -1, unsigned long long replacement = 0) {
    unsigned long long key = 0;
    for (int axis = 0; axis < 3; axis++)
        key = (key ^ (axis == leg ? replacement : factors[axis])) * 0x9e3779b97f4a7c15ULL;
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
}

__device__ bool seen(WalkState& state, unsigned long long key) {
    if (!key || state.visited[key % historySize] != key) return false;
    atomicAdd(&state.skipped, 1ULL);
    return true;
}

__device__ void proposeBridge(const int* terms, const unsigned long long* hashes, WalkState& state, int capacity, int magnitude, int denominator, DyadicOperation& operation) {
    __shared__ unsigned long long factors[64 * 3];
    __shared__ unsigned long long subtotals[2], currentKey;
    __shared__ unsigned choice, seed;
    int lane = threadIdx.x, count = state.slots;
    if (!lane) {
        operation = {};
        operation.kind = -1;
        operation.denominator = 1;
        choice = 0;
        seed = advance(state.random);
    }
    for (int index = lane; index < count * 3; index += 64) factors[index] = hashes[index];
    __syncthreads();
    if (count < 2) return;
    if (state.visited) {
        unsigned long long subtotal = lane < count ? termKey(factors + lane * 3) : 0;
        for (int offset = 16; offset; offset >>= 1) subtotal += __shfl_down_sync(0xffffffffU, subtotal, offset);
        if (lane % 32 == 0) subtotals[lane / 32] = subtotal;
        __syncthreads();
        if (!lane) {
            currentKey = subtotals[0] + subtotals[1];
            state.visited[currentKey % historySize] = currentKey;
        }
        __syncthreads();
    }
    if (state.pending) {
        if (!lane) {
            operation.kind = 3;
            operation.first = state.previousFirst;
            operation.second = state.previousSecond;
            operation.leg = state.previousLeg;
        }
    } else {
        if (lane < count) {
            unsigned best = 0;
            if (zeroTerm(terms + lane * 48)) best = (4U << 28) | lane;
            for (int partner = 0; partner < lane; partner++) {
                int mask = (factors[lane * 3] == factors[partner * 3]) |
                    ((factors[lane * 3 + 1] == factors[partner * 3 + 1]) << 1) |
                    ((factors[lane * 3 + 2] == factors[partner * 3 + 2]) << 2);
                if (!mask) continue;
                bool repeated = state.previousRatio && ((lane == state.previousFirst && partner == state.previousSecond) ||
                    (lane == state.previousSecond && partner == state.previousFirst));
                unsigned priority = __popc(mask) >= 2 ? 3 : repeated ? 1 : 2;
                unsigned pair = lane | (partner << 6) | (mask << 12);
                best = max(best, (priority << 28) | ((bridgeNoise(seed, pair) & 8191) << 15) | pair);
            }
            if (best) atomicMax(&choice, best);
        }
        __syncthreads();
        if (!lane) {
            int priority = choice >> 28, mask = (choice >> 12) & 7;
            operation.first = choice & 63;
            operation.second = (choice >> 6) & 63;
            if (priority == 4) operation.kind = 4;
            else if (priority == 3) {
                operation.kind = 1;
                operation.leg = mask == 7 ? seed % 3 : __ffs(7 ^ mask) - 1;
            } else if (count < min(64, min(capacity, state.bestTerms + state.slack)) &&
                       (!priority || seed % (priority == 1 ? 4 : 32) == 0)) {
                operation.kind = 0;
                operation.first = (seed >> 8) % count;
                operation.leg = (seed >> 16) % 3;
            } else if (priority) {
                operation.kind = 3;
                operation.leg = __ffs(mask) - 1;
            }
        }
    }
    __syncthreads();
    int first = operation.first, leg = operation.leg;
    int limit = magnitude * 512, quantum = 512 / denominator;
    if (operation.kind == 0) {
        if (!lane) choice = 0;
        __syncthreads();
        if (lane < count && lane != first && factors[lane * 3 + leg] != factors[first * 3 + leg]) {
            int score = 32;
            bool valid = true;
            unsigned long long rest = 1469598103934665603ULL;
            for (int index = leg * 16; index < leg * 16 + 16; index++) {
                int source = terms[first * 48 + index], part = terms[lane * 48 + index];
                rest = appendHash(rest, source - part);
                valid &= abs(source - part) <= limit;
                score += (source == part && part != 0) * 2 - (source == 0 && part != 0);
            }
            if (state.visited && valid) {
                const auto* original = factors + first * 3;
                valid = !seen(state, currentKey - termKey(original) + termKey(original, leg, factors[lane * 3 + leg]) + termKey(original, leg, rest));
            }
            unsigned noise = bridgeNoise(seed, lane);
            if (valid) atomicMax(&choice, ((score + (noise & 7)) << 16) | (noise & 0xffc0U) | lane);
        }
        __syncthreads();
        if (!choice) { if (!lane) operation.kind = -1; return; }
        if (!lane) operation.second = choice & 63;
        if (lane < 16) operation.auxiliary[lane] = terms[(choice & 63) * 48 + leg * 16 + lane];
    } else if (operation.kind == 3) {
        int second = operation.second;
        int left = lane & 1 ? second : first, right = lane & 1 ? first : second;
        if (!lane) choice = 0;
        __syncthreads();
        if (lane < 12) {
            int ratio = bridgeRatio(lane);
            bool inverse = state.previousRatio == -ratio && left == state.previousFirst &&
                           right == state.previousSecond && leg == state.previousLeg;
            int score = 40;
            bool valid = true;
            int inputLeg = (leg + 1) % 3, outputLeg = (leg + 2) % 3;
            unsigned long long inputHash = 1469598103934665603ULL, outputHash = inputHash;
            int inputBits = 0, outputBits = 0;
            for (int coordinate = 0; coordinate < 16; coordinate++) {
                int input = inputLeg * 16 + coordinate, output = outputLeg * 16 + coordinate;
                int beforeInput = terms[left * 48 + input], beforeOutput = terms[right * 48 + output];
                int afterInput = 2 * beforeInput + ratio * terms[right * 48 + input];
                int afterOutput = 2 * beforeOutput - ratio * terms[left * 48 + output];
                valid &= abs(afterInput) <= 2 * limit && abs(afterOutput) <= 2 * limit &&
                         !(afterInput % (2 * quantum)) && !(afterOutput % (2 * quantum));
                score += (beforeInput != 0) + (beforeOutput != 0) - (afterInput != 0) - (afterOutput != 0);
                inputBits |= afterInput;
                outputBits |= afterOutput;
                inputHash = appendHash(inputHash, afterInput / 2);
                outputHash = appendHash(outputHash, afterOutput / 2);
            }
            if (state.visited && valid) {
                const auto* leftTerm = factors + left * 3;
                const auto* rightTerm = factors + right * 3;
                valid = !seen(state, currentKey - termKey(leftTerm) - termKey(rightTerm)
                    + termKey(leftTerm, inputLeg, inputHash) + termKey(rightTerm, outputLeg, outputHash));
            }
            bool merge = inputHash == factors[right * 3 + inputLeg] || outputHash == factors[left * 3 + outputLeg];
            bool newMatch = false;
            for (int slot = 0; slot < count; slot++) {
                if (slot == left || slot == right) continue;
                bool shared = factors[slot * 3 + leg] == factors[left * 3 + leg];
                bool matchInput = inputHash == factors[slot * 3 + inputLeg];
                bool matchOutput = outputHash == factors[slot * 3 + outputLeg];
                merge |= matchInput && (shared || factors[slot * 3 + outputLeg] == factors[left * 3 + outputLeg]);
                merge |= matchOutput && (shared || factors[slot * 3 + inputLeg] == factors[right * 3 + inputLeg]);
                newMatch |= matchInput || matchOutput;
            }
            if (!inputBits || !outputBits) score += 512;
            else if (merge && !inverse) score += 256;
            else if (!inverse) score += 128 + (newMatch ? 6 : 0);
            unsigned noise = bridgeNoise(seed, lane);
            if (valid) atomicMax(&choice, ((score + (noise & 7)) << 16) | (noise & 0xfff0U) | lane);
        }
        __syncthreads();
        if (!lane) {
            if (!choice) { operation.kind = -1; return; }
            int winner = choice & 15;
            operation.first = winner & 1 ? second : first;
            operation.second = winner & 1 ? first : second;
            operation.numerator = bridgeRatio(winner);
            operation.denominator = 2;
        }
    }
}

__global__ void walkKernel(int* terms, unsigned long long* hashes, int* best, WalkState* states, int initialTerms, int capacity, int magnitude, int denominator, int steps, bool clearStats, DyadicOperation* trace, int* traceAccepted) {
    __shared__ RuleScratch scratch;
    __shared__ int save, active, position;
    int walk = blockIdx.x;
    int* current = terms + (size_t)walk * capacity * 48;
    unsigned long long* currentHashes = hashes + (size_t)walk * capacity * 3;
    WalkState& state = states[walk];
    if (clearStats && threadIdx.x < 6) state.accepted[threadIdx.x] = 0;
    if (clearStats && threadIdx.x == 0) { state.rankReductions = 0; state.restarts = 0; state.skipped = 0; }
    __syncthreads();
    for (int step = 0; step < steps; step++) {
        if (state.guided && state.steps > 0 && state.steps % state.restartPeriod == 0 && state.steps - state.bestStep >= state.restartPeriod) {
            int restored = state.bestTerms;
            for (int index = threadIdx.x; index < restored * 48; index += blockDim.x) current[index] = best[(size_t)walk * initialTerms * 48 + index];
            __syncthreads();
            for (int index = threadIdx.x; index < restored * 3; index += blockDim.x) currentHashes[index] = factorHash(current + (index / 3) * 48 + (index % 3) * 16);
            if (threadIdx.x == 0) {
                state.slots = restored; state.score = state.bestScore; state.steps++; state.restarts++;
                state.pending = state.previousRatio = 0;
                if (trace) { DyadicOperation marker = {}; marker.kind = 6; trace[step] = marker; }
                if (traceAccepted) traceAccepted[step] = 2;
            }
            __syncthreads();
            continue;
        }
        if (state.bridge) {
            proposeBridge(current, currentHashes, state, capacity, magnitude, denominator, scratch.operation);
            __syncthreads();
            if (!threadIdx.x && trace) trace[step] = scratch.operation;
        } else if (threadIdx.x == 0) {
            if (state.guided) proposeGuided(current, currentHashes, state, magnitude, denominator, scratch.operation);
            else propose(current, currentHashes, state, magnitude, denominator, scratch.operation);
            if (trace) trace[step] = scratch.operation;
        }
        __syncthreads();
        bool accepted = applyRule(current, currentHashes, state, capacity, magnitude, denominator, scratch);
        if (threadIdx.x == 0) {
            state.steps++; save = state.score < state.bestScore;
            if (state.bridge) {
                const DyadicOperation& move = scratch.operation;
                state.pending = accepted && move.kind == 0;
                state.previousFirst = move.first;
                state.previousSecond = move.second;
                state.previousLeg = move.leg;
                state.previousRatio = accepted && move.kind == 3 ? (int)move.numerator : 0;
            }
            if (traceAccepted) traceAccepted[step] = accepted ? 1 : 0;
            if (save) { state.bestScore = state.score; state.bestStep = state.steps; position = 0; }
        }
        __syncthreads();
        if (save) {
            for (int slot = 0; slot < state.slots; slot++) {
                if (threadIdx.x == 0) active = !zeroTerm(current + slot * 48);
                __syncthreads();
                if (active) {
                    for (int coordinate = threadIdx.x; coordinate < 48; coordinate += blockDim.x) best[((size_t)walk * initialTerms + position) * 48 + coordinate] = current[slot * 48 + coordinate];
                    __syncthreads();
                    if (threadIdx.x == 0) position++;
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) state.bestTerms = position;
        }
        __syncthreads();
    }
}

__global__ void replayKernel(int* terms, unsigned long long* hashes, WalkState* state, const DyadicOperation* operations, const int* expectedBefore, const int* expectedAfter, int* statuses, int begin, int end, int capacity, int magnitude, int denominator) {
    __shared__ RuleScratch scratch;
    for (int index = begin; index < end; index++) {
        if (threadIdx.x == 0) scratch.operation = operations[index];
        __syncthreads();
        bool accepted = applyRule(terms, hashes, *state, capacity, magnitude, denominator, scratch);
        if (threadIdx.x == 0) statuses[index] = accepted ? 1 : 0;
        __syncthreads();
        if (accepted && expectedBefore && expectedAfter) {
            for (int coordinate = threadIdx.x; coordinate < scratch.beforeCount * 48; coordinate += blockDim.x)
                if (scratch.before[coordinate] != expectedBefore[(size_t)index * 96 + coordinate]) atomicExch(statuses + index, -2);
            for (int coordinate = threadIdx.x; coordinate < scratch.afterCount * 48; coordinate += blockDim.x)
                if (scratch.after[coordinate] != expectedAfter[(size_t)index * 96 + coordinate]) atomicExch(statuses + index, -3);
        }
        __syncthreads();
    }
}

__global__ void selectKernel(const int* best, const int* terms, const WalkState* states, int walks, int initialTerms, int capacity, unsigned sample, int audit, int* selected, int* metadata, long long* summary) {
    __shared__ int chosen[5];
    if (threadIdx.x == 0) {
        long long scores[4] = {LLONG_MAX, LLONG_MAX, LLONG_MAX, LLONG_MAX};
        for (int slot = 0; slot < 4; slot++) chosen[slot] = -1;
        for (int index = 0; index < 16; index++) summary[index] = 0;
        for (int walk = 0; walk < walks; walk++) {
            for (int kind = 0; kind < 6; kind++) summary[kind] += states[walk].accepted[kind];
            summary[6] = max(summary[6], (long long)states[walk].peakSlots);
            summary[7] += states[walk].slots;
            summary[8] += states[walk].score / 1000000;
            summary[9] += states[walk].score / 1000000 <= states[walk].bestTerms;
            summary[10] += states[walk].slots == capacity;
            if (states[walk].guided) summary[11] = max(summary[11], (long long)states[walk].peakSlots);
            summary[12] += !states[walk].guided;
            summary[13] += states[walk].rankReductions;
            summary[14] += states[walk].restarts;
            summary[15] += states[walk].skipped;
            long long score = states[walk].bestScore; int candidate = walk;
            for (int slot = 0; slot < 4; slot++) if (score < scores[slot]) {
                long long previous = scores[slot]; int previousIndex = chosen[slot];
                scores[slot] = score; chosen[slot] = candidate; score = previous; candidate = previousIndex;
            }
        }
        chosen[4] = sample % walks;
        for (int slot = 0; slot < 5; slot++) {
            int walk = chosen[slot];
            metadata[slot * 4] = walk;
            metadata[slot * 4 + 1] = walk < 0 ? 0 : (slot == 4 ? (audit ? states[walk].slots : 0) : states[walk].bestTerms);
            long long step = walk < 0 ? 0 : (slot == 4 ? states[walk].steps : states[walk].bestStep);
            metadata[slot * 4 + 2] = (int)(step & 0xffffffffLL); metadata[slot * 4 + 3] = (int)(step >> 32);
        }
    }
    __syncthreads();
    for (int slot = 0; slot < 5; slot++) {
        int count = metadata[slot * 4 + 1], walk = chosen[slot];
        const int* source = slot == 4 ? terms + (size_t)walk * capacity * 48 : best + (size_t)max(walk, 0) * initialTerms * 48;
        for (int index = threadIdx.x; index < count * 48; index += blockDim.x) selected[(size_t)slot * capacity * 48 + index] = source[index];
    }
}

static bool validBounds(int initialTerms, int capacity, int magnitude, int denominator) {
    return initialTerms > 0 && initialTerms <= capacity && capacity <= 8192 && magnitude >= 1 && magnitude <= 64 && denominator >= 1 && denominator <= 512 && !(denominator & (denominator - 1));
}

static bool validInitial(const int* initial, int count, int magnitude, int denominator) {
    if (!initial) return false;
    for (int index = 0; index < count * 48; index++) if (initial[index] < -magnitude * 512 || initial[index] > magnitude * 512 || initial[index] % (512 / denominator)) return false;
    return true;
}

API int dyadic_replay(const int* initial, int initialTerms, int capacity, int magnitude, int denominator, const DyadicOperation* operations, int count, const int* expectedBefore, const int* expectedAfter, int* finalTerms, int* finalCount, int* statuses, int* peakSlots) {
    if (!validBounds(initialTerms, capacity, magnitude, denominator) || !validInitial(initial, initialTerms, magnitude, denominator) || count < 0 || count > 200000 || !finalTerms || !finalCount || !peakSlots || (count && (!operations || !statuses))) return -1;
    DeviceBuffer<int> source, current, before, after, codes;
    DeviceBuffer<unsigned long long> hashes; DeviceBuffer<WalkState> state; DeviceBuffer<DyadicOperation> moves;
    CUDA_RETURN(source.resize(initialTerms * 48)); CUDA_RETURN(current.resize((size_t)capacity * 48)); CUDA_RETURN(hashes.resize((size_t)capacity * 3)); CUDA_RETURN(state.resize(1));
    CUDA_RETURN(cudaMemcpy(source.pointer, initial, initialTerms * 48 * sizeof(int), cudaMemcpyHostToDevice));
    initialize<<<1, 64>>>(source.pointer, initialTerms, current.pointer, hashes.pointer, nullptr, state.pointer, capacity, 1, 0, 0);
    CUDA_RETURN(cudaGetLastError());
    if (count) {
        CUDA_RETURN(moves.resize(count)); CUDA_RETURN(codes.resize(count));
        CUDA_RETURN(cudaMemcpy(moves.pointer, operations, count * sizeof(DyadicOperation), cudaMemcpyHostToDevice));
        if (expectedBefore && expectedAfter) {
            CUDA_RETURN(before.resize((size_t)count * 96)); CUDA_RETURN(after.resize((size_t)count * 96));
            CUDA_RETURN(cudaMemcpy(before.pointer, expectedBefore, (size_t)count * 96 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_RETURN(cudaMemcpy(after.pointer, expectedAfter, (size_t)count * 96 * sizeof(int), cudaMemcpyHostToDevice));
        }
        for (int begin = 0; begin < count; begin += 256) {
            replayKernel<<<1, 64>>>(current.pointer, hashes.pointer, state.pointer, moves.pointer, before.pointer, after.pointer, codes.pointer, begin, (begin + 256 < count ? begin + 256 : count), capacity, magnitude, denominator);
            CUDA_RETURN(cudaGetLastError());
        }
        CUDA_RETURN(cudaMemcpy(statuses, codes.pointer, count * sizeof(int), cudaMemcpyDeviceToHost));
    }
    WalkState result;
    CUDA_RETURN(cudaMemcpy(&result, state.pointer, sizeof(result), cudaMemcpyDeviceToHost));
    *finalCount = result.slots; *peakSlots = result.peakSlots;
    CUDA_RETURN(cudaMemcpy(finalTerms, current.pointer, result.slots * 48 * sizeof(int), cudaMemcpyDeviceToHost));
    return 0;
}

API int dyadic_trace(const int* initial, int initialTerms, int capacity, int magnitude, int denominator, int steps, unsigned seed, unsigned walkOffset, int policy, DyadicOperation* operations, int* statuses, int* finalTerms, int* finalCount) {
    if (!validBounds(initialTerms, capacity, magnitude, denominator) || !validInitial(initial, initialTerms, magnitude, denominator) || policy < 0 || policy > 4 || (policy >= 3 && initialTerms > 64) || steps < 1 || steps > 8192 || !operations || !statuses || !finalTerms || !finalCount) return -1;
    DeviceBuffer<int> source, current, best, codes; DeviceBuffer<unsigned long long> hashes; DeviceBuffer<WalkState> state; DeviceBuffer<DyadicOperation> trace;
    DeviceBuffer<unsigned long long> history;
    if (policy == 4) CUDA_RETURN(history.resize(historySize));
    CUDA_RETURN(source.resize(initialTerms * 48)); CUDA_RETURN(current.resize((size_t)capacity * 48)); CUDA_RETURN(best.resize(initialTerms * 48)); CUDA_RETURN(hashes.resize((size_t)capacity * 3)); CUDA_RETURN(state.resize(1)); CUDA_RETURN(trace.resize(steps)); CUDA_RETURN(codes.resize(steps));
    CUDA_RETURN(cudaMemcpy(source.pointer, initial, initialTerms * 48 * sizeof(int), cudaMemcpyHostToDevice));
    initialize<<<1, 64>>>(source.pointer, initialTerms, current.pointer, hashes.pointer, best.pointer, state.pointer, capacity, seed, walkOffset, policy, history.pointer); CUDA_RETURN(cudaGetLastError());
    for (int begin = 0; begin < steps; begin += 64) {
        walkKernel<<<1, 64>>>(current.pointer, hashes.pointer, best.pointer, state.pointer, initialTerms, capacity, magnitude, denominator, min(64, steps - begin), begin == 0, trace.pointer + begin, codes.pointer + begin); CUDA_RETURN(cudaGetLastError());
    }
    WalkState result; CUDA_RETURN(cudaMemcpy(&result, state.pointer, sizeof(result), cudaMemcpyDeviceToHost)); *finalCount = result.slots;
    CUDA_RETURN(cudaMemcpy(finalTerms, current.pointer, result.slots * 48 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_RETURN(cudaMemcpy(operations, trace.pointer, steps * sizeof(DyadicOperation), cudaMemcpyDeviceToHost)); CUDA_RETURN(cudaMemcpy(statuses, codes.pointer, steps * sizeof(int), cudaMemcpyDeviceToHost));
    return 0;
}

API int dyadic_batch_v3(const int* initial, int initialTerms, int walks, int capacity, int magnitude, int denominator, int steps, unsigned seed, unsigned walkOffset, int policy, int reset, int audit, unsigned sample, int* selected, int* metadata, long long* summary, float* milliseconds) {
    if (!validBounds(initialTerms, capacity, magnitude, denominator) || !validInitial(initial, initialTerms, magnitude, denominator) || policy < 0 || policy > 4 || (policy >= 3 && initialTerms > 64) || walks < 1 || walks > 8192 || steps < 1 || steps > 8192 || !selected || !metadata || !summary || !milliseconds) return -1;
    static DeviceBuffer<int> source, current, best, output, selection;
    static DeviceBuffer<unsigned long long> hashes;
    static DeviceBuffer<unsigned long long> history;
    if (policy == 4) CUDA_RETURN(history.resize((size_t)walks * historySize));
    static DeviceBuffer<WalkState> states; static DeviceBuffer<long long> totals;
    static int previousWalks = 0, previousCapacity = 0, previousInitial = 0, previousMagnitude = 0, previousDenominator = 0, previousPolicy = 0;
    static unsigned previousOffset = 0;
    static cudaEvent_t start = nullptr, stop = nullptr;
    if (!reset && (walks != previousWalks || capacity != previousCapacity || initialTerms != previousInitial || magnitude != previousMagnitude || denominator != previousDenominator || policy != previousPolicy || walkOffset != previousOffset)) return -2;
    CUDA_RETURN(source.resize(initialTerms * 48)); CUDA_RETURN(current.resize((size_t)walks * capacity * 48)); CUDA_RETURN(best.resize((size_t)walks * initialTerms * 48));
    CUDA_RETURN(hashes.resize((size_t)walks * capacity * 3)); CUDA_RETURN(states.resize(walks)); CUDA_RETURN(output.resize((size_t)5 * capacity * 48)); CUDA_RETURN(selection.resize(20)); CUDA_RETURN(totals.resize(16));
    if (!start) { CUDA_RETURN(cudaEventCreate(&start)); CUDA_RETURN(cudaEventCreate(&stop)); }
    CUDA_RETURN(cudaEventRecord(start));
    if (reset) {
        CUDA_RETURN(cudaMemcpy(source.pointer, initial, initialTerms * 48 * sizeof(int), cudaMemcpyHostToDevice));
        initialize<<<walks, 64>>>(source.pointer, initialTerms, current.pointer, hashes.pointer, best.pointer, states.pointer, capacity, seed, walkOffset, policy, history.pointer); CUDA_RETURN(cudaGetLastError());
    }
    for (int begin = 0; begin < steps; begin += 64) {
        walkKernel<<<walks, 64>>>(current.pointer, hashes.pointer, best.pointer, states.pointer, initialTerms, capacity, magnitude, denominator, min(64, steps - begin), begin == 0, nullptr, nullptr); CUDA_RETURN(cudaGetLastError());
    }
    selectKernel<<<1, 128>>>(best.pointer, current.pointer, states.pointer, walks, initialTerms, capacity, sample, audit, output.pointer, selection.pointer, totals.pointer); CUDA_RETURN(cudaGetLastError());
    CUDA_RETURN(cudaEventRecord(stop)); CUDA_RETURN(cudaEventSynchronize(stop)); CUDA_RETURN(cudaEventElapsedTime(milliseconds, start, stop));
    CUDA_RETURN(cudaMemcpy(metadata, selection.pointer, 20 * sizeof(int), cudaMemcpyDeviceToHost)); CUDA_RETURN(cudaMemcpy(summary, totals.pointer, 16 * sizeof(long long), cudaMemcpyDeviceToHost));
    for (int slot = 0; slot < 5; slot++) if (metadata[slot * 4 + 1]) CUDA_RETURN(cudaMemcpy(selected + (size_t)slot * capacity * 48, output.pointer + (size_t)slot * capacity * 48, metadata[slot * 4 + 1] * 48 * sizeof(int), cudaMemcpyDeviceToHost));
    previousWalks = walks; previousCapacity = capacity; previousInitial = initialTerms; previousMagnitude = magnitude; previousDenominator = denominator; previousPolicy = policy; previousOffset = walkOffset;
    return 0;
}
