#include <cuda_runtime.h>
#include <cmath>

#define CHECK_CUDA(call) do { cudaError_t status = (call); if (status != cudaSuccess) return (int)status; } while (0)

namespace {
constexpr int threads = 256;
constexpr int maxRank = 50;
constexpr int stride = maxRank + 17;

template<typename Element> struct Buffer {
    Element* data = nullptr;
    cudaError_t allocate(size_t count) { return cudaMalloc(&data, count * sizeof(Element)); }
    ~Buffer() { cudaFree(data); }
};

__device__ int factorSign(int mask, int leg, int coordinate) {
    int rowBit = 4 * leg + coordinate / 4;
    int columnBit = 4 * ((leg + 1) % 3) + coordinate % 4;
    return (((mask >> rowBit) ^ (mask >> columnBit)) & 1) ? -1 : 1;
}

__device__ void project(double terms[][48], int rank, int mask, int leg) {
    int group = mask >> 12 ? 4 : 2;
    for (int index = threadIdx.x; index < ((rank + group - 1) / group) * 16; index += threads) {
        int row = index / 16 * group, coordinate = leg * 16 + index % 16;
        int first = factorSign(mask, leg, index % 16);
        int second = factorSign(mask >> 12, leg, index % 16);
        if (group == 4 && row + 3 < rank) {
            double value = .25 * (terms[row][coordinate] + first * terms[row + 1][coordinate]
                + second * terms[row + 2][coordinate] + first * second * terms[row + 3][coordinate]);
            terms[row][coordinate] = value;
            terms[row + 1][coordinate] = first * value;
            terms[row + 2][coordinate] = second * value;
            terms[row + 3][coordinate] = first * second * value;
        } else {
            if (row + 1 < rank) {
                double value = second < 0 ? 0 : .5 * (terms[row][coordinate] + first * terms[row + 1][coordinate]);
                terms[row][coordinate] = value;
                terms[row + 1][coordinate] = first * value;
            }
            if ((rank - row) % 2 && (first < 0 || second < 0)) terms[rank - 1][coordinate] = 0;
        }
    }
    __syncthreads();
}

__device__ double fraction(double value, int limit = 16) {
    double best = nearbyint(value);
    for (int denominator = 2; denominator <= limit; denominator++) {
        double candidate = nearbyint(value * denominator) / denominator;
        if (fabs(candidate - value) < fabs(best - value)) best = candidate;
    }
    return best;
}

__global__ void gradient(double* population, const int* masks, const int* policies, int rank) {
    if (!(policies[blockIdx.x] & 1)) return;
    __shared__ double terms[maxRank][48];
    __shared__ double gram[maxRank][maxRank];
    int lane = threadIdx.x;
    double* current = population + blockIdx.x * rank * 48;
    for (int index = lane; index < rank * 48; index += threads) terms[index / 48][index % 48] = current[index];
    __syncthreads();
    for (int leg = 0; leg < 3; leg++) {
        int next = (leg + 1) % 3 * 16, last = (leg + 2) % 3 * 16;
        for (int index = lane; index < rank * rank; index += threads) {
            int row = index / rank, column = index % rank;
            double first = 0, second = 0;
            for (int inner = 0; inner < 16; inner++) {
                first += terms[row][next + inner] * terms[column][next + inner];
                second += terms[row][last + inner] * terms[column][last + inner];
            }
            gram[row][column] = first * second;
        }
        __syncthreads();
        for (int index = lane; index < rank * 16; index += threads) {
            int row = index / 16, coordinate = index % 16;
            double derivative = 0;
            for (int column = 0; column < rank; column++)
                derivative += gram[row][column] * terms[column][leg * 16 + coordinate];
            for (int inner = 0; inner < 4; inner++)
                derivative -= terms[row][next + 4 * (coordinate % 4) + inner] * terms[row][last + 4 * inner + coordinate / 4];
            current[row * 48 + leg * 16 + coordinate] = terms[row][leg * 16 + coordinate]
                - .25 * derivative / (rank * gram[row][row] + 1e-10);
        }
        __syncthreads();
    }
    int mask = masks[blockIdx.x];
    if (mask) {
        for (int index = lane; index < rank * 48; index += threads) terms[index / 48][index % 48] = current[index];
        __syncthreads();
        for (int leg = 0; leg < 3; leg++) project(terms, rank, mask, leg);
        for (int index = lane; index < rank * 48; index += threads) current[index] = terms[index / 48][index % 48];
    }
}

__device__ void balanceProduct(double* term) {
    double peaks[3] = {};
    for (int leg = 0; leg < 3; leg++)
        for (int i = 0; i < 16; i++)
            peaks[leg] = fmax(peaks[leg], fabs(term[16 * leg + i]));
    double balanced = cbrt(peaks[0] * peaks[1] * peaks[2]);
    if (balanced > 0)
        for (int leg = 0; leg < 3; leg++)
            for (int i = 0; i < 16; i++)
                term[16 * leg + i] *= balanced / peaks[leg];
}

__global__ void optimize(double* population, const int* masks, const int* policies, int rank, int start, int end, int sweeps, double penalty, const int* orbit) {
    __shared__ double terms[maxRank][48];
    __shared__ double system[maxRank][stride];
    __shared__ double norms[maxRank];
    __shared__ double pressure;
    int lane = threadIdx.x;
    double* current = population + blockIdx.x * rank * 48;
    for (int index = lane; index < rank * 48; index += threads) terms[index / 48][index % 48] = current[index];
    __syncthreads();
    int mask = masks[blockIdx.x];
    int policy = policies[blockIdx.x];
    bool staged = (policy & 4096) && !(policy & 2048) && (policy & 4);
    if (staged && start == 0) {
        if (lane < rank) balanceProduct(terms[lane]);
        __syncthreads();
    }
    for (int sweep = start; sweep < end; sweep++) {
        // Experimental batches use equal Euclidean leg norms in all four arms.
        if (orbit) {
            if (lane < rank) {
                double* f = terms[lane];
                double q[3] = {};
                for (int j = 0; j < 48; ++j) q[j/16] += f[j]*f[j];
                double m = cbrt(q[0]*q[1]*q[2]);
                if (m > 0 && isfinite(m))
                    for (int j = 0; j < 48; ++j) f[j] *= sqrt(m / q[j/16]);
            }
            __syncthreads();
        }
        // Reweight the three least-squares solves using the product norms at sweep entry.
        if (policy & 32) {
            if (lane < rank) {
                double squared = 1;
                for (int leg = 0; leg < 3; leg++) {
                    double part = 0;
                    for (int i = 0; i < 16; i++) {
                        double value = terms[lane][16 * leg + i];
                        part += value * value;
                    }
                    squared *= part;
                }
                norms[lane] = sqrt(squared);
            }
            __syncthreads();
            if (lane == 0) {
                double total = 0;
                for (int term = 0; term < rank; term++) total += norms[term];
                double budget = 8. * (64 << ((policy >> 6) & 3));
                // Continuation at the saved norm sum, in units of 1/16 of the target norm.
                if (policy & 2048) budget = .5 * (policy >> 12);
                // Continue from the adjacent looser limit, then settle at the requested one.
                if (policy & 256) {
                    double t = fmin(1., (sweep + 1.) / (.75 * sweeps));
                    budget *= 2. - t * t * (3. - 2. * t);
                }
                double threshold = (policy & 1024) ? .999 : .96;
                pressure = .025 * fmin(1., fmax(0., total / budget - threshold));
            }
            __syncthreads();
        }
        double damping = sweep < sweeps / 2 ? .001 : sweep < sweeps * 7 / 8 ? .0001 : .000001;
        if (sweep == 0) damping = 1e-8;
        for (int leg = 0; leg < 3; leg++) {
            int next = (leg + 1) % 3 * 16, last = (leg + 2) % 3 * 16;
            for (int index = lane; index < rank * (rank + 16); index += threads) {
                int row = index / (rank + 16), column = index % (rank + 16);
                if (column < row) continue;
                if (column < rank) {
                    double first = 0, second = 0;
                    for (int coordinate = 0; coordinate < 16; coordinate++) {
                        first += terms[row][next + coordinate] * terms[column][next + coordinate];
                        second += terms[row][last + coordinate] * terms[column][last + coordinate];
                    }
                    system[row][column] = first * second;
                } else {
                    int coordinate = column - rank;
                    double value = 0;
                    for (int inner = 0; inner < 4; inner++)
                        value += terms[row][next + 4 * (coordinate % 4) + inner] * terms[row][last + 4 * inner + coordinate / 4];
                    system[row][column] = value;
                }
            }
            __syncthreads();
            if (lane < rank) {
                double diagonal = system[lane][lane];
                double weight = damping * diagonal + 1e-10;
                double regularizer = penalty + ((policy & 8) ? 1e-6 : 0.);
                if (policy & 32) regularizer += pressure / fmax(1., norms[lane]);
                else if ((policy & 16) && !(policy & 1024) && sweep < sweeps / 2) regularizer += 5e-7;
                if (policy & 2) {
                    double squared = 0;
                    for (int index = 0; index < 16; index++) {
                        double value = terms[lane][leg * 16 + index];
                        squared += value * value;
                    }
                    regularizer += fmin(.01, 1e-8 * fmax(0., diagonal * squared - 256.));
                }
                // Two norm-penalty pulses, then an unpenalised final quarter.
                if (orbit && (policy & 16384) && 4*sweep < 3*sweeps) {
                    double t = fmod(8.*sweep/(3.*sweeps), 1.);
                    double amplitude = t < .2 ? .001 + .045*t : .0125*(1.-t);
                    system[lane][lane] += amplitude;
                }
                system[lane][lane] += weight + regularizer * diagonal;
                for (int index = 0; index < 16; index++)
                    system[lane][rank + index] += weight * terms[lane][leg * 16 + index];
            }
            __syncthreads();
            if ((policy & 4) && sweep >= sweeps / (staged ? 4 : 2) && (sweep % 8 == 7 || sweep + 1 == sweeps)) {
                double progress = staged ? fmax(0., (4. * (sweep + 1) - sweeps) / (3. * sweeps))
                    : (2. * (sweep + 1) - sweeps) / sweeps;
                int limit = staged ? 16 >> min(3, int(progress * 4.)) : 16;
                double attraction = (staged ? .05 : .01) * progress * progress;
                for (int index = lane; index < rank * 16; index += threads) {
                    int row = index / 16, coordinate = index % 16;
                    double currentValue = terms[row][leg * 16 + coordinate];
                    double target = staged && (policy & 8192) ? nearbyint(currentValue * limit) / limit : fraction(currentValue, limit);
                    system[row][rank + coordinate] += attraction * system[row][row] * target;
                }
                __syncthreads();
                if (lane < rank) system[lane][lane] *= 1 + attraction;
                __syncthreads();
            }
            for (int pivot = 0; pivot < rank; pivot++) {
                if (lane > pivot && lane < rank + 16) system[pivot][lane] /= sqrt(system[pivot][pivot]);
                __syncthreads();
                int width = rank + 15 - pivot;
                for (int index = lane; index < (rank - pivot - 1) * width; index += threads) {
                    int row = pivot + 1 + index / width, column = pivot + 1 + index % width;
                    if (column >= row) system[row][column] -= system[pivot][row] * system[pivot][column];
                }
                __syncthreads();
            }
            for (int pivot = rank - 1; pivot >= 0; pivot--) {
                int coordinate = lane % 16;
                double solved = system[pivot][rank + coordinate] / sqrt(system[pivot][pivot]);
                if (lane < 16) terms[pivot][leg * 16 + coordinate] = solved;
                for (int row = lane / 16; row < pivot; row += threads / 16)
                    system[row][rank + coordinate] -= system[row][pivot] * solved;
                __syncthreads();
            }
            if ((policy & 16) && ((policy & 1024) || sweep >= sweeps / 2)) {
                if (lane < rank) {
                    double left = 0, right = 0;
                    for (int index = 0; index < 16; index++) {
                        left = fmax(left, fabs(terms[lane][next + index]));
                        right = fmax(right, fabs(terms[lane][last + index]));
                    }
                    if (left * right > 0) {
                        double limit = 63.999999 / (left * right);
                        for (int index = 0; index < 16; index++) {
                            double& value = terms[lane][16 * leg + index];
                            value = fmax(-limit, fmin(value, limit));
                        }
                    }
                }
                __syncthreads();
            }
            if (mask) project(terms, rank, mask, leg);
        }
        // Ramp from a strong projection to unrestricted ALS over 3/4 of
        // the solve. The high policy bits also encode ordinary norm limits.
        bool releasing = orbit && (policy & 65536) && !(policy & 2048);
        double tRelease = fmin(1., (sweep + 1.) / (.75 * sweeps));
        double freePart = releasing ? tRelease*tRelease*(3.-2.*tRelease) : 0.;
        // Signed involution on the flattened coordinates. Only the lower
        // endpoint writes, including the case of a negative fixed coordinate.
        if (orbit && (policy & 32768) && freePart < 1.) {
            for (int i = lane; i < 48*rank; i += threads) {
                int code = orbit[i], j = abs(code)-1;
                if (j < i) continue;
                double& a = terms[i/48][i%48];
                double& b = terms[j/48][j%48];
                double mean = .5*(a + (code < 0 ? -b : b));
                double x = a, y = b;
                a = mean + freePart*(x-mean);
                if (j != i) {
                    double target = code < 0 ? -mean : mean;
                    b = target + freePart*(y-target);
                }
            }
            __syncthreads();
        }
        // Cyclic trace symmetry. Each thread owns all three rotated copies of one entry.
        if ((policy & 512) && freePart < 1.) {
            // ALS permits arbitrary reciprocal rescaling. Align the three scales before
            // averaging, otherwise a large factor can amplify all three rotated legs.
            if (lane < rank) balanceProduct(terms[lane]);
            __syncthreads();
            int full = rank - rank % 3;
            for (int i = lane; i < full * 16; i += threads) {
                int term = (i / 48) * 3, leg = (i / 16) % 3, k = i % 16;
                double& a = terms[term][16 * leg + k];
                double& b = terms[term + 1][16 * ((leg + 2) % 3) + k];
                double& c = terms[term + 2][16 * ((leg + 1) % 3) + k];
                double mean = (a + b + c) / 3.;
                a = mean + freePart*(a-mean);
                b = mean + freePart*(b-mean);
                c = mean + freePart*(c-mean);
            }
            if (lane < (rank - full) * 16) {
                int term = full + lane / 16, k = lane % 16;
                double mean = (terms[term][k] + terms[term][16+k] + terms[term][32+k]) / 3.;
                for (int leg=0; leg<3; leg++) {
                    double& x = terms[term][16*leg+k];
                    x = mean + freePart*(x-mean);
                }
            }
            __syncthreads();
        }
    }
    if ((policy & 16) && end == sweeps) {
        if (lane < rank) balanceProduct(terms[lane]);
        __syncthreads();
    }
    for (int index = lane; index < rank * 48; index += threads) current[index] = terms[index / 48][index % 48];
}

__global__ void score(const double* population, int rank, int sweep, double* best, double* losses, int* steps, double* endpoint = nullptr) {
    __shared__ double terms[maxRank][48];
    __shared__ double sums[threads];
    __shared__ int save;
    int lane = threadIdx.x;
    int offset = blockIdx.x * rank * 48;
    for (int index = lane; index < rank * 48; index += threads) terms[index / 48][index % 48] = population[offset + index];
    __syncthreads();
    double loss = 0;
    for (int index = lane; index < 4096; index += threads) {
        int left = index / 256, right = index / 16 % 16, output = index % 16;
        double error = (left % 4 == right / 4 && right % 4 == output / 4 && output % 4 == left / 4) ? -1 : 0;
        for (int term = 0; term < rank; term++)
            error += terms[term][left] * terms[term][16 + right] * terms[term][32 + output];
        loss += error * error;
    }
    sums[lane] = loss;
    __syncthreads();
    for (int width = threads / 2; width > 0; width /= 2) {
        if (lane < width) sums[lane] += sums[lane + width];
        __syncthreads();
    }
    if (!lane) {
        if (endpoint) endpoint[blockIdx.x] = sums[0];
        save = sweep == 0 || sums[0] < losses[blockIdx.x];
        if (save) {
            losses[blockIdx.x] = sums[0];
            steps[blockIdx.x] = sweep;
        }
    }
    __syncthreads();
    if (save)
        for (int index = lane; index < rank * 48; index += threads) best[offset + index] = terms[index / 48][index % 48];
}
}

struct TimerEvent {
    cudaEvent_t handle = nullptr;
    ~TimerEvent() { if (handle) cudaEventDestroy(handle); }
};

#include "rank_jacobian.cuh"
#include "rank_repair.cuh"
#include "rank_groups.cuh"
#include "rank_exterior.cuh"
#include "rank_blocks.cuh"

extern "C" __declspec(dllexport) int rank_orbit(double* factors, const int* masks, const int* policies, int rank, int count,
    int sweeps, int cycles, double penalty, double* losses, int* steps, float* milliseconds, double* endpoint, double* endpointLoss, const int* orbit) {
    if (!factors || !masks || !policies || !milliseconds || !losses || !steps || rank < 34 || rank > maxRank ||
        count < 1 || count > 8192 || sweeps < 0 || sweeps > 4096 || !(penalty >= 0 && penalty <= 1)) return -1;
    if (cycles < 1 || cycles > 32 || sweeps * cycles > 8192 || (endpoint == nullptr) != (endpointLoss == nullptr)
        || (endpoint && sweeps == 0)) return -1;
    Buffer<double> population, best, scores, last;
    Buffer<int> symmetry, selected, rules, action;
    if (orbit) {
        for (int i = 0; i < rank*48; ++i) {
            int c = orbit[i];
            if (!c || c < -rank*48 || c > rank*48 ||
                orbit[abs(c)-1] != (c < 0 ? -1 : 1)*(i+1)) return -2;
        }
        CHECK_CUDA(action.allocate(rank*48));
        CHECK_CUDA(cudaMemcpy(action.data, orbit, rank*48*sizeof(int), cudaMemcpyHostToDevice));
    }
    TimerEvent begin, finish;
    CHECK_CUDA(cudaEventCreate(&begin.handle));
    CHECK_CUDA(cudaEventCreate(&finish.handle));
    size_t size = (size_t)count * rank * 48;
    CHECK_CUDA(population.allocate(size));
    CHECK_CUDA(best.allocate(size));
    CHECK_CUDA(scores.allocate(count));
    if (endpoint) CHECK_CUDA(last.allocate(count));
    CHECK_CUDA(symmetry.allocate(count));
    CHECK_CUDA(selected.allocate(count));
    CHECK_CUDA(rules.allocate(count));
    CHECK_CUDA(cudaMemcpy(rules.data, policies, count * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(population.data, factors, size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(symmetry.data, masks, count * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaEventRecord(begin.handle));
    score<<<count, threads>>>(population.data, rank, 0, best.data, scores.data, selected.data);
    CHECK_CUDA(cudaGetLastError());
    if (sweeps == 0) {
        gradient<<<count, threads>>>(population.data, symmetry.data, rules.data, rank);
        CHECK_CUDA(cudaGetLastError());
        score<<<count, threads>>>(population.data, rank, 1, best.data, scores.data, selected.data);
        CHECK_CUDA(cudaGetLastError());
    }
    for (int cycle = 0; cycle < cycles; cycle++)
    for (int start = 0; start < sweeps; start += 8) {
        int end = min(start + 8, sweeps);
        gradient<<<count, threads>>>(population.data, symmetry.data, rules.data, rank);
        CHECK_CUDA(cudaGetLastError());
        optimize<<<count, threads>>>(population.data, symmetry.data, rules.data, rank, start, end, sweeps, penalty, orbit ? action.data : nullptr);
        CHECK_CUDA(cudaGetLastError());
        if (end % 32 == 0 || end == sweeps) {
            score<<<count, threads>>>(population.data, rank, cycle * sweeps + end, best.data, scores.data, selected.data,
                cycle + 1 == cycles && end == sweeps ? last.data : nullptr);
            CHECK_CUDA(cudaGetLastError());
        }
    }
    CHECK_CUDA(cudaEventRecord(finish.handle));
    CHECK_CUDA(cudaEventSynchronize(finish.handle));
    CHECK_CUDA(cudaEventElapsedTime(milliseconds, begin.handle, finish.handle));
    CHECK_CUDA(cudaMemcpy(factors, best.data, size * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(losses, scores.data, count * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(steps, selected.data, count * sizeof(int), cudaMemcpyDeviceToHost));
    if (endpoint) {
        CHECK_CUDA(cudaMemcpy(endpoint, population.data, size * sizeof(double), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(endpointLoss, last.data, count * sizeof(double), cudaMemcpyDeviceToHost));
    }
    return 0;
}

extern "C" __declspec(dllexport) int rank_refine(double* factors, const int* masks, const int* policies, int rank, int count,
    int sweeps, int cycles, double penalty, double* losses, int* steps, float* milliseconds, double* endpoint, double* endpointLoss) {
    return rank_orbit(factors, masks, policies, rank, count, sweeps, cycles, penalty, losses, steps,
        milliseconds, endpoint, endpointLoss, nullptr);
}
