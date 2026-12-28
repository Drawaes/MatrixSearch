#include "export.h"
// Independent restarts of finite-field linear mode subproblems. One warp owns one
// restart fibre and synchronizes inside the warp only. Persistent thread-local device
// and pinned host buffers avoid per-call WDDM cudaMalloc/cudaFree stalls and batch
// multiple systems.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {
using byte = unsigned char;

__device__ unsigned draw(unsigned &x){
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

// Shared scratch per warp: pivot bookkeeping, the residual, the point, the minor and
// the residue table reduce[x] = x mod P for 0 <= x < P*P+P. The minor keeps one padded
// byte row per sampled equation.
constexpr int MinorWidth=47, MinorStride=52, MinorBytes=MinorWidth*MinorStride;
template<int P> __host__ __device__ constexpr int HeaderBytes(){
    return (int(sizeof(int))*(2*MinorWidth+2*P)+15)&~15;
}
template<int P> __host__ __device__ constexpr int WarpBytes(int rows,int cols){
    return (HeaderBytes<P>()+P*P+P+rows+cols+MinorBytes+15)&~15;
}

// Odd restarts solve a randomized minor before voting. All 16 fibres
// share its row order and active columns. Wider orbit systems cycle through
// blocks of 47 variables. Dependent columns stay at zero. A minor can be
// inconsistent, so always score the resulting point on ALL equations.
template<int P>
__device__ void minorSolve(const int *offset,const int *terms,byte *error,byte *point,byte *a,
                           int *row,int *pivot,const int *inv,const byte *reduce,int rows,int cols,unsigned seed,bool prioritizeResidual){
    int lane=threadIdx.x&31, n=min(rows,MinorWidth), k=min(cols,MinorWidth);
    int start=draw(seed)%cols;
    int filled=0;
    if(prioritizeResidual && rows>=1024){
        // On sparse 4,096-row joint systems, 47 uniformly sampled rows miss all nonzero
        // residuals >90% of the time at <=8 errors. Gather up to 32 nonzero residual rows
        // first across permuted 32-row chunks, then guard with active-column zero rows.
        unsigned cSeed=draw(seed);
        int nChunks=(rows+31)>>5;
        int cStart=int(cSeed%unsigned(nChunks));
        int cStep=int(((cSeed>>8)&63u)<<1)|1;
        int lShift=int((cSeed>>16)&31u);
        for(int c=0;c<nChunks && filled<min(n,32);c++){
            int chunk=(cStart+c*cStep)%nChunks;
            int r=(chunk<<5)+lane;
            unsigned mask=__ballot_sync(0xffffffffu,r<rows && error[r]!=0);
            if(!mask)continue;
            if(!lane){
                for(int b=0;b<32 && filled<min(n,32);b++){
                    int bit=(lShift+b)&31;
                    if(mask&(1u<<bit))row[filled++]=(chunk<<5)+bit;
                }
            }
            filled=__shfl_sync(0xffffffffu,filled,0);
        }
        if(!lane && filled>0 && filled<n && k>0){
            int guardLimit=min(n,filled+24);
            for(int tries=0;tries<48 && filled<guardLimit;tries++){
                int col=(start+int(draw(seed)%unsigned(k)))%cols;
                int base=offset[col], end=offset[col+1];
                if(end<=base)continue;
                int cand=terms[base+int(draw(seed)%unsigned(end-base))]>>8;
                bool seen=false;
                for(int j=0;j<filled;j++)if(row[j]==cand){seen=true;break;}
                if(!seen)row[filled++]=cand;
            }
        }
        filled=__shfl_sync(0xffffffffu,filled,0);
    }
    if(!lane){
        // Floyd sampling without replacement for any remaining rows (or all rows on control restarts).
        for(int i=filled;i<n;i++){
            int last=rows-n+i, pick=draw(seed)%(last+1);
            for(int j=0;j<i;j++)if(row[j]==pick){pick=last;break;}
            if(filled>0){
                bool clash=false;
                for(int j=0;j<i;j++)if(row[j]==pick){clash=true;break;}
                if(clash){
                    for(int scan=0;scan<rows;scan++){
                        int alt=(pick+scan)%rows;
                        bool ok=true;
                        for(int j=0;j<i;j++)if(row[j]==alt){ok=false;break;}
                        if(ok){pick=alt;break;}
                    }
                }
            }
            row[i]=pick;
        }
    }
    __syncwarp();
    for(int i=lane;i<n;i+=32)a[i*MinorStride+k]=error[row[i]];
    // One lane gathers a column of the minor from its CSC entries.
    for(int j=lane;j<k;j+=32){
        int col=(start+j)%cols, base=offset[col], end=offset[col+1];
        for(int i=0;i<n;i++){
            int target=row[i], lo=base, hi=end;
            while(lo<hi){
                int mid=(lo+hi)/2;
                if((terms[mid]>>8)<target)lo=mid+1;else hi=mid;
            }
            a[i*MinorStride+j]=lo<end && (terms[lo]>>8)==target?(terms[lo]>>4)&15:0;
        }
    }
    __syncwarp();
    int r=0;
    for(int j=0;j<k && r<n;j++){
        // The first row at or below r with a nonzero entry in column j is the pivot.
        int low=__ballot_sync(0xffffffffu,lane>=r && lane<n && a[lane*MinorStride+j]),
            high=n>32?__ballot_sync(0xffffffffu,lane+32>=r && lane+32<n && a[(lane+32)*MinorStride+j]):0;
        int h=low?__ffs(low)-1:high?__ffs(high)+31:n;
        // Scale the pivot row by the inverse of its pivot entry.
        int scale=h<n?inv[a[h*MinorStride+j]]:0;
        if(h<n)for(int c=j+lane;c<=k;c+=32){
            int v=a[h*MinorStride+c];
            a[h*MinorStride+c]=a[r*MinorStride+c];
            a[r*MinorStride+c]=reduce[v*scale];
        }
        __syncwarp();
        if(h<n){
            if(!lane)pivot[r]=j;
            for(int i=lane;i<n;i+=32){
                byte *ai=a+i*MinorStride, *ar=a+r*MinorStride;
                int entry=ai[j];
                // A zero entry leaves the row unchanged.
                if(i!=r && entry){
                    int mult=P-entry;
                    for(int c=j;c<=k;c++)ai[c]=reduce[ai[c]+mult*ar[c]];
                }
            }
        }
        __syncwarp();
        if(h<n)r++;
    }
    for(int i=lane;i<r;i+=32)point[(start+pivot[i])%cols]=a[i*MinorStride+k];
    __syncwarp();
    // CSC columns can overlap. Complete one before starting the next.
    for(int i=0;i<r;i++){
        int col=(start+pivot[i])%cols, step=point[col];
        if(step)for(int t=offset[col]+lane;t<offset[col+1];t+=32){
            int h=terms[t];
            error[h>>8]=reduce[error[h>>8]+P*P-step*((h>>4)&15)];
        }
        __syncwarp();
    }
}

template<int P>
__global__ void __launch_bounds__(64) votes(int count,const int *offset,const int *terms,const byte *rhs,
                      int rows,int cols,int sides,int passes,unsigned seed,
                      byte *delta,int *scores,int first){
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    const int id=first+blockIdx.x*(blockDim.x>>5)+warp;
    if(id-first>=count)return;
    extern __shared__ __align__(16) unsigned char shared[];
    unsigned char *scratch=shared+warp*WarpBytes<P>(rows,cols);
    int *row=(int*)scratch, *pivot=row+MinorWidth, *hist=pivot+MinorWidth, *inv=hist+P;
    byte *error=scratch+HeaderBytes<P>(), *point=error+rows, *a=point+cols, *reduce=a+MinorBytes;
    unsigned rng=seed ^ (0x9e3779b9u*(1+id));
    draw(rng);
    // Restarts range from complete sweeps to sparse edits. Each restart
    // shares its order and frozen fraction across the 16 untied fibres.
    unsigned order=seed ^ (0x85ebca6bu*(1+id/sides));
    int start=draw(order)%cols, reverse=draw(order)&1, freeze=(id/sides)%8;
    for(int j=lane;j<rows;j+=32)error[j]=rhs[(id%sides)*rows+j];
    for(int j=lane;j<cols;j+=32)point[j]=0;
    if(lane<P)hist[lane]=0;
    for(int x=lane;x<P*P+P;x+=32)reduce[x]=x%P;
    for(int x=1+lane;x<P;x+=32){
        int inverse=1;
        while(inverse*x%P!=1)inverse++;
        inv[x]=inverse;
    }
    __syncwarp();
    bool solve=(id/sides)&1;
    bool prioritizeResidual=sides==1 && rows>=1024 && ((id/sides)&6)!=0;
    if(solve)minorSolve<P>(offset,terms,error,point,a,row,pivot,inv,reduce,rows,cols,order,prioritizeResidual);
    // Generate coordinated edits on device for tied or mixed-mode
    // windows. Keep an unperturbed control and score the full tensor.
    if(sides==1 && cols>=192 && id%8==4){
        for(int t=0;t<4;t++){
            int j=(start+t*16)%cols, step=1+draw(order)%(P-1);
            if(!lane)point[j]=(point[j]+step)%P;
            for(int i=offset[j]+lane;i<offset[j+1];i+=32){
                int h=terms[i];
                error[h>>8]=reduce[error[h>>8]+P*P-step*((h>>4)&15)];
            }
            __syncwarp();
        }
    }
    for(int pass=0;pass<passes;pass++){
        for(int k=0;k<cols;k++){
            int j=(start+(reverse?cols-k:k))%cols;
            if(int(draw(order)&7)<freeze)continue;
            int from=offset[j], to=offset[j+1];
            bool perturb=!solve && !pass && !k && (id/sides)%3==2;
            // Without terms every vote is zero and the point stays unchanged.
            if(from==to && !perturb)continue;
            // Each step leaves a zeroed histogram for the next column.
            for(int i=from+lane;i<to;i+=32){
                int h=terms[i];
                atomicAdd(hist+reduce[error[h>>8]*(h&15)],1);
            }
            __syncwarp();
            // The packed count elects the lowest residue among the most frequent ones.
            int packed=__reduce_max_sync(0xffffffffu,lane<P?hist[lane]*32+(31-lane):0);
            int step=31-packed%32;
            if(lane<P)hist[lane]=0;
            // A fraction of first passes perturb one coordinate to
            // cross a plateau. Later passes only take strict gains.
            if(perturb&&!lane)step=1+draw(rng)%(P-1);
            step=__shfl_sync(0xffffffffu,step,0);
            if(!lane)point[j]=(point[j]+step)%P;
            if(step)for(int i=from+lane;i<to;i+=32){
                int h=terms[i];
                error[h>>8]=reduce[error[h>>8]+P*P-step*((h>>4)&15)];
            }
            __syncwarp();
        }
        reverse^=1;
    }
    for(int j=lane;j<cols;j+=32)delta[id*cols+j]=point[j];
    int failed=0;
    for(int j=lane;j<rows;j+=32)failed+=error[j]!=0;
    failed=__reduce_add_sync(0xffffffffu,failed);
    if(!lane)scores[id]=failed;
}

struct alignas(16) SideMeta {
    int side;
    int sides;
    int rows;
    int cols;
    int trials;
    int keep;
    int rawScoreOff;
    int topScoreOff;
    size_t rawDeltaOff;
    size_t topDeltaOff;
};

// Select up to `keep` byte-distinct delta proposals per (system, side) in ascending
// (score, trial) order so host callers download only distinct low-error finalists.
__global__ void __launch_bounds__(256) compact_top_distinct_batch(
        const SideMeta *meta,const int *rawScores,const byte *rawDelta,
        int *topScores,byte *topDelta,int *topCounts){
    const SideMeta m = meta[blockIdx.x];
    const int tid = threadIdx.x;
    const int side = m.side, sides = m.sides, rows = m.rows, cols = m.cols;
    const int trials = m.trials, keep = m.keep;
    const int *scores = rawScores + m.rawScoreOff;
    const byte *deltas = rawDelta + m.rawDeltaOff;

    __shared__ int hist[4097];
    __shared__ uint64_t keptHash[256];
    __shared__ int keptTr[256];
    __shared__ int keptScore[256];
    __shared__ int batchTr[256];
    __shared__ uint64_t batchHash[256];
    __shared__ int totalKept;

    for(int r=tid;r<=rows;r+=256)hist[r]=0;
    if(tid==0)totalKept=0;
    __syncthreads();
    for(int tr=tid;tr<trials;tr+=256)
        atomicAdd(&hist[scores[tr*sides+side]],1);
    __syncthreads();

    for(int sc=0;sc<=rows && totalKept<keep;sc++){
        int bucketTotal=hist[sc];
        if(bucketTotal==0)continue;
        int seen=0;
        for(int base=0;base<trials && seen<bucketTotal && totalKept<keep;base+=256){
            int tr=base+tid;
            bool rawMatch=tr<trials && scores[tr*sides+side]==sc;
            int inChunk=__syncthreads_count(rawMatch);
            if(inChunk==0)continue;
            seen+=inChunk;
            bool match=rawMatch;
            uint64_t h=14695981039346656037ULL;
            const byte *myDelta=nullptr;
            if(match){
                myDelta=deltas+size_t(tr*sides+side)*size_t(cols);
                for(int c=0;c<cols;c++){
                    h^=uint64_t(myDelta[c]);
                    h*=1099511628211ULL;
                }
                int curKept=totalKept;
                for(int q=0;q<curKept;q++){
                    if(keptHash[q]==h){
                        const byte *other=deltas+size_t(keptTr[q]*sides+side)*size_t(cols);
                        bool eq=true;
                        for(int c=0;c<cols;c++)if(myDelta[c]!=other[c]){eq=false;break;}
                        if(eq){match=false;break;}
                    }
                }
            }
            batchTr[tid]=match?tr:-1;
            batchHash[tid]=h;
            int survive=__syncthreads_count(match);
            if(survive==0)continue;
            if(match && survive>1){
                for(int prev=0;prev<tid;prev++){
                    int ptr=batchTr[prev];
                    if(ptr>=0 && batchHash[prev]==h){
                        const byte *other=deltas+size_t(ptr*sides+side)*size_t(cols);
                        bool eq=true;
                        for(int c=0;c<cols;c++)if(myDelta[c]!=other[c]){eq=false;break;}
                        if(eq){match=false;break;}
                    }
                }
            }
            __syncthreads();
            if(!match)batchTr[tid]=-1;
            __syncthreads();
            if(tid==0){
                int k=totalKept;
                for(int t=0;t<256 && k<keep;t++){
                    int ptr=batchTr[t];
                    if(ptr>=0){
                        keptTr[k]=ptr;
                        keptScore[k]=sc;
                        keptHash[k]=batchHash[t];
                        k++;
                    }
                }
                totalKept=k;
            }
            __syncthreads();
        }
    }

    int kept=totalKept;
    if(tid==0)topCounts[blockIdx.x]=kept;
    int *dstScores=topScores+m.topScoreOff;
    for(int q=tid;q<keep;q+=256)
        dstScores[q]=q<kept?keptScore[q]:rows+1;
    byte *dstDelta=topDelta+m.topDeltaOff;
    int copyBytes=kept*cols;
    for(int idx=tid;idx<copyBytes;idx+=256){
        int q=idx/cols, c=idx%cols;
        int srcId=keptTr[q]*sides+side;
        dstDelta[idx]=deltas[size_t(srcId)*size_t(cols)+size_t(c)];
    }
}

#define TRY(x) do{auto rc=(x); if(rc!=cudaSuccess)return int(rc);}while(0)

// Grow-only thread-local buffers. Avoid calling CUDA teardown APIs during
// Windows DLL_PROCESS_DETACH when the driver may already be unloading.
struct PersistentWorkspace {
    byte *d_mem=nullptr;
    size_t d_cap=0;
    byte *h_pin=nullptr;
    size_t h_cap=0;
    cudaEvent_t start=nullptr, stop=nullptr;

    int ensure(size_t devBytes, size_t hostBytes, bool needEvents){
        if(devBytes > d_cap){
            size_t next = devBytes < (16ULL<<20) ? (16ULL<<20) : devBytes + (devBytes>>2);
            if(d_mem){ cudaFree(d_mem); d_mem=nullptr; d_cap=0; }
            TRY(cudaMalloc(&d_mem, next));
            d_cap = next;
        }
        if(hostBytes > h_cap){
            size_t next = hostBytes < (16ULL<<20) ? (16ULL<<20) : hostBytes + (hostBytes>>2);
            if(h_pin){ cudaFreeHost(h_pin); h_pin=nullptr; h_cap=0; }
            TRY(cudaMallocHost(&h_pin, next));
            h_cap = next;
        }
        if(needEvents && !start){
            TRY(cudaEventCreate(&start));
            TRY(cudaEventCreate(&stop));
        }
        return 0;
    }
};

thread_local PersistentWorkspace tlsWorkspace;

int validate_batch(
        int count,const int *primes,const int *rowsArr,const int *colsArr,
        const int *sidesArr,const int *trialsArr,const int *passesArr,const int *keepArr,
        const unsigned *seeds,const int *allOffsets,const int *allTerms,const byte *allRhs,
        size_t &totalOffInts,size_t &totalTermInts,size_t &totalRhsBytes,
        size_t &totalScoreInts,size_t &totalDeltaBytes,
        size_t &totalSides,size_t &topScoreInts,size_t &topDeltaBytes){
    if(count<1 || count>64 || !primes || !rowsArr || !colsArr || !sidesArr ||
       !trialsArr || !passesArr || !seeds || !allOffsets || !allTerms || !allRhs)return -1;
    totalOffInts=0; totalTermInts=0; totalRhsBytes=0;
    totalScoreInts=0; totalDeltaBytes=0;
    totalSides=0; topScoreInts=0; topDeltaBytes=0;
    for(int s=0;s<count;s++){
        int prime=primes[s], rows=rowsArr[s], cols=colsArr[s], sides=sidesArr[s];
        int trials=trialsArr[s], passes=passesArr[s];
        if(rows<1 || rows>4096 || cols<1 || cols>384 || sides<1 || sides>16 ||
           trials<1 || trials>131072 || passes<1 || passes>16 ||
           (prime!=7 && prime!=11 && prime!=13))return -1;
        if(keepArr && (keepArr[s]<1 || keepArr[s]>256))return -1;
        const int *offset=allOffsets+totalOffInts;
        const int *terms=allTerms+totalTermInts;
        const byte *rhs=allRhs+totalRhsBytes;
        if(offset[0]!=0)return -1;
        for(int i=0;i<cols;i++){
            if(offset[i+1]<offset[i] || offset[i+1]-offset[i]>rows)return -1;
            int last=-1;
            for(int k=offset[i];k<offset[i+1];k++){
                int h=terms[k], lo=h&15, hi=(h>>4)&15;
                if((h>>8)<=last || (h>>8)>=rows || lo>=prime || hi>=prime || lo*hi%prime!=1)return -1;
                last=h>>8;
            }
        }
        size_t rhsLen = size_t(rows)*size_t(sides);
        for(size_t i=0;i<rhsLen;i++)if(rhs[i]>=prime)return -1;
        totalOffInts += size_t(cols)+1;
        totalTermInts += size_t(offset[cols]);
        totalRhsBytes += rhsLen;
        size_t blocks = size_t(trials)*size_t(sides);
        totalScoreInts += blocks;
        totalDeltaBytes += blocks*size_t(cols);
        totalSides += size_t(sides);
        if(keepArr){
            size_t kSlots = size_t(sides)*size_t(keepArr[s]);
            topScoreInts += kSlots;
            topDeltaBytes += kSlots*size_t(cols);
        }
    }
    return 0;
}

int launch_votes_batch(
        int count,const int *primes,const int *rowsArr,const int *colsArr,
        const int *sidesArr,const int *trialsArr,const int *passesArr,const unsigned *seeds,
        const int *allOffsets,const int *d_offBase,const int *d_termBase,const byte *d_rhsBase,
        int *d_scoreBase,byte *d_deltaBase){
    size_t offCur=0, termCur=0, rhsCur=0, scoreCur=0, deltaCur=0;
    for(int s=0;s<count;s++){
        int prime=primes[s], rows=rowsArr[s], cols=colsArr[s], sides=sidesArr[s];
        int trials=trialsArr[s], passes=passesArr[s];
        unsigned seed=seeds[s];
        const int *off = d_offBase + offCur;
        const int *nz = d_termBase + termCur;
        const byte *b = d_rhsBase + rhsCur;
        int *result = d_scoreBase + scoreCur;
        byte *x = d_deltaBase + deltaCur;
        int nnz = allOffsets[offCur + cols];
        int blocks = trials * sides;
        for(int i=0;i<blocks;i+=32768){
            int n=blocks-i<32768?blocks-i:32768;
            // Keep two warps per block whenever n > 1; votes exits any trailing warp cleanly.
            int warps=n>1?2:1;
            #define RUN(P) case P: votes<P><<<(n+warps-1)/warps,32*warps,size_t(warps)*WarpBytes<P>(rows,cols)>>>(n,off,nz,b,rows,cols,sides,passes,seed,x,result,i);break
            switch(prime){RUN(7);RUN(11);RUN(13);}
            #undef RUN
            TRY(cudaGetLastError());
        }
        offCur += size_t(cols)+1;
        termCur += size_t(nnz);
        rhsCur += size_t(rows)*size_t(sides);
        scoreCur += size_t(blocks);
        deltaCur += size_t(blocks)*size_t(cols);
    }
    return 0;
}
}

extern "C" EXPORT int field_modes_batch(
        int count,const int *primes,const int *rowsArr,const int *colsArr,
        const int *sidesArr,const int *trialsArr,const int *passesArr,const unsigned *seeds,
        const int *allOffsets,const int *allTerms,const byte *allRhs,
        byte *allDelta,int *allScores,float *ms){
    if(!allDelta || !allScores)return -1;
    size_t totalOffInts, totalTermInts, totalRhsBytes, totalScoreInts, totalDeltaBytes;
    size_t totalSides, topScoreInts, topDeltaBytes;
    if(validate_batch(count,primes,rowsArr,colsArr,sidesArr,trialsArr,passesArr,nullptr,
            seeds,allOffsets,allTerms,allRhs,totalOffInts,totalTermInts,totalRhsBytes,
            totalScoreInts,totalDeltaBytes,totalSides,topScoreInts,topDeltaBytes)!=0)
        return -1;

    size_t offBytes = totalOffInts*sizeof(int);
    size_t termBytes = totalTermInts*sizeof(int);
    size_t uploadBytes = offBytes + termBytes + totalRhsBytes;
    size_t alignedUpload = (uploadBytes + 15ULL) & ~15ULL;
    size_t scoreBytes = totalScoreInts*sizeof(int);
    size_t downloadBytes = scoreBytes + totalDeltaBytes;
    size_t totalDevBytes = alignedUpload + downloadBytes;
    size_t stageBytes = uploadBytes > downloadBytes ? uploadBytes : downloadBytes;

    int rc = tlsWorkspace.ensure(totalDevBytes, stageBytes, ms!=nullptr);
    if(rc!=0)return rc;

    std::memcpy(tlsWorkspace.h_pin, allOffsets, offBytes);
    if(termBytes)std::memcpy(tlsWorkspace.h_pin + offBytes, allTerms, termBytes);
    std::memcpy(tlsWorkspace.h_pin + offBytes + termBytes, allRhs, totalRhsBytes);
    TRY(cudaMemcpy(tlsWorkspace.d_mem, tlsWorkspace.h_pin, uploadBytes, cudaMemcpyHostToDevice));

    if(ms)TRY(cudaEventRecord(tlsWorkspace.start));

    auto d_offBase = reinterpret_cast<const int*>(tlsWorkspace.d_mem);
    auto d_termBase = reinterpret_cast<const int*>(tlsWorkspace.d_mem + offBytes);
    auto d_rhsBase = tlsWorkspace.d_mem + offBytes + termBytes;
    auto d_scoreBase = reinterpret_cast<int*>(tlsWorkspace.d_mem + alignedUpload);
    auto d_deltaBase = tlsWorkspace.d_mem + alignedUpload + scoreBytes;

    rc = launch_votes_batch(count,primes,rowsArr,colsArr,sidesArr,trialsArr,passesArr,seeds,
        allOffsets,d_offBase,d_termBase,d_rhsBase,d_scoreBase,d_deltaBase);
    if(rc!=0)return rc;

    if(ms){
        TRY(cudaEventRecord(tlsWorkspace.stop));
        TRY(cudaEventSynchronize(tlsWorkspace.stop));
        TRY(cudaEventElapsedTime(ms, tlsWorkspace.start, tlsWorkspace.stop));
    }
    TRY(cudaMemcpy(tlsWorkspace.h_pin, tlsWorkspace.d_mem + alignedUpload, downloadBytes, cudaMemcpyDeviceToHost));
    std::memcpy(allScores, tlsWorkspace.h_pin, scoreBytes);
    std::memcpy(allDelta, tlsWorkspace.h_pin + scoreBytes, totalDeltaBytes);
    return 0;
}

extern "C" EXPORT int field_modes_top(
        int count,const int *primes,const int *rowsArr,const int *colsArr,
        const int *sidesArr,const int *trialsArr,const int *passesArr,
        const int *keepArr,const unsigned *seeds,
        const int *allOffsets,const int *allTerms,const byte *allRhs,
        byte *outDelta,int *outScores,int *outCounts,float *ms){
    if(!keepArr || !outDelta || !outScores || !outCounts)return -1;
    size_t totalOffInts, totalTermInts, totalRhsBytes, totalScoreInts, totalDeltaBytes;
    size_t totalSides, topScoreInts, topDeltaBytes;
    if(validate_batch(count,primes,rowsArr,colsArr,sidesArr,trialsArr,passesArr,keepArr,
            seeds,allOffsets,allTerms,allRhs,totalOffInts,totalTermInts,totalRhsBytes,
            totalScoreInts,totalDeltaBytes,totalSides,topScoreInts,topDeltaBytes)!=0)
        return -1;

    size_t metaBytes = totalSides*sizeof(SideMeta);
    size_t offBytes = totalOffInts*sizeof(int);
    size_t termBytes = totalTermInts*sizeof(int);
    size_t uploadBytes = metaBytes + offBytes + termBytes + totalRhsBytes;
    size_t alignedUpload = (uploadBytes + 15ULL) & ~15ULL;

    size_t rawScoreBytes = totalScoreInts*sizeof(int);
    size_t rawEnd = (alignedUpload + rawScoreBytes + totalDeltaBytes + 15ULL) & ~15ULL;

    size_t topCountBytes = totalSides*sizeof(int);
    size_t topScoreBytes = topScoreInts*sizeof(int);
    size_t downloadBytes = topCountBytes + topScoreBytes + topDeltaBytes;
    size_t totalDevBytes = rawEnd + downloadBytes;
    size_t stageBytes = uploadBytes > downloadBytes ? uploadBytes : downloadBytes;

    int rc = tlsWorkspace.ensure(totalDevBytes, stageBytes, ms!=nullptr);
    if(rc!=0)return rc;

    auto *h_meta = reinterpret_cast<SideMeta*>(tlsWorkspace.h_pin);
    size_t rawScoreCur=0, rawDeltaCur=0, topScoreCur=0, topDeltaCur=0, sideIdx=0;
    for(int s=0;s<count;s++){
        int rows=rowsArr[s], cols=colsArr[s], sides=sidesArr[s], trials=trialsArr[s], keep=keepArr[s];
        for(int side=0;side<sides;side++){
            SideMeta &m = h_meta[sideIdx++];
            m.side = side;
            m.sides = sides;
            m.rows = rows;
            m.cols = cols;
            m.trials = trials;
            m.keep = keep;
            m.rawScoreOff = int(rawScoreCur);
            m.topScoreOff = int(topScoreCur);
            m.rawDeltaOff = rawDeltaCur;
            m.topDeltaOff = topDeltaCur;
            topScoreCur += size_t(keep);
            topDeltaCur += size_t(keep)*size_t(cols);
        }
        size_t blocks = size_t(trials)*size_t(sides);
        rawScoreCur += blocks;
        rawDeltaCur += blocks*size_t(cols);
    }

    std::memcpy(tlsWorkspace.h_pin + metaBytes, allOffsets, offBytes);
    if(termBytes)std::memcpy(tlsWorkspace.h_pin + metaBytes + offBytes, allTerms, termBytes);
    std::memcpy(tlsWorkspace.h_pin + metaBytes + offBytes + termBytes, allRhs, totalRhsBytes);
    TRY(cudaMemcpy(tlsWorkspace.d_mem, tlsWorkspace.h_pin, uploadBytes, cudaMemcpyHostToDevice));

    if(ms)TRY(cudaEventRecord(tlsWorkspace.start));

    auto d_meta = reinterpret_cast<const SideMeta*>(tlsWorkspace.d_mem);
    auto d_offBase = reinterpret_cast<const int*>(tlsWorkspace.d_mem + metaBytes);
    auto d_termBase = reinterpret_cast<const int*>(tlsWorkspace.d_mem + metaBytes + offBytes);
    auto d_rhsBase = tlsWorkspace.d_mem + metaBytes + offBytes + termBytes;
    auto d_rawScores = reinterpret_cast<int*>(tlsWorkspace.d_mem + alignedUpload);
    auto d_rawDelta = tlsWorkspace.d_mem + alignedUpload + rawScoreBytes;

    auto d_topCounts = reinterpret_cast<int*>(tlsWorkspace.d_mem + rawEnd);
    auto d_topScores = reinterpret_cast<int*>(tlsWorkspace.d_mem + rawEnd + topCountBytes);
    auto d_topDelta = tlsWorkspace.d_mem + rawEnd + topCountBytes + topScoreBytes;

    rc = launch_votes_batch(count,primes,rowsArr,colsArr,sidesArr,trialsArr,passesArr,seeds,
        allOffsets,d_offBase,d_termBase,d_rhsBase,d_rawScores,d_rawDelta);
    if(rc!=0)return rc;

    compact_top_distinct_batch<<<unsigned(totalSides),256>>>(
        d_meta,d_rawScores,d_rawDelta,d_topScores,d_topDelta,d_topCounts);
    TRY(cudaGetLastError());

    if(ms){
        TRY(cudaEventRecord(tlsWorkspace.stop));
        TRY(cudaEventSynchronize(tlsWorkspace.stop));
        TRY(cudaEventElapsedTime(ms, tlsWorkspace.start, tlsWorkspace.stop));
    }
    TRY(cudaMemcpy(tlsWorkspace.h_pin, tlsWorkspace.d_mem + rawEnd, downloadBytes, cudaMemcpyDeviceToHost));
    std::memcpy(outCounts, tlsWorkspace.h_pin, topCountBytes);
    std::memcpy(outScores, tlsWorkspace.h_pin + topCountBytes, topScoreBytes);
    std::memcpy(outDelta, tlsWorkspace.h_pin + topCountBytes + topScoreBytes, topDeltaBytes);
    return 0;
}

extern "C" EXPORT int field_modes_timed(int prime,int rows,int cols,int sides,int trials,
        int passes,unsigned seed,const int *offset,const int *terms,const byte *rhs,byte *delta,int *scores,float *ms){
    return field_modes_batch(1,&prime,&rows,&cols,&sides,&trials,&passes,&seed,offset,terms,rhs,delta,scores,ms);
}

// Preserve the original entry point for the standalone Python controls.
extern "C" EXPORT int field_modes(int prime,int rows,int cols,int sides,int trials,
        int passes,unsigned seed,const int *offset,const int *terms,const byte *rhs,byte *delta,int *scores){
    return field_modes_timed(prime,rows,cols,sides,trials,passes,seed,offset,terms,rhs,delta,scores,nullptr);
}
