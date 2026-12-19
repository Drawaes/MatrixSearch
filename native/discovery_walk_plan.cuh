#pragma once

// Live state belongs to one synchronous sequence of segments on one host
// thread. Keep benchmark and defect launches independent of this sequence.
struct PlannedWalk {
    Form *data=nullptr;
    size_t capacity=0;
    int count=0,prime=0,nextOffset=0,ceiling=0;
    bool extended=false;
    cudaEvent_t begin=nullptr,end=nullptr;
    ~PlannedWalk(){
        if(data)cudaFree(data);
        if(begin)cudaEventDestroy(begin);
        if(end)cudaEventDestroy(end);
    }
};
static thread_local std::map<int,PlannedWalk> plannedWalks;

#define PLAN_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess)return int(e); } while(0)
// index[0] = endpoint count, then 32 sample slots, then endpoint IDs.
// The final ceil(rows/32) words at index[count+33] record every matched row.
static int launchPlan(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent,unsigned *metrics){
    if(rank<2 || rank>limit || limit>64 || steps<1 || steps>1024 || count<1 || count>65536 ||
       seeds<1 || seeds>64 || mode<Start || mode>Reinforce || (offset==0)!=(mode==Start) ||
       offset<0 || offset>65536 || descent<1 || descent>65536 || !input || !out || !stats || !ms || !index ||
       (p==2?(!known || rows<48 || rows>INT_MAX/48):rows!=0))return -1;
    int device;
    PLAN_CHECK(cudaGetDevice(&device));
    auto &w=plannedWalks[device];
    if(mode!=Start && (count!=w.count || w.prime!=p || offset!=w.nextOffset || w.ceiling!=limit || w.extended!=(metrics!=nullptr)))return -4;
    int words=(rows+31)/32;
    size_t inForms=size_t(seeds)*rank*3;
    size_t indices=count+33+words;
    constexpr size_t record=sizeof(WalkStats)+sizeof(WalkCursor);
    static_assert(record%16==0);
    // Reserve room for catalogue growth without relocating the live states.
    size_t bytes=((size_t(count)*2+32)*192+64*64*3)*sizeof(Form)+
        count*record+(indices+6)*sizeof(int)+size_t(rows)*48*sizeof(uint64_t);
    if(bytes>w.capacity){
        Form *next=nullptr;
        size_t capacity=bytes+(1<<20);
        PLAN_CHECK(cudaMalloc(&next,capacity));
        if(w.data){
            if(mode!=Start){
                auto rc=cudaMemcpy(next,w.data,count*(192*sizeof(Form)+record),cudaMemcpyDeviceToDevice);
                if(rc!=cudaSuccess){cudaFree(next);return int(rc);}
            }
            PLAN_CHECK(cudaFree(w.data));
        }
        w.data=next;w.capacity=capacity;
    }
    Form *state=w.data;
    auto meta=reinterpret_cast<WalkStats*>(state+count*192);
    auto cursor=reinterpret_cast<WalkCursor*>(meta+count);
    auto packed=reinterpret_cast<Form*>(cursor+count);
    Form *src=packed+(count+32)*192;
    auto table=reinterpret_cast<uint64_t*>(src+inForms);
    auto ids=reinterpret_cast<int*>(table+size_t(rows)*48);
    PLAN_CHECK(cudaMemcpy(src,input,inForms*sizeof(Form),cudaMemcpyHostToDevice));
    if(rows)PLAN_CHECK(cudaMemcpy(table,known,size_t(rows)*48*sizeof(uint64_t),cudaMemcpyHostToDevice));
    PLAN_CHECK(cudaMemset(ids,0,(indices+6)*sizeof(int)));
    WalkPlan plan{offset,descent,rows?reinterpret_cast<unsigned*>(ids+count+33):nullptr,
        metrics?cursor:nullptr,metrics?packed:nullptr,metrics?reinterpret_cast<unsigned*>(ids+indices):nullptr};
    if(!w.begin)PLAN_CHECK(cudaEventCreate(&w.begin));
    if(!w.end)PLAN_CHECK(cudaEventCreate(&w.end));
    PLAN_CHECK(cudaEventRecord(w.begin));
    for(int first=0;first<count;first+=16384){
        int stop=first+16384<count?first+16384:count;
        #define PLANNED(P) case P: walk<P><<<(stop-first+3)/4,128>>>(src,state,meta,rank,limit,steps,0,stop,seeds,random,mode,table,rows,nullptr,first,0,plan);break
        switch(p){PLANNED(0);PLANNED(2);PLANNED(3);PLANNED(5);PLANNED(7);default:return -2;}
        #undef PLANNED
        PLAN_CHECK(cudaGetLastError());
    }
    compact<<<(count+127)/128,128>>>(meta,count,ids);
    gather<<<count+32,128>>>(state,meta,count,packed,ids);
    PLAN_CHECK(cudaGetLastError());
    PLAN_CHECK(cudaEventRecord(w.end));
    PLAN_CHECK(cudaEventSynchronize(w.end));
    PLAN_CHECK(cudaEventElapsedTime(ms,w.begin,w.end));
    PLAN_CHECK(cudaMemcpy(stats,meta,count*sizeof(WalkStats),cudaMemcpyDeviceToHost));
    PLAN_CHECK(cudaMemcpy(index,ids,indices*sizeof(int),cudaMemcpyDeviceToHost));
    if(index[0]<0 || index[0]>count)return -5;
    PLAN_CHECK(cudaMemcpy(out,packed,size_t(index[0]+32)*192*sizeof(Form),cudaMemcpyDeviceToHost));
    if(metrics)PLAN_CHECK(cudaMemcpy(metrics,ids+indices,6*sizeof(unsigned),cudaMemcpyDeviceToHost));
    w.extended=metrics!=nullptr;
    w.count=count;w.prime=p;w.nextOffset=offset+steps;w.ceiling=limit;
    return 0;
}
#undef PLAN_CHECK

extern "C" __declspec(dllexport) int discover_walk_plan(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent){
    return launchPlan(p,rank,limit,steps,mode,count,seeds,random,input,out,stats,ms,index,known,rows,offset,descent,nullptr);
}

// Six counters per launch: tests, circuits per free axis, terms dropped,
// maximum circuit size. Hit=2 denotes an already emitted terminal lane.
extern "C" __declspec(dllexport) int discover_walk_circuits(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent,unsigned *metrics){
    if(!metrics || steps<1 || steps>1024 || offset>65536-steps)return -1;
    return launchPlan(p,rank,limit,steps,mode,count,seeds,random,input,out,stats,ms,index,known,rows,offset,descent,metrics);
}
