#pragma once

// Live state belongs to one synchronous sequence of segments on one host
// thread. Keep benchmark and defect launches independent of this sequence.
struct PlannedWalk {
    Form *data=nullptr;
    size_t capacity=0;
    int count=0,prime=0,nextOffset=0,ceiling=0;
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
extern "C" __declspec(dllexport) int discover_walk_plan(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent){
    if(rank<2 || rank>limit || limit>64 || steps<1 || steps>1024 || count<1 || count>65536 ||
       seeds<1 || seeds>64 || mode<Start || mode>Reinforce || (offset==0)!=(mode==Start) ||
       offset<0 || offset>65536 || descent<1 || descent>65536 || !input || !out || !stats || !ms || !index ||
       (p==2?(!known || rows<48 || rows>INT_MAX/48):rows!=0))return -1;
    int device;
    PLAN_CHECK(cudaGetDevice(&device));
    auto &w=plannedWalks[device];
    if(mode!=Start && (count!=w.count || w.prime!=p || offset!=w.nextOffset || w.ceiling!=limit))return -4;
    int words=(rows+31)/32;
    size_t inForms=size_t(seeds)*rank*3;
    size_t indices=count+33+words;
    // Reserve room for catalogue growth without relocating the live states.
    size_t bytes=((size_t(count)*2+32)*192+64*64*3)*sizeof(Form)+
        (count+(count&1))*sizeof(WalkStats)+indices*sizeof(int)+size_t(rows)*48*sizeof(uint64_t);
    if(bytes>w.capacity){
        Form *next=nullptr;
        size_t capacity=bytes+(1<<20);
        PLAN_CHECK(cudaMalloc(&next,capacity));
        if(w.data){
            if(mode!=Start){
                auto rc=cudaMemcpy(next,w.data,count*(192*sizeof(Form)+sizeof(WalkStats)),cudaMemcpyDeviceToDevice);
                if(rc!=cudaSuccess){cudaFree(next);return int(rc);}
            }
            PLAN_CHECK(cudaFree(w.data));
        }
        w.data=next;w.capacity=capacity;
    }
    Form *state=w.data;
    auto meta=reinterpret_cast<WalkStats*>(state+count*192);
    // Pad the metadata so that all Form and uint64_t arrays remain aligned.
    auto packed=reinterpret_cast<Form*>(meta+count+(count&1));
    Form *src=packed+(count+32)*192;
    auto table=reinterpret_cast<uint64_t*>(src+inForms);
    auto ids=reinterpret_cast<int*>(table+size_t(rows)*48);
    PLAN_CHECK(cudaMemcpy(src,input,inForms*sizeof(Form),cudaMemcpyHostToDevice));
    if(rows)PLAN_CHECK(cudaMemcpy(table,known,size_t(rows)*48*sizeof(uint64_t),cudaMemcpyHostToDevice));
    PLAN_CHECK(cudaMemset(ids,0,indices*sizeof(int)));
    WalkPlan plan{offset,descent,rows?reinterpret_cast<unsigned*>(ids+count+33):nullptr};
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
    w.count=count;w.prime=p;w.nextOffset=offset+steps;w.ceiling=limit;
    return 0;
}
#undef PLAN_CHECK
