#pragma once

// Each lane owns eight coordinates and either one or two coefficients.
// Narrow probes use their packed gather slot. Wide probes need 64 pivots.
constexpr int wideBytes=64*(256+64);
template<int P,bool Wide=false> __device__ __noinline__ int circuit(Sum &s,int n,int lane,int freeAxis,
        int start,bool grouped,unsigned char *scratch,int &size){
    constexpr int width=Wide?64:10,row=Wide?320:288;
    static_assert(width*row<=(Wide?wideBytes:192*sizeof(Form)));
    int a=(freeAxis+1)%3,b=(freeAxis+2)%3;
    int slot=(start+lane)%n;
    if(!Wide && grouped){
        // Prefer terms sharing either leg with the anchor. Fill the
        // remaining slots in cyclic order without sampling duplicates.
        int position=lane;
        for(int pass=0;pass<2;pass++){
            for(int k=0;k<n;k+=32){
                int t=(start+k+lane)%n;
                bool related=s.key[a][t]==s.key[a][start] || s.key[b][t]==s.key[b][start];
                unsigned mask=__ballot_sync(~0u,k+lane<n && related==(pass==0));
                int size=__popc(mask);
                if(position>=0 && position<size){
                    for(int h=0;h<position;h++)mask&=mask-1;
                    slot=(start+k+__ffs(mask)-1)%n;
                }
                position-=size;
            }
        }
    }
    int pivot=-1,pivotHi=-1,used=0;
    // Keep the elimination loops rolled even with a 64-column bound.
    #pragma unroll 1
    for(int col=0;col<min(n,width);col++){
        int t=Wide?(start+col)%n:__shfl_sync(~0u,slot,col);
        Form x=s.f[a][t],y=s.f[b][t];
        int v[8],weight=lane==col,hi=Wide && lane+32==col;
        #pragma unroll
        for(int j=0;j<8;j++)v[j]=coord(x,2*j+lane/16)*coord(y,lane%16)%P;
        #pragma unroll 1
        for(int h=0;h<used;h++){
            int loc=__shfl_sync(~0u,h<32?pivot:pivotHi,h%32),value=0;
            #pragma unroll
            for(int j=0;j<8;j++)if(loc/32==j)value=v[j];
            int factor=__shfl_sync(~0u,value,loc%32);
            if(!factor)continue;
            auto prev=scratch+h*row+lane;
            #pragma unroll
            for(int j=0;j<8;j++)v[j]=(v[j]+(P-factor)*prev[32*j])%P;
            weight=(weight+(P-factor)*prev[256])%P;
            if constexpr(Wide)hi=(hi+(P-factor)*prev[288])%P;
        }
        int nz=0;
        #pragma unroll
        for(int j=0;j<8;j++)if(v[j])nz|=1<<j;
        unsigned mask=__ballot_sync(~0u,nz!=0);
        if(!mask){
            // The previous basis columns are independent. A fundamental
            // circuit of size >=3 cannot be a sum of proportional pairs.
            int support=__popc(__ballot_sync(~0u,weight!=0));
            if constexpr(Wide)support+=__popc(__ballot_sync(~0u,hi!=0));
            if(support<3)continue;
            Form base=s.f[freeAxis][t];
            __syncwarp();
            int hole=-1,holeHi=-1;
            #pragma unroll
            for(int part=0;part<(Wide?2:1);part++){
                int w=part?hi:weight,index=part?(slot+32)%n:slot;
                if(!w)continue;
                bool ok=true;
                Form z=combine<P>(s.f[freeAxis][index],1,base,-w,ok);
                if(!zero(z))put<P>(s,freeAxis,index,z);
                else if(part)holeHi=index;
                else hole=index;
            }
            int removed=0;
            size=support;
            // Only actual nonzero weights can mark holes, even for n<64.
            while(true){
                int last=__reduce_max_sync(~0u,max(hole,holeHi));
                if(last<0)break;
                if(last==hole)hole=-1;
                if(last==holeHi)holeHi=-1;
                __syncwarp();
                --n;
                ++removed;
                if(lane<3 && last!=n){
                    s.f[lane][last]=s.f[lane][n];
                    s.key[lane][last]=s.key[lane][n];
                }
            }
            __syncwarp();
            return removed;
        }
        int lead=__ffs(mask)-1;
        int loc=__shfl_sync(~0u,(__ffs(nz)-1)*32+lane,lead),value=0;
        #pragma unroll
        for(int j=0;j<8;j++)if(loc/32==j)value=v[j];
        int scale=inverse<P>(__shfl_sync(~0u,value,lead));
        if(lane==used)pivot=loc;
        if constexpr(Wide)if(lane+32==used)pivotHi=loc;
        auto dest=scratch+(used++)*row+lane;
        #pragma unroll
        for(int j=0;j<8;j++)dest[32*j]=v[j]*scale%P;
        dest[256]=weight*scale%P;
        if constexpr(Wide)dest[288]=hi*scale%P;
        __syncwarp();
    }
    return 0;
}
