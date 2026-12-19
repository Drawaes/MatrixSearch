#pragma once

// Each lane owns eight coordinates of a Khatri-Rao column, and one
// coefficient of the combination producing it. Keep normalized pivots in
// this walk's unused gather slot until the kernel finishes.
template<int P> __device__ __noinline__ int circuit(Sum &s,int n,int lane,int freeAxis,
        int start,bool grouped,unsigned char *scratch,unsigned *metrics){
    constexpr int width=10,row=256+32;
    static_assert(width*row<=192*sizeof(Form));
    int a=(freeAxis+1)%3,b=(freeAxis+2)%3;
    int slot=(start+lane)%n;
    if(grouped){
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
    int pivot=-1,used=0;
    for(int col=0;col<min(n,width);col++){
        int t=__shfl_sync(~0u,slot,col);
        Form x=s.f[a][t],y=s.f[b][t];
        int v[8],weight=lane==col;
        #pragma unroll
        for(int j=0;j<8;j++)v[j]=coord(x,2*j+lane/16)*coord(y,lane%16)%P;
        for(int h=0;h<used;h++){
            int loc=__shfl_sync(~0u,pivot,h),value=0;
            #pragma unroll
            for(int j=0;j<8;j++)if(loc/32==j)value=v[j];
            int factor=__shfl_sync(~0u,value,loc%32);
            if(!factor)continue;
            auto prev=scratch+h*row+lane;
            #pragma unroll
            for(int j=0;j<8;j++)v[j]=(v[j]+(P-factor)*prev[32*j])%P;
            weight=(weight+(P-factor)*prev[256])%P;
        }
        int nz=0;
        #pragma unroll
        for(int j=0;j<8;j++)if(v[j])nz|=1<<j;
        unsigned mask=__ballot_sync(~0u,nz!=0);
        if(!mask){
            // The previous basis columns are independent. A fundamental
            // circuit of size >=3 cannot be a sum of proportional pairs.
            unsigned support=__ballot_sync(~0u,weight!=0);
            if(__popc(support)<3)continue;
            Form base=s.f[freeAxis][t],updated=s.f[freeAxis][slot];
            bool ok=true;
            if(weight)updated=combine<P>(updated,1,base,-weight,ok);
            unsigned holes=__ballot_sync(~0u,weight && zero(updated));
            if(weight && !zero(updated))put<P>(s,freeAxis,slot,updated);
            int removed=__popc(holes);
            if(!lane){
                atomicAdd(metrics+1+freeAxis,1u);
                atomicAdd(metrics+4,unsigned(removed));
                atomicMax(metrics+5,unsigned(__popc(support)));
            }
            // Delete in descending index order, including any additional
            // products that cancelled in the free leg.
            while(holes){
                int hole=__reduce_max_sync(~0u,(holes&(1u<<lane))?slot:-1);
                holes&=~__ballot_sync(~0u,slot==hole);
                __syncwarp();
                --n;
                if(lane<3 && hole!=n){
                    s.f[lane][hole]=s.f[lane][n];
                    s.key[lane][hole]=s.key[lane][n];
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
        auto dest=scratch+(used++)*row+lane;
        #pragma unroll
        for(int j=0;j<8;j++)dest[32*j]=v[j]*scale%P;
        dest[256]=weight*scale%P;
        __syncwarp();
    }
    return 0;
}
