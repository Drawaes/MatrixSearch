using System.Buffers;
using System.Numerics;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveScaled
    {
        // The binary derivative is the same at every lifting depth. Build
        // only its nonzero entries and eliminate 64 columns per word. The
        // three back substitutions share each pivot traversal.
        internal static int[]? JointCorrections(int[] x,int[] residual,int m,int seed)
            =>JointCorrections(x,residual,m,seed,out _);

        private static int[]? JointCorrections(int[] x,int[] residual,int m,int seed,out int[]? conflict)
        {
            conflict=null;
            int width=(x.Length+63)/64;
            var rows=ArrayPool<ulong>.Shared.Rent(4096*width);
            // For each pivot remember the earlier pivot rows XORed into
            // it. Expand this triangular dependency graph only on failure.
            var history=ArrayPool<ulong>.Shared.Rent(4096*64);
            try{
                Array.Clear(rows,0,4096*width);
                for(int t=0;t<x.Length;t+=48)for(int axis=0;axis<3;axis++){
                    int a=t+16*axis,b=t+16*((axis+1)%3),c=t+16*((axis+2)%3);
                    int step=256>>(axis*4);
                    for(int j=0;j<16;j++){
                        if((x[b+j]&1)==0)continue;
                        for(int k=0;k<16;k++){
                            if((x[c+k]&1)==0)continue;
                            int h=axis==0?16*j+k:axis==1?256*k+j:256*j+16*k;
                            int at=h*width+a/64;
                            for(int i=0;i<16;i++,at+=step*width)
                                rows[at]|=1UL<<(a+i);
                        }
                    }
                }
                Span<int> pivot=stackalloc int[x.Length];
                Span<byte> rhs=stackalloc byte[4096];
                Span<ulong> used=stackalloc ulong[64];
                pivot.Fill(-1);
                for(int h=0;h<4096;h++){
                    if((residual[h]&(m-1))!=0)return null;
                    used.Clear();
                    byte value=(byte)((residual[h]&m)==0?0:7);
                    int at=h*width,word=0;
                    while(true){
                        while(word<width && rows[at+word]==0)word++;
                        if(word==width){
                            if(value!=0){
                                for(int prior=h-1;prior>=0;prior--){
                                    if((used[prior>>6]&(1UL<<prior))==0)continue;
                                    for(int i=0;i<=(prior>>6);i++)used[i]^=history[prior*64+i];
                                }
                                List<int> witness=[];
                                for(int i=0;i<h;i++)if((used[i>>6]&(1UL<<i))!=0)witness.Add(i);
                                witness.Add(h);
                                conflict=witness.ToArray();
                                return null;
                            }
                            break;
                        }
                        int col=word*64+BitOperations.TrailingZeroCount(rows[at+word]);
                        int p=pivot[col];
                        if(p<0){
                            pivot[col]=h;
                            rhs[h]=value;
                            used[..((h>>6)+1)].CopyTo(history.AsSpan(h*64));
                            break;
                        }
                        used[p>>6]^=1UL<<p;
                        value^=rhs[p];
                        int other=p*width;
                        for(int j=word;j<width;j++)rows[at+j]^=rows[other+j];
                    }
                }

                var bits=new int[x.Length];
                int free=0;
                for(int i=0;i<x.Length && free<2;i++){
                    int col=(int)(((uint)seed+(uint)i)%(uint)x.Length);
                    if(pivot[col]<0)bits[col]=2<<free++;
                }
                for(int i=x.Length-1;i>=0;i--){
                    int p=pivot[i];
                    if(p<0)continue;
                    int v=rhs[p];
                    for(int w=i/64;w<width;w++){
                        ulong tail=rows[p*width+w];
                        if(w==i/64)tail&=~(1UL<<i);
                        while(tail!=0){
                            v^=bits[64*w+BitOperations.TrailingZeroCount(tail)];
                            tail&=tail-1;
                        }
                    }
                    bits[i]=v;
                }
                return bits;
            }
            finally{
                ArrayPool<ulong>.Shared.Return(history);
                ArrayPool<ulong>.Shared.Return(rows);
            }
        }
    }
}
