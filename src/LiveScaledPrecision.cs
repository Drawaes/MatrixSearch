using System.Numerics;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveScaled
    {
        // Transfer common factors using integer division before reducing
        // modulo 2q. Never divide by a non-unit in the residue ring.
        internal static int Redistribute(Span<sbyte> x,int q,Random rng)
        {
            int changed=0,cap=BitOperations.Log2((uint)q);
            Span<int> powers=stackalloc int[3];
            for(int t=0;t<x.Length;t+=48){
                for(int a=0;a<3;a++){
                    int bits=0;
                    for(int j=0;j<16;j++)bits|=unchecked((byte)x[t+16*a+j]);
                    powers[a]=BitOperations.TrailingZeroCount((uint)bits);
                }
                if(powers[0]+powers[1]+powers[2]==0 || powers.Contains(32))continue;
                // Rotate the donor as well as the destination when a
                // product already carries powers on more than one leg.
                int start=rng.Next(6);
                for(int k=0;k<6;k++){
                    int choice=(start+k)%6,from=choice%3,to=(from+1+choice/3)%3;
                    int room=Math.Min(powers[from],cap-powers[to]);
                    if(room<=0)continue;
                    int shift=room==1?1:rng.Next(1,room+1);
                    for(int j=0;j<16;j++){
                        x[t+16*from+j]>>=shift;
                        int i=t+16*to+j;
                        x[i]=(sbyte)((((x[i]<<shift)+q)&(2*q-1))-q);
                    }
                    changed++;
                    break;
                }
            }
            return changed;
        }

        // Keep three leaders independently at each achieved modulus.
        // A better shallow candidate cannot evict a deeper survivor.
        internal static void RetainDepth(Lane lane,Elite child)
        {
            var pool=lane.Depths;
            int start=0;
            while(start<pool.Count && pool[start].Modulus>child.Modulus)start++;
            int end=start;
            while(end<pool.Count && pool[end].Modulus==child.Modulus){
                if(pool[end].Data.AsSpan().SequenceEqual(child.Data))return;
                end++;
            }
            int pos=start;
            while(pos<end && pool[pos].Precision<=child.Precision)pos++;
            if(end-start>=3){
                if(child.Precision>pool[end-1].Precision)return;
                pool.RemoveAt(--end);
                pos=Math.Min(pos,end);
            }
            pool.Insert(pos,child);
            lane.DepthAdmissions++;
        }
    }
}
