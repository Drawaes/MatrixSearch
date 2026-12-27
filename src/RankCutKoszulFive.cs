using System.Numerics;

internal static partial class RankLineCover
{
    private static readonly (int RowBase,int SliceBase,int ColBase,bool Neg)[] ExteriorFiveBlocks=BuildExteriorFiveBlocks();

    private static (int RowBase,int SliceBase,int ColBase,bool Neg)[] BuildExteriorFiveBlocks()
    {
        int[] rows=Enumerable.Range(1,31).Where(i=>BitOperations.PopCount((uint)i)==2).ToArray();
        var blocks=new List<(int,int,int,bool)>(30);
        for(int i=0;i<10;i++)
            for(int l=0;l<5;l++)
                if((rows[i]&(1<<l))==0)
                {
                    int j=Array.IndexOf(rows,31^(rows[i]|(1<<l)));
                    bool neg=BitOperations.PopCount((uint)(rows[i]&((1<<l)-1)))%2!=0;
                    blocks.Add((16*i,256*l,16*j,neg));
                }
        return [..blocks];
    }

    // Compress one mode to dimension five. Exterior multiplication by
    // a nonzero vector maps the ten 2-forms to 3-forms with rank six.
    // A minor of order 6r+1 witnesses impossibility at budget r.
    internal static bool KoszulFive(int[] e,int p,int limit,int trials=9)
    {
        if(e.Length!=4096||p is not (3 or 5 or 7 or 11 or 13)||limit<=0)throw new ArgumentException();
        if(6*limit>=160)return false;
        var rng=new Random(4711);
        var m=new int[160*160];
        Span<int> slices=stackalloc int[1280];
        Span<int> coeff=stackalloc int[80];
        Span<int> invTable=stackalloc int[16];
        for(int v=1;v<p;v++){int iv=1;while(v*iv%p!=1)iv++;invTable[v]=iv;}
        for(int pass=0;pass<trials;pass++){
            int a=pass%3;
            Array.Clear(m);slices.Clear();
            for(int h=0;h<80;h++)coeff[h]=rng.Next(p);
            for(int i=0;i<4096;i++)if(e[i]!=0){
                int x=(i>>(8-4*a))&15,yz=16*((i>>(8-4*((a+1)%3)))&15)+((i>>(8-4*((a+2)%3)))&15);
                int ei=e[i];
                for(int l=0;l<5;l++)slices[256*l+yz]+=coeff[16*l+x]*ei;
            }
            for(int h=0;h<1280;h++)slices[h]%=p;
            foreach(var (rowBase,sliceBase,colBase,neg) in ExteriorFiveBlocks){
                if(!neg){
                    for(int h=0;h<256;h++)m[160*(rowBase+(h>>4))+colBase+(h&15)]=slices[sliceBase+h];
                }else{
                    for(int h=0;h<256;h++){
                        int sv=slices[sliceBase+h];
                        m[160*(rowBase+(h>>4))+colBase+(h&15)]=sv==0?0:p-sv;
                    }
                }
            }
            int r=0;
            for(int j=0;j<160;j++){
                if(r+(160-j)<=6*limit)break;
                int i=r;while(i<160&&m[160*i+j]==0)i++;
                if(i==160)continue;
                if(r>=6*limit)return true;
                int rOff=160*r,iOff=160*i;
                if(i!=r)
                    for(int k=j;k<160;k++)(m[iOff+k],m[rOff+k])=(m[rOff+k],m[iOff+k]);
                int inv=invTable[m[rOff+j]];
                for(int u=r+1;u<160;u++){
                    int uOff=160*u;
                    int w=m[uOff+j]*inv%p;
                    if(w==0)continue;
                    int pw=p-w;
                    for(int k=j+1;k<160;k++)m[uOff+k]=(m[uOff+k]+pw*m[rOff+k])%p;
                }
                r++;
            }
        }
        return false;
    }
}
