using System.Numerics;

internal static partial class RankLineCover
{
    // Compress one mode to dimension five. Exterior multiplication by
    // a nonzero vector maps the ten 2-forms to 3-forms with rank six.
    // A minor of order 6r+1 witnesses impossibility at budget r.
    internal static bool KoszulFive(int[] e,int p,int limit,int trials=9)
    {
        if(e.Length!=4096||p is not (3 or 5 or 7 or 11 or 13)||limit<=0)throw new ArgumentException();
        var rng=new Random(4711);
        var rows=Enumerable.Range(1,31).Where(i=>BitOperations.PopCount((uint)i)==2).ToArray();
        var m=new int[160*160];var slices=new int[1280];var coeff=new int[80];
        for(int pass=0;pass<trials;pass++){
            int a=pass%3;
            Array.Clear(m);Array.Clear(slices);
            for(int h=0;h<80;h++)coeff[h]=rng.Next(p);
            for(int i=0;i<4096;i++)if(e[i]!=0){
                int x=(i>>(8-4*a))&15,y=(i>>(8-4*((a+1)%3)))&15,z=(i>>(8-4*((a+2)%3)))&15;
                for(int l=0;l<5;l++)slices[256*l+y*16+z]+=coeff[16*l+x]*e[i];
            }
            for(int i=0;i<10;i++)for(int l=0;l<5;l++)if((rows[i]&(1<<l))==0){
                int j=Array.IndexOf(rows,31^(rows[i]|(1<<l)));
                int sign=BitOperations.PopCount((uint)(rows[i]&((1<<l)-1)))%2==0?1:p-1;
                for(int h=0;h<256;h++)m[160*(16*i+h/16)+16*j+h%16]=sign*slices[256*l+h]%p;
            }
            int r=0;
            for(int j=0;j<160;j++){
                int i=r;while(i<160&&m[160*i+j]==0)i++;
                if(i==160)continue;
                if(r>=6*limit)return true;
                for(int k=j;k<160;k++)(m[i*160+k],m[r*160+k])=(m[r*160+k],m[i*160+k]);
                int inv=1;while(inv*m[r*160+j]%p!=1)inv++;
                for(int u=r+1;u<160;u++){
                    int w=m[u*160+j]*inv%p;
                    if(w==0)continue;
                    for(int k=j;k<160;k++)m[u*160+k]=(m[u*160+k]+(p-w)*m[r*160+k])%p;
                }
                r++;
            }
        }
        return false;
    }
}
