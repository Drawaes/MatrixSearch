internal static partial class RankLineCover
{
    // Compress the first mode to three arbitrary slices. One simple term
    // contributes a 3 by 3 skew matrix tensored with a rank-one matrix, of
    // rank at most two. A nonzero minor is a one-sided exclusion witness.
    internal static bool Koszul(int[] e,int p,int limit,int tries=9)
    {
        if(p is not (3 or 5 or 7 or 11 or 13)||e.Length!=4096||limit<=0)throw new ArgumentException();
        var rng=new Random(1987);
        var z=new int[48*48];
        var w=new int[48];
        for(int trial=0;trial<tries;trial++){
            int a=trial%3;
            Array.Clear(z);
            for(int j=0;j<48;j++)w[j]=rng.Next(p);
            for(int j=0;j<4096;j++)if(e[j]!=0){
                int x=(j>>(8-4*a))&15,y=(j>>(8-4*((a+1)%3)))&15,t=(j>>(8-4*((a+2)%3)))&15;
                for(int h=0;h<3;h++){
                    int m=16*((h+1)%3),n=16*((h+2)%3);
                    int v=e[j]*w[16*h+x]%p;
                    z[48*(m+y)+n+t]+=v;
                    z[48*(n+y)+m+t]+=p-v;
                }
            }
            int rank=0;
            for(int j=0;j<48;j++){
                int i=rank;
                while(i<48&&z[i*48+j]%p==0)i++;
                if(i==48)continue;
                for(int k=j;k<48;k++)(z[48*i+k],z[48*rank+k])=(z[48*rank+k],z[48*i+k]);
                int inv=1;while(z[48*rank+j]*inv%p!=1)inv++;
                if(rank+1>2*limit)return true;
                for(i=rank+1;i<48;i++){
                    int v=z[i*48+j]*inv%p;
                    if(v==0)continue;
                    for(int k=j;k<48;k++)z[i*48+k]=(z[i*48+k]+(p-v)*z[rank*48+k])%p;
                }
                rank++;
            }
        }
        return false;
    }
}
