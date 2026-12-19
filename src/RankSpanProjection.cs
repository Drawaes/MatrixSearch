// Pivot rows define the update. The remaining rows measure the exact
// dimension of the target modulo the product span on this axis.
internal static class RankSpanProjection
{
    private static int Index(int a,int i,int j)=>a==0?256*i+j:a==1?(j%16)*256+i*16+j/16:j*16+i;
    private static int[] Target(){
        var t=new int[4096];for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++)t[(4*i+j)*256+(4*j+k)*16+4*k+i]=1;
        return t;
    }
    private static readonly int[] T=Target();
    internal static int Wrong(int[] f,int p){
        var t=T.ToArray();
        for(int b=0;b<f.Length;b+=48)for(int i=0;i<16;i++)if(f[b+i]!=0)
            for(int j=0;j<16;j++)if(f[b+16+j]!=0){
                int z=f[b+i]*f[b+16+j];
                for(int k=0;k<16;k++)t[256*i+16*j+k]-=z*f[b+32+k];
            }
        return t.Count(x=>x%p!=0);
    }
    internal static int Axis(int[] f,int p,int a,Random? rng=null){
        int r=f.Length/48;
        int[] order=Enumerable.Range(0,256).ToArray();
        if(rng!=null)rng.Shuffle(order);
        var rows=new int[r+16][];int d=0;
        foreach(int j in order){
            var v=new int[r+16];int b=(a+1)%3,c=(a+2)%3;
            for(int t=0;t<r;t++)v[t]=f[48*t+b*16+j/16]*f[48*t+c*16+j%16]%p;
            for(int i=0;i<16;i++)v[r+i]=T[Index(a,i,j)];
            for(int t=0;t<v.Length;t++)if(v[t]!=0){
                if(rows[t] is {} y){
                    int m=p-v[t];for(int k=t+1;k<v.Length;k++)v[k]=(v[k]+m*y[k])%p;
                }else{
                    int m=1;while(m*v[t]%p!=1)m++;
                    for(int k=t;k<v.Length;k++)v[k]=m*v[k]%p;
                    rows[t]=v;if(t>=r)d++;
                    break;
                }
            }
        }
        if(rng!=null){
            for(int j=r-1;j>=0;j--)if(rows[j] is {} row){
                for(int i=0;i<16;i++){
                    int v=row[r+i];
                    for(int t=j+1;t<r;t++)v+=(p-row[t])*f[t*48+a*16+i];
                    f[j*48+a*16+i]=v%p;
                }
            }
        }
        return d;
    }
    internal static int Sum(int[] f,int p)=>Axis(f,p,0)+Axis(f,p,1)+Axis(f,p,2);
    internal static int[]? Improve(int[] seed,int p,Random rng,out int changed)
    {
        changed=0;
        int[] x=seed.ToArray();
        int best=Sum(x,p),err=Wrong(x,p);
        int start=rng.Next(3);
        for(int j=0;j<18;j++){
            int a=(start+j)%3;
            var copy=x.ToArray();int da=Axis(copy,p,a,rng);
            if(copy.AsSpan().SequenceEqual(x)||Enumerable.Range(0,141).Any(k=>!copy.AsSpan(16*k,16).ContainsAnyExcept(0)))continue;
            int next=da+Axis(copy,p,(a+1)%3);
            if(next>best)continue;
            next+=Axis(copy,p,(a+2)%3);
            if(next>best)continue;
            int wrong=Wrong(copy,p);
            if(next<best||wrong<err){
                best=next;err=wrong;x=copy;
                if(err==0)break;
            }
        }
        for(int i=0;i<47;i++)if(!x.AsSpan(48*i,48).SequenceEqual(seed.AsSpan(48*i,48)))changed++;
        return changed==0?null:x;
    }
}
