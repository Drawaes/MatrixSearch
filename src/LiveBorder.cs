using System.Numerics;

// Each block has 48 constant and 48 linear coefficients. Solve all three
// cyclic least-squares problems for the two coefficients simultaneously.
internal static class LiveBorder
{
    internal sealed record Fit(double[] Coefficients,double Constant,double Linear)
    {
        public double Loss=>Constant+Linear;
    }

    internal static Fit Replay(double[] x)
    {
        double zero=0,first=0;
        for(int i=0;i<16;i++)for(int j=0;j<16;j++)for(int k=0;k<16;k++){
            double a=0,b=(i%4==j/4 && j%4==k/4 && k%4==i/4)?-1:0;
            for(int t=0;t<x.Length;t+=96){
                int u=t+i,v=t+16+j,w=t+32+k;
                a+=x[u]*x[v]*x[w];
                b+=(x[u+48]*x[v]+x[u]*x[v+48])*x[w]+x[u]*x[v]*x[w+48];
            }
            zero+=a*a;
            first+=b*b;
        }
        return new(x,zero,first);
    }

    internal static Fit Search(double[] source,Fit? prior,int seed,int sweeps=12)
    {
        int rank=source.Length/48;
        if(rank is <1 or >64 || rank*48!=source.Length || prior!=null && prior.Coefficients.Length!=rank*96)
            throw new ArgumentException("Expected matching polynomial factors");
        var rng=new Random(seed);
        var x=new double[rank*96];
        if(prior!=null)prior.Coefficients.CopyTo(x,0);
        else{
            for(int t=0;t<rank;t++){
                int at=96*t;
                Array.Copy(source,t*48,x,at,32);
                Array.Copy(source,t*48+32,x,at+80,16);
                for(int j=32;j<80;j++)x[at+j]=.01*(rng.NextDouble()-.5);
                // Tangent starts use opposite constant products in adjacent
                // terms. Both linear blocks remain free during optimization.
                if(seed%2==0 && t%2==1){
                    Array.Copy(x,at-96,x,at,48);
                    for(int j=32;j<48;j++)x[at+j]=-x[at+j];
                }
            }
        }
        int n=2*rank;
        var design=new double[512*n];
        var l=new double[n*n];
        var y=new double[n*16];
        var initial=prior??Replay((double[])x.Clone());
        double ridge=1e-8;
        for(int sweep=0;sweep<sweeps;sweep++)for(int axis=0;axis<3;axis++){
            // [B0 C0, 0] and [B1 C0+B0 C1, B0 C0] are the coefficient rows.
            for(int t=0;t<rank;t++){
                int b=t*96+16*((axis+1)%3),c=t*96+16*((axis+2)%3);
                for(int j=0;j<16;j++)for(int k=0;k<16;k++){
                    int h=512*t+16*j+k;
                    design[h]=design[h+512*rank+256]=x[b+j]*x[c+k];
                    design[h+256]=x[b+j+48]*x[c+k]+x[b+j]*x[c+k+48];
                }
            }
            for(int i=0;i<n;i++){
                for(int j=0;j<=i;j++){
                    var dot=Vector<double>.Zero;
                    for(int k=0;k<512;k+=Vector<double>.Count)
                        dot+=new Vector<double>(design,i*512+k)*new Vector<double>(design,j*512+k);
                    double v=Vector.Sum(dot);
                    for(int k=0;k<j;k++)v-=l[n*i+k]*l[n*j+k];
                    if(i==j && !(v+ridge>0))return initial;
                    l[n*i+j]=i==j?Math.Sqrt(v+ridge):v/l[n*j+j];
                }
                for(int a=0;a<16;a++){
                    double rhs=0;
                    for(int k=0;k<4;k++)rhs+=design[i*512+256+16*(4*(a%4)+k)+4*k+a/4];
                    for(int j=0;j<i;j++)rhs-=l[i*n+j]*y[j*16+a];
                    y[i*16+a]=rhs/l[i*n+i];
                }
            }
            for(int i=n-1;i>=0;i--)for(int a=0;a<16;a++){
                double v=y[i*16+a];
                for(int j=i+1;j<n;j++)v-=l[j*n+i]*y[j*16+a];
                x[96*(i%rank)+48*(i/rank)+16*axis+a]=y[16*i+a]=v/l[i*n+i];
            }
        }
        var final=Replay(x);
        return final.Loss<initial.Loss?final:initial;
    }
}
