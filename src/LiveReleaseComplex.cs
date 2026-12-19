using System.Buffers;
using System.Numerics;

internal static unsafe partial class RankGpu
{
    private sealed partial record LiveTemplate
    {
        public (double[] Best,double Ms) Release(double[] parent,int seed,int stage){
            bool[] free=SelectRelease(parent,stage,out double sse);
            var relaxed=Relax(free);
            relaxed.Check(parent);
            const int count=256,complexCount=188;
            int n=Rank*48;
            var re=ArrayPool<double>.Shared.Rent(count*n);
            var im=ArrayPool<double>.Shared.Rent(complexCount*n);
            try{
                var data=re.AsSpan(0,count*n);
                double squares=SeedRelease(parent,seed,free,data,im.AsSpan(0,complexCount*n));

                // Complex VarPro proposes directions. Restore the retained
                // symmetries before scoring or optimizing any real proposal.
                double ridge=Math.Clamp(.001*sse/Math.Max(1,squares),1e-12,1e-5);
                double ms=LiveGpuComplex.Run(re,im,Rank,complexCount,16,ridge);
                for(int lane=0;lane<complexCount;lane++){
                    var x=data.Slice(lane*n,n);
                    var y=im.AsSpan(lane*n,n);
                    double slope=(lane%3)-1;
                    for(int t=0;t<Rank;t++){
                        int start=48*t;
                        if(!free[t] && lane%2==0)parent.AsSpan(start,48).CopyTo(x[start..]);
                        else RealProposal(parent.AsSpan(start,48),x.Slice(start,48),y.Slice(start,48),slope);
                    }
                    relaxed.Project(x,x);
                    if(!(NormRatio(x)<=4096))parent.CopyTo(x);
                }
                // Lane zero carries the exact parent for the initial CPU replay.
                data[..n].CopyTo(data.Slice(complexCount*n,n));
                parent.CopyTo(data);
                var result=relaxed.Optimize(parent,data,256);
                return (result.Best,ms+result.Ms);
            }finally{
                ArrayPool<double>.Shared.Return(im);
                ArrayPool<double>.Shared.Return(re);
            }
        }

        // Return the starting sum of squared product norms for the QR ridge.
        private double SeedRelease(double[] parent,int seed,bool[] free,Span<double> data,Span<double> im){
            int n=48*Rank,count=data.Length/n,complexCount=im.Length/n;
            im.Clear();
            var rng=new Random(seed);
            double squares=0;
            Span<double> lengths=stackalloc double[Rank*3];
            for(int t=0;t<Rank;t++){
                double product=1;
                for(int leg=0;leg<3;leg++){
                    double q=0;
                    foreach(double x in parent.AsSpan(t*48+leg*16,16))q+=x*x;
                    lengths[3*t+leg]=Math.Sqrt(q);
                    product*=q;
                }
                squares+=product;
            }
            for(int lane=0;lane<count;lane++){
                var x=data.Slice(lane*n,n);
                if(lane==complexCount)continue;
                parent.CopyTo(x);
                double radius=(lane%4) switch{0=>.0002,1=>.002,2=>.02,_=>.1};
                for(int t=0;t<Rank;t++){
                    if(free[t]){
                        for(int leg=0;leg<3;leg++){
                            double length=lengths[3*t+leg];
                            double scale=radius*(length>0?length:1);
                            int start=48*t+16*leg;
                            for(int j=start;j<start+16;j++){
                                x[j]+=scale*(rng.NextDouble()-.5);
                                if(lane<complexCount)im[lane*n+j]=scale*(rng.NextDouble()-.5);
                            }
                        }
                    }else if(lane<complexCount){
                        // VarPro normalizes both input legs. Represent zero
                        // products by a zero output leg for this solve.
                        for(int leg=0;leg<2;leg++)if(lengths[3*t+leg]==0){
                            x[t*48+leg*16]=1;
                            x.Slice(t*48+32,16).Clear();
                        }
                    }
                }
            }
            return squares;
        }

        // Match the first two complex legs to the parent's length and phase.
        // The inverse scaling on the output leg preserves the complex tensor.
        // Use the imaginary displacement in both signs as real search starts.
        private static void RealProposal(ReadOnlySpan<double> parent,Span<double> re,ReadOnlySpan<double> im,double slope){
            Complex output=Complex.One;
            for(int leg=0;leg<3;leg++){
                int start=leg*16;
                Complex scale=output;
                if(leg<2){
                    Complex correlation=0;
                    double norm=0,target=0;
                    for(int i=start;i<start+16;i++){
                        correlation+=parent[i]*new Complex(re[i],-im[i]);
                        norm+=re[i]*re[i]+im[i]*im[i];
                        target+=parent[i]*parent[i];
                    }
                    scale=norm>0 && target>0?Math.Sqrt(target/norm):1;
                    if(correlation!=Complex.Zero)scale*=correlation/Complex.Abs(correlation);
                    output/=scale;
                }
                for(int i=start;i<start+16;i++){
                    Complex z=scale*new Complex(re[i],im[i]);
                    re[i]=z.Real+slope*z.Imaginary;
                }
            }
        }
    }
}
