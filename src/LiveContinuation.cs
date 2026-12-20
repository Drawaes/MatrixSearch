using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Text.Json.Serialization;

internal static class LiveContinuation
{
    private const double Cap=4096, MinStep=.018;
    private const int MaxPoints=10;

    public sealed class Track
    {
        public double[][] Points {get;set;}=[];
        public double Step {get;set;}=.105;
        public bool Done {get;set;}
    }

    public sealed class State
    {
        public string Lineage {get;set;}="";
        public double[] Anchor {get;set;}=[];
        public Track Lower {get;set;}=new();
        public Track Upper {get;set;}=new();
        public long Dispatches {get;set;}
        public long Attempts {get;set;}
        public long Accepted {get;set;}
        public long Reanchors {get;set;}
        public bool NextLower {get;set;}
        [JsonIgnore] public double[]? Latest {get;set;}
        [JsonIgnore] public double[][] Samples=>Anchor.Length==0?[]:[..Lower.Points.Reverse(),Anchor,..Upper.Points];
    }

    public static State Advance(State prior,double[] anchor,string lineage,int seed)
    {
        var timer=Stopwatch.StartNew();
        if(anchor.Length is not (46*48 or 47*48) || !(LiveFamily.Norm(anchor) is >=1 and <=Cap))
            throw new ArgumentException("Expected bounded rank 46 or 47 factors.",nameof(anchor));
        var start=anchor.ToArray();
        if(!RankGaugeFit.Balance(start,0))throw new ArithmeticException("Degenerate continuation anchor");
        // A changed lineage never contributes a secant. Within a lineage,
        // allow small leader improvements to accumulate before restarting.
        bool reset=prior.Anchor.Length!=anchor.Length || prior.Lineage!=lineage ||
            (prior.Lower.Done && prior.Upper.Done) ||
            LiveBorder.FamilyError(start)<.995*LiveBorder.FamilyError(prior.Anchor);
        static Track Copy(Track t)=>new(){Points=t.Points.Select(x=>x.ToArray()).ToArray(),Step=t.Step,Done=t.Done};
        State s=new(){
            Anchor=(reset?anchor:prior.Anchor).ToArray(),Lineage=lineage,
            Dispatches=prior.Dispatches+1,Attempts=prior.Attempts,Accepted=prior.Accepted,
            Reanchors=prior.Reanchors+(reset && prior.Anchor.Length!=0?1:0),
            NextLower=reset?(seed&1)==0:prior.NextLower,
            Lower=reset?new():Copy(prior.Lower),Upper=reset?new():Copy(prior.Upper)
        };
        if(reset){
            // Vary the initial mesh on revisits, even for an unchanged leader.
            var random=new Random(unchecked(seed+7919*(int)s.Reanchors));
            s.Lower.Step=.092+.026*random.NextDouble();
            s.Upper.Step=.092+.026*random.NextDouble();
        }else{
            start=s.Anchor.ToArray();
            if(!RankGaugeFit.Balance(start,0))throw new ArithmeticException("Invalid saved anchor");
        }
        double baseline=LiveBorder.FamilyError(start);
        var solver=new Solver(start.Length);
        for(int attempt=0;attempt<6 && timer.ElapsedMilliseconds<360 && !(s.Lower.Done && s.Upper.Done);attempt++){
            bool down=s.Upper.Done || (s.NextLower && !s.Lower.Done);
            s.NextLower=!down;
            var track=down?s.Lower:s.Upper;
            var points=track.Points;
            var x=points.Length==0?start:points[^1];
            var previous=points.Length<2?start:points[^2];
            double norm=LiveFamily.Norm(x);
            double target=Math.Clamp(norm*Math.Exp(down?-track.Step:track.Step),1,Cap-1e-8);
            if((down?-1:1)*Math.Log(target/norm)<MinStep-1e-12){track.Done=true;continue;}
            s.Attempts++;
            double error=LiveBorder.FamilyError(x);
            var y=Predict(x,previous,target,norm);
            double result=solver.Correct(y,target,timer);
            if(double.IsFinite(result) && result<=Math.Max(1e-12,Math.Min(3.9*baseline,1.55*error))
                && Math.Abs(LiveFamily.Norm(y)-target)<1e-9 && Local(x,y)){
                track.Points=[..points,y];
                track.Done=track.Points.Length>=MaxPoints;
                track.Step=Math.Clamp(track.Step*(result<=1.2*error?1.18:.85),MinStep,.18);
                s.Accepted++;
                s.Latest=y.ToArray();
            }else{
                track.Step*=.55;
                track.Done=track.Step<MinStep;
            }
        }
        return s;
    }

    private static bool Local(double[] x,double[] y)
    {
        for(int i=0;i<x.Length;i+=16){
            double xx=0,yy=0,xy=0;
            for(int k=i;k<i+16;k++){xx+=x[k]*x[k];yy+=y[k]*y[k];xy+=x[k]*y[k];}
            if(!(xy>.95*Math.Sqrt(xx*yy) && yy>.64*xx && yy<1.56*xx))return false;
        }
        return true;
    }

    // Extrapolate product weights in norm and unit directions in reciprocal
    // norm. The first prediction keeps directions fixed. No terms are rematched.
    private static double[] Predict(double[] x,double[] previous,double target,double norm)
    {
        double old=LiveFamily.Norm(previous);
        double step=x==previous?0:(target-norm)/(norm-old);
        var y=new double[x.Length];
        for(int i=0;i<x.Length;i+=48){
            double w=LiveFamily.Weight(x,i),p=LiveFamily.Weight(previous,i);
            double next=x==previous?w*target/norm:Math.Clamp(w+step*(w-p),.6*w,1.5*w);
            double scale=Math.Cbrt(w/p),size=Math.Cbrt(next/w);
            for(int k=i;k<i+48;k++)y[k]=size*(x[k]+step*old/target*(x[k]-scale*previous[k]));
        }
        Retract(y,target);
        return y;
    }

    private static void Retract(double[] x,double target)
    {
        double scale=Math.Cbrt(target/LiveFamily.Norm(x));
        for(int i=0;i<x.Length;i++)x[i]*=scale;
    }

    // Unit-column Jacobian. Each increment is expressed in tensor units,
    // so the normal to the norm constraint is the stack of unit legs.
    private sealed class Solver(int n)
    {
        private readonly double[] unit=new double[n], image=new double[4096], step=new double[n],
            residual=new double[n], direction=new double[n], normal=new double[n], trial=new double[n];

        private void Project(double[] v)
        {
            double a=Dot(unit,v)/(n/16);
            for(int i=0;i<n;i++)v[i]-=a*unit[i];
        }

        public double Correct(double[] x,double target,Stopwatch timer)
        {
            // A secant of unit directions leaves the three spheres by
            // different amounts. Restore equal leg lengths before forming J.
            if(!RankGaugeFit.Balance(x,0))return double.PositiveInfinity;
            double predicted=LiveBorder.FamilyError(x),error=predicted;
            for(int pass=0;pass<3 && timer.ElapsedMilliseconds<390;pass++){
                for(int i=0;i<n;i+=48){
                    double w=LiveFamily.Weight(x,i),length=Math.Cbrt(w);
                    for(int j=i;j<i+48;j++){
                        unit[j]=x[j]/length;
                        step[j]=j<i+32?0:w*unit[j];
                    }
                }
                Differential(step);
                for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++)
                    image[256*(4*i+j)+16*(4*j+k)+4*k+i]-=1;
                Adjoint(residual);
                Project(residual);
                residual.CopyTo(direction,0);
                Array.Clear(step);
                double rr=Dot(residual,residual);
                // Solve the damped Gauss-Newton equations on the tangent
                // plane by conjugate gradients, then replay after retraction.
                for(int it=0;it<168 && rr>1e-25 && timer.ElapsedMilliseconds<400;it++){
                    Differential(direction);
                    Adjoint(normal);
                    Project(normal);
                    const double damping=1e-8;
                    double alpha=rr/(Dot(image,image)+damping*Dot(direction,direction));
                    for(int i=0;i<n;i++){
                        step[i]+=alpha*direction[i];
                        residual[i]-=alpha*(normal[i]+damping*direction[i]);
                    }
                    double next=Dot(residual,residual);
                    for(int i=0;i<n;i++)direction[i]=residual[i]+next/rr*direction[i];
                    rr=next;
                }
                bool improved=false;
                for(double a=1;a>=.125;a*=.5){
                    for(int i=0;i<n;i+=48){
                        double scale=a/Math.Pow(LiveFamily.Weight(x,i),2.0/3);
                        for(int j=i;j<i+48;j++)trial[j]=x[j]-scale*step[j];
                    }
                    if(!RankGaugeFit.Balance(trial,0))continue;
                    Retract(trial,target);
                    double next=LiveBorder.FamilyError(trial);
                    if(!(next<error))continue;
                    error=next;
                    trial.CopyTo(x,0);
                    improved=true;
                    break;
                }
                if(!improved)break;
            }
            return error<predicted?error:double.PositiveInfinity;
        }

        private static double Dot(double[] x,double[] y)
        {
            double sum=0;
            for(int i=0;i<x.Length;i++)sum+=x[i]*y[i];
            return sum;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Differential(double[] v)
        {
            Array.Clear(image);
            for(int t=0;t<n;t+=48){
                var c0=Vector512.LoadUnsafe(ref unit[t+32]);
                var c1=Vector512.LoadUnsafe(ref unit[t+40]);
                var d0=Vector512.LoadUnsafe(ref v[t+32]);
                var d1=Vector512.LoadUnsafe(ref v[t+40]);
                for(int i=t;i<t+16;i++)for(int j=t+16;j<t+32;j++){
                    double ab=unit[i]*unit[j],d=v[i]*unit[j]+unit[i]*v[j];
                    int k=256*(i-t)+16*(j-t-16);
                    (Vector512.LoadUnsafe(ref image[k])+d*c0+ab*d0).StoreUnsafe(ref image[k]);
                    (Vector512.LoadUnsafe(ref image[k+8])+d*c1+ab*d1).StoreUnsafe(ref image[k+8]);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Adjoint(double[] v)
        {
            Array.Clear(v);
            for(int t=0;t<n;t+=48){
                var c0=Vector512.LoadUnsafe(ref unit[t+32]);
                var c1=Vector512.LoadUnsafe(ref unit[t+40]);
                var d0=Vector512<double>.Zero;
                var d1=Vector512<double>.Zero;
                for(int i=t;i<t+16;i++)for(int j=t+16;j<t+32;j++){
                    int k=256*(i-t)+16*(j-t-16);
                    var r0=Vector512.LoadUnsafe(ref image[k]);
                    var r1=Vector512.LoadUnsafe(ref image[k+8]);
                    double dot=Vector512.Sum(r0*c0+r1*c1),ab=unit[i]*unit[j];
                    v[i]+=dot*unit[j];
                    v[j]+=dot*unit[i];
                    d0+=ab*r0;
                    d1+=ab*r1;
                }
                d0.StoreUnsafe(ref v[t+32]);
                d1.StoreUnsafe(ref v[t+40]);
            }
        }
    }
}
