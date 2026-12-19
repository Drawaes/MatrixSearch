using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveScaled
    {
        // Signed bytes in the balanced residue interval, serialized as base64.
        public sealed record Elite(byte[] Data,int Errors,ulong Support,int Modulus);
        private const int Capacity=12;

        internal sealed class Batch(int count,int n)
        {
            internal readonly sbyte[] Data=new sbyte[count*n];
            internal readonly int[] Plan=new int[count],Scores=new int[count];
            internal int Cuts,Reused,Templates;
        }

        private Batch? scratch;

        // One template can drive many independent GPU traversals. Never
        // serialize the temporary buffers or references into them.
        internal Batch Prepare(Lane lane,int rank,int idx,int count,int seed)
        {
            AddFamily();
            int n=rank*48;
            if(scratch==null || scratch.Plan.Length!=count || scratch.Data.Length<count*n)
                scratch=new(count,47*48);
            var batch=scratch;
            var rng=new Random(seed);
            var sources=bank[idx];
            int cuts=count*3/4;
            int reuse=lane.Deleted.Count==0?0:count/2;
            batch.Cuts=cuts;
            batch.Reused=reuse;
            int used=0;
            int parents=Math.Min(reuse,lane.Deleted.Count);
            for(int i=0;i<parents;i++){
                var member=lane.Deleted[i];
                if(member.Data.Length!=n)throw new InvalidDataException("Scaled deletion rank mismatch");
                MemoryMarshal.Cast<byte,sbyte>(member.Data.AsSpan()).CopyTo(batch.Data.AsSpan(n*used++,n));
            }
            // Try a coordinated digit correction before fanning out the
            // retained rows. Keep the unchanged parents available as well.
            if(reuse>parents){
                int index=(int)(lane.Turns%parents);
                var x=Array.ConvertAll(lane.Deleted[index].Data,b=>(int)(sbyte)b);
                if(RepairDigit(x,2<<idx,(int)(lane.Turns/parents%3),rng) is {} child){
                    for(int j=0;j<n;j++)batch.Data[n*used+j]=(sbyte)child[j];
                    used++;
                    lane.Coordinated++;
                    int q=2<<idx;
                    if(Inspect(child,q,out _,out _)==0)Enqueue(lane,child,2*q,q);
                }
            }
            for(int i=0;i<reuse;i++)
                batch.Plan[i]=i%8==0?(i/8)%used:i%4==0?0:i%4==1?used-1:rng.Next(used);

            int fresh=Math.Min(cuts-reuse,(count+7)/8);
            if(sources.Count==0)lane.SquareStarts+=cuts-reuse;
            for(int i=0;i<fresh;i++){
                var source=sources.Count==0?(square[idx]??=Square(2<<idx)):sources[rng.Next(sources.Count)];
                Delete(batch.Data.AsSpan(n*(used+i),n),rank,source,rng);
            }
            for(int i=reuse;i<cuts;i++)batch.Plan[i]=used+(i-reuse)%fresh;
            used+=fresh;
            for(int i=cuts;i<count;i++){
                batch.Plan[i]=used;
                var f=batch.Data.AsSpan(used++*n,n);
                if(i%3!=0 || lane.Parent?.Length!=n)Start(f,rank,rng);
                else{
                    for(int j=0;j<n;j++)f[j]=(sbyte)lane.Parent[j];
                    int blocks=1+rng.Next(4);
                    for(int k=0;k<blocks;k++){
                        int t=2*rng.Next(rank/2),r=rank-t==3?3:2;
                        Start(f.Slice(t*48,r*48),r,rng);
                    }
                }
            }
            batch.Templates=used;
            return batch;
        }

        // Sparse replay in the CPU trace layout. The same pass checks the
        // binary invariant, counts failures and identifies the next digit.
        internal static int Inspect(int[] x,int q,out ulong support,out int modulus)
        {
            Span<int> r=stackalloc int[4096];
            r.Clear();
            for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++)
                r[(4*i+j)*256+(4*j+k)*16+4*k+i]=q;
            for(int t=0;t<x.Length;t+=48)
                for(int a=0;a<16;a++){
                    if(x[t+a]==0)continue;
                    for(int b=0;b<16;b++){
                        int ab=x[t+a]*x[t+16+b];
                        if(ab==0)continue;
                        for(int c=0;c<16;c++)r[256*a+16*b+c]-=ab*x[t+32+c];
                    }
                }
            int errors=0,bits=2*q;
            support=14695981039346656037UL;
            for(int h=0;h<4096;h++){
                int v=r[h]&(2*q-1);
                if(v==0)continue;
                bits|=v;
                support=unchecked((support^(uint)h)*1099511628211UL);
                errors++;
            }
            modulus=bits&-bits;
            if(modulus<2)throw new InvalidDataException("Scaled binary invariant lost");
            return errors;
        }

        private static void Retain(Lane lane,Elite child)
        {
            var pool=lane.Deleted;
            // Limit clones with the same residual support while allowing
            // different binary derivatives on the same set of defects.
            int same=0,last=-1;
            for(int i=0;i<pool.Count;i++){
                if(pool[i].Support!=child.Support)continue;
                if(pool[i].Data.AsSpan().SequenceEqual(child.Data))return;
                same++;
                last=i;
            }
            int victim=same>=2?last:pool.Count==Capacity?pool.Count-1:-1;
            if(victim>=0){
                var worst=pool[victim];
                if(child.Errors>worst.Errors || child.Errors==worst.Errors && child.Modulus<worst.Modulus)return;
                pool.RemoveAt(victim);
            }
            int pos=pool.FindIndex(e=>e.Errors>child.Errors || e.Errors==child.Errors && e.Modulus<child.Modulus);
            pool.Insert(pos<0?pool.Count:pos,child);
            lane.Admissions++;
        }

        internal static (int[]? Proof,double Reward) Collect(Lane lane,int rank,int q,Batch batch,int seed)
        {
            int n=rank*48;
            lane.Turns++;
            lane.Trials+=batch.Plan.Length;
            lane.Deletions+=batch.Cuts;
            lane.Templates+=batch.Templates;
            lane.Reused+=batch.Reused;
            double reward=0;
            for(int i=0;i<batch.Scores.Length;i++){
                int score=batch.Scores[i];
                if(score==4097)continue;
                bool cut=i<batch.Cuts;
                if(score>0 && (cut?lane.Deleted.Count==Capacity && score>lane.Deleted[^1].Errors:score>=lane.Best))continue;
                var row=batch.Data.AsSpan(n*i,n);
                int[] values=new int[n];
                for(int k=0;k<n;k++)values[k]=row[k];
                lane.Replayed++;
                if(Inspect(values,q,out ulong support,out int m)!=score)
                    throw new InvalidDataException("Scaled CUDA replay mismatch");
                bool full=HasProducts(values);
                if(!full){
                    if(score!=0)continue;
                    values=values.Chunk(48).Where(HasProducts).SelectMany(t=>t).ToArray();
                    if(values.Length==0)throw new InvalidDataException("Empty scaled sum");
                }
                if(cut){
                    if(full)Retain(lane,new(MemoryMarshal.AsBytes(row).ToArray(),score,support,m));
                    if(score<lane.DeletionBest){
                        if(lane.DeletionBest!=4097){lane.Improvements++;reward+=.25;}
                        lane.DeletionBest=score;
                    }
                }
                else if(score<lane.Best){
                    if(lane.Best!=4097){lane.Improvements++;reward+=.25;}
                    lane.Best=score;
                    if(full)lane.Parent=values;
                }
                if(score==0)Enqueue(lane,values,2*q,q);
            }
            // Spend one digit per visit. Occasionally try the full joint
            // Jacobian on a retained near miss as well.
            if(lane.Pending.Count==0 && lane.Deleted.Count>0 && lane.Turns%8==0){
                var parent=lane.Deleted[(int)((lane.Turns/8-1)%lane.Deleted.Count)];
                if(parent.Modulus<2*q)
                    Enqueue(lane,Array.ConvertAll(parent.Data,b=>(int)(sbyte)b),parent.Modulus,q);
            }
            long before=lane.Digits;
            var proof=Advance(lane,q,seed);
            return (proof,reward+(lane.Digits>before?.25:0));
        }
    }
}
