using System.IO.Compression;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        // Read only. No graph databases or live workers are opened.
        internal static void ResumeField(string path)
        {
            using var stream = File.OpenRead(path);
            using var doc = JsonDocument.Parse(stream);
            using var state = doc.RootElement.GetProperty("Live").Deserialize<LiveState>()!;
            var d = state.Defect;
            d.ImportStarts();
            var pool = d.Pool(7,47);
            int before = pool.Archive.Length;
            Require(before is >0 and <=24 && state.Repairs.Length == 4 && pool.Starts.Length >= 4, "field checkpoint");
            int alternates=state.Alternate.Count(c=>c!=null);
            state.UpgradeScheduler();
            Require(state.Device.Length==18 && state.Batches.Length==18 && state.Allocation.Targets.Length==9 &&
                Math.Abs(state.Allocation.Targets.Sum()-100)<1e-8,"scheduler resume");
            Console.WriteLine($"Alternate donors {alternates} to {state.Alternate.Count(c=>c!=null)}");
            state.ImportOrbits();
            Console.WriteLine("Islands " + string.Join(", ",pool.StartNames.Zip(pool.Starts,(a,b)=>a+"="+b.Errors)));
            foreach(var lane in state.Modular.Lanes.Where(l=>l.P==7 && l.Rank==47 && l.BestErrors<=20))
                Require(pool.StartNames.Contains("orbit/"+lane.Name),"missing orbit "+lane.Name);
            long independent = pool.IndependentWindows;
            long[] previousWidths=pool.WidthTrials.ToArray();
            var initial = pool.Starts.Select(e=>e.Errors).ToArray();
            long windows = pool.WindowTrials;
            // Exercise one complete nonlinear turn on a copy of the bank.
            pool.Steps += (16 - pool.Steps%16)%16;
            for (int i = 0; i < 4; i++)
            {
                d.Step(7, 47, 770+i, 8192);
                d.FinishSelection();
            }
            Require(pool.WindowTrials > windows && pool.IndependentTrials > 0 &&
                pool.IndependentWindows == independent+4 && pool.Witnesses > 0, "live field routes");
            Require(pool.Archive.DistinctBy(e => Convert.ToBase64String(CanonicalProducts(e.Factors,7))).Count() ==
                pool.Archive.Length, "live gauge duplicates");
            foreach (var e in pool.Archive) Validate(e,7);
            foreach (var e in pool.Starts) Require(FieldResidual(Expand(e.Factors),7).Count(v=>v!=0)==e.Errors,"protected score");
            foreach(int rank in new[]{47,46})
            {
                var bank=d.Pool(7,rank);
                int k = Array.IndexOf(bank.StartNames,"orbit/Split");
                var lane=state.PrimeLanes.Single(l=>l.P==7 && l.Rank==rank && l.Origin=="orbit/Split");
                var start=k>=0 ? bank.Starts[k] : Inspect(Pack(lane.Best),lane.Errors,[],7);
                Console.WriteLine($"Split original {lane.OrbitErrors}, after basis {lane.BasisErrors}");
                Require(lane.BasisErrors<=lane.OrbitErrors,"basis regression");
                using var client=new LiveSatClient();
                var repaired=client.Repair(Expand(start.Factors),7,479,300);
                int errors=FieldResidual(repaired,7).Count(v=>v!=0);
                Require(errors<=start.Errors,"orbit SAT replay");
                if (k>=0 && HasProducts(repaired)) d.ReturnStart(k,repaired,errors);
                var child=Inspect(Pack(repaired),errors,[],7);
                Console.WriteLine($"Rank {rank} Split SAT control {start.Errors} to {errors}, ranks {string.Join(',',child.ResidualRanks)}");
            }
            Require(pool.WidthTrials.Zip(previousWidths,(now,was)=>now>was).All(v=>v),"window rotation");
            Require(pool.Starts.Zip(initial,(e,a)=>e.Errors<=a).All(v=>v),"lost protected start");
            Console.WriteLine("After " + string.Join(",",pool.Starts.Select(e=>e.Errors))+
                " screened "+string.Join(",",pool.WidthRejected)+" tested "+string.Join(",",pool.WidthTrials)+
                " bundles "+string.Join(",",pool.BundleClears));
            SameState(Clone(d), d, "restored field checkpoint");
            // A fully occupied tiny batch has no space for a window.
            d.Step(7, 47, 991, 1);
            d.FinishSelection();
            Require(pool.IndependentWindows == independent+4, "unexpected tiny-batch window");
            for (int i = 1; i <= 2; i++)
            {
                var lane = state.Scaled.Lanes[i];
                int q = 2 << i;
                for (int j = 0; j < 16; j++) LiveScaled.RevisitDeep(lane,q,177+j);
                Require(lane.Pending.All(n => LiveScaled.Residual(n.X,q,n.Modulus).All(v => v == 0)),
                    "failed deep replay");
                Console.WriteLine($"Reopened q={q}, trials={lane.DeepTrials}, cleared={lane.DeepCleared}, fibre={lane.DeepFiberCleared}, relifts={lane.DeepRelifts}.");
            }
            Console.WriteLine($"Checkpoint {before} retained, {pool.Archive.Length} after, " +
                $"{pool.WindowTrials-windows} windows, {pool.IndependentTrials} independent trials.");
        }

        internal static void FieldControls()
        {
            using var zip = ZipFile.OpenRead("proofs/Matrix-rank47-field-run.zip");
            using var file = zip.GetEntry("f7.json")!.Open();
            using var doc = JsonDocument.Parse(file);
            var archive = doc.RootElement.GetProperty("pool").EnumerateArray().Select(row =>
            {
                var f = row.GetProperty("Factors").GetBytesFromBase64();
                var defects = Enumerable.Range(0,3).Select(a => RankSpanProjection.Axis(Expand(f),7,a,new Random(47))).ToArray();
                return Inspect(f, row.GetProperty("Errors").GetInt32(), defects, 7);
            }).ToArray();
            var pool = new Population(7, 47);
            pool.Archive = Survivors(pool, archive);
            Require(archive.Length == 19 && pool.GaugeDuplicates == 10 && pool.Archive.Length is >= 2 and < 9, "F7 duplicates");
            Require(pool.Archive[0].Trap && !pool.Archive[1].Trap && pool.Archive[1].Demoted &&
                Neighbours(CanonicalProducts(archive[0].Factors, 7), CanonicalProducts(archive[8].Factors, 7)), "split deletion");
            var left = CanonicalProducts(archive[0].Factors,7).Chunk(Width).Select(x=>Convert.ToBase64String(x)).ToList();
            int shared = CanonicalProducts(archive[8].Factors,7).Chunk(Width).Count(x=>left.Remove(Convert.ToBase64String(x)));
            Require(shared == 46, "shared products");
            var rng = new Random(47);
            foreach (var e in pool.Archive.Take(2))
            {
                var w = Witness(e, 7, 0, out int rank);
                Require(rank == (e.Errors == 2 ? 2125 : 2127) && w != null && Pairing(e.Support, w, 7) != 0, "F7 obstruction");
                for (int t = 0; t < e.Factors.Length; t += Width)
                for (int a = 0; a < 3; a++)
                for (int i = 0; i < 16; i++)
                {
                    int v = 0;
                    for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        v += e.Factors[t+16*((a+1)%3)+j] * e.Factors[t+16*((a+2)%3)+k] * w![Index47(a,i,16*j+k)];
                    Require(v % 7 == 0, "left null");
                }
                if (Nonlinear(pool, e, rng) is { } child)
                    Require(FieldResidual(Expand(child.Factors), 7).Count(v => v != 0) == child.Errors, "nonlinear delta");
            }
            Require(pool.WitnessCleared > 0, "coupled edits");
            var d = new LiveDefect();
            ExploreOnly(d, pool, 479, 2048);
            Require(pool.WindowTrials > 0, "F7 exploration");
            using var leaders = zip.GetEntry("leaders.json")!.Open();
            using var report = JsonDocument.Parse(leaders);
            var last = report.RootElement.EnumerateArray().Where(e => e.GetProperty("side").GetString() == "after");
            int matches = 0;
            foreach (var row in last)
            {
                var factors = row.GetProperty("factors").Deserialize<double[]>()!;
                var c = new Candidate(47,0,0,0,0,"control",Loss(factors),factors);
                double norm = NormRatio(factors);
                if (LiveState.LabProfile(c, norm)) matches++;
                var shear=factors.ToArray();
                for(int t=0;t<factors.Length;t+=Width)
                for(int k=0;k<4;k++)
                {
                    shear[t+k]+=factors[t+4+k];
                    shear[t+32+4*k+1]-=factors[t+32+4*k];
                }
                Require(LiveState.TraceProfile(factors).Zip(LiveState.TraceProfile(shear),
                    (u,v)=>Math.Abs(u-v)).Max()<1e-9,"linked basis changed trace");
                Require(!LiveState.LabProfile(c with { Loss = 0 }, norm), "finite solution penalized");
            }
            Require(matches == 10, "Lab leader profiles");
            d.ImportStarts();
            d.ImportStarts();
            var bank = d.Pool(7, 47);
            Require(bank.Starts.Length == 4 && bank.Pending.Count == 4 && bank.Starts[0].Errors == 48, "field seeds");
            var restored = JsonSerializer.Deserialize<LiveState>("""{"Repairs":[1,2,3],"RepairBest":[2,3,4],"RepairTies":[1,2,3],"TrapRepairs":[3,4,5]}""")!;
            Require(restored.Repairs is [1,2,3,0] && restored.RepairBest is [2,3,4,4097] &&
                restored.RepairTies.Length == 4 && restored.TrapRepairs.Length == 4, "SAT migration");
            restored.Dispose();
            RecentControls();
            var orbits = new LiveModularOrbit();
            foreach (int p in new[]{7,11,13})
            for (int i = 0; i < 5; i++)
                Require(orbits.Step(47, p, 47+i).Length == 47*Width, "modular orbit");
            Console.WriteLine($"F7 archive 19 -> {pool.Archive.Length}, {matches} Lab profiles, both Jacobian witnesses checked, " +
                $"{pool.WitnessCleared}/{pool.NonlinearTrials} edits cleared their bundle.");
        }
    }
}
