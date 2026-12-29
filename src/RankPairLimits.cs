using System.Security.Cryptography;

internal static partial class RankGpu
{
    // Encoded prime, axis, then twelve (b,c) pairs. Every six-subset
    // was excluded in results/analytic/leaders/summary.json. Recheck
    // these inputs with rank-analytic --certified --keep 6.
    private static readonly Lazy<AnchorCase[]> CertifiedAnchors = new(() =>
    {
        string[] data = [
            "31100000002211212100100000122000111221100000021221000001001010100110201100011200110002110000002001101021000110000100000010010000100100000121111100221221010000122101000201122201210000002101020100",
            "31021000000002001001110000002201110110100010022210222201000010000011101100100000000220001010110010000100100022001120122010010010210210000100000100211012110100100021012211010000000220002122100100",
            "31100000002211212100100000122000111001000000112121122110000002122100000100101010010002110000002001000000100100001001000001211111002022200100000021010000110222101100000021010201000100222110001001",
            "31021000000002001001110000002201110110100010022210222201000010000011101100100000000220001010110010021000010000010000020101000002010100020122022211020202010102001002200021221001000102012101100100",
            "32100000002102002100100000120000212210000020200110122000102022102110022210010120012210000100002101101010011211010100002001020212212010011100021001002201110200000122112121121000010002122102000021",
            "32100000002102002100100000120000212210000010102021122000102022102110022210010120011120000100002101101010011211010100002001020212212010011100021001002201110200000122112121121000010002122102000021",
            "32100000002102002100100000120000210001000010000000222110100002020110021010111210011002221001012001101010011211010100002001020212210022011102000001122200210002021022112121121000010002122102000021",
            "32100000002102002100100000120000211002221001012001221000012021001110101001121101010000200102021221000002010002100120100011101001000022011102000001020000210000021022112121121000010002122102000021",
            "51100000004211414100100000233000210111000030301401022110001004241032211000000414410000010010101001000411000000400100000010010000100300000141113100041000012130010004000021421001000000004101040100",
            "51041000000004001001110000003302210110100010042410322110000004144124440100001000003110110010000000002411001440301000441100000434410440001010110010041000010000010003114401411131000440004142100100",
            "51041000000004001001110000003302210110100010042410244401000010000031101100100000000004110000004001000000103400402100400010233000210440001010110010000003101010100104100001000001000440004142100100",
            "51001000002330002104100000000400100111000000330221011010001004241024440100001000003110110010000000000141001010100100000010242030410440001010110010000144102020300104100001000001000440004142100100",
            "52100000004104004100100000140000414031100000001000010401003440002110110010130010000004001020021000100424100101200110101001143103010000400104043241003302210400000142114141143000010004144104000041",
            "52100000004104004100100000140000410104010034400021101100103400100000040010200210004023201000001000100424100101200110101001143103010000400104043241003302210400000142114141143000010004144104000041",
            "52100000004104004100100000140000410104010034403021311121000000100010110010130010000004001020021000100424100101200110101001143103010000400104043241003302210400000142114141143000010004144104000041",
            "52100000004104004100100000140000410104010034400021101100101300100000040010100100001023401000001000100424100101200110101001143103010000400104043241003302210400000142114141143000010004144104000041",
        ];
        foreach (int p in new[] { 3, 5 })
        {
            string expected = p == 3 ? "7874394ADA4403D68EA720B0C5EFDB6F9D5C87A081E86AD1E37CBB14E7418EC4" :
                "07EB8B1F44187DF99B89A0AFEFCD6908A7F4503EDFA5E1EF6C2154D25590F5FB";
            var target = Array.ConvertAll(FieldTarget(p), x => (byte)x);
            if (Convert.ToHexString(SHA256.HashData(target)) != expected)
                throw new InvalidDataException("Pair exclusions require the certified core tensor");
        }
        return data.Select((s, i) => new AnchorCase(s[0] - '0', s[1] - '0',
            s[2..].Select(z => z - '0').ToArray(), $"certified-{i}")).ToArray();
    });

    private sealed class PairLimits
    {
        public readonly int[][][] Leaders;
        private readonly (int[] Vector, int Mask)[] directions;
        private readonly int p;
        public PairLimits(int prime, int axis)
        {
            p = prime;
            Leaders = CertifiedAnchors.Value.Where(s => s.Prime == p && s.Axis == axis)
                .Select(s => s.Pairs.Chunk(16).ToArray()).ToArray();
            var unique = new Dictionary<(int, int), (int[] Vector, int Mask)>();
            for (int i = 0; i < Leaders.Length; i++)
            {
                var pairs = Leaders[i];
                if (pairs.Length != 12 || RankPairEquations.Independent(pairs.Select(t => PairVector(t, p)), p).Length != 12)
                    throw new InvalidDataException("Dependent exclusion directions");
                foreach (var t in pairs)
                {
                    var key = (ProjectiveCode(t.AsSpan(0, 8), p), ProjectiveCode(t.AsSpan(8, 8), p));
                    unique[key] = (PairVector(t, p), unique.GetValueOrDefault(key).Mask | (1 << i));
                }
            }
            directions = unique.Values.ToArray();
        }

        // A successful fit spans the slices by products in Y. Since all
        // other generators of Y are rank one, Y itself would have a
        // rank-one basis. Six directions of one leader forbid that basis.
        // Only call for spaces generated by the target slices and products.
        public bool Excludes(PairSpan space)
        {
            if (Leaders.Length == 0 || space.Rows.Count > 15)
                return false;
            Span<int> counts = stackalloc int[Leaders.Length];
            counts.Clear();
            foreach (var (v, mask) in directions)
            {
                if (!space.ContainsDirection(v))
                    continue;
                for (int bits = mask; bits != 0; bits &= bits - 1)
                    if (++counts[System.Numerics.BitOperations.TrailingZeroCount((uint)bits)] == 6)
                        return true;
            }
            return false;
        }

        public bool ExcludesSeed(SpaceProblem problem, SpaceSeed seed)
        {
            if (Leaders.Length == 0)
                return false;
            var span = new PairSpan(p);
            foreach (var s in problem.Slices)
                span.Add(s);
            foreach (var pair in seed.Pairs.Chunk(16))
                span.Add(PairVector(pair, p));
            return Excludes(span);
        }

        public SpaceBatch Rebuild(SpaceProblem problem, SpaceSeed[] parents, Random rng)
        {
            // Use a few recovered directions and refactor a fresh contraction
            // to supply new ones. The complete span is still tested afterwards.
            int[][] source;
            if (parents.Length > 0 && rng.Next(2) == 0)
            {
                var parent = parents[rng.Next(parents.Length)];
                source = parent.Partial is { Length: > 0 } f ?
                    f.Chunk(24).Select(t => Enumerable.Range(0, 16)
                        .Select(j => t[(8 * (problem.Axis + 1) + j) % 24]).ToArray()).ToArray() :
                    parent.Pairs.Chunk(16).ToArray();
            }
            else
                source = Leaders[rng.Next(Leaders.Length)].ToArray();
            rng.Shuffle(source);
            var fresh = SplitSlice(problem, rng);
            rng.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(fresh));
            return ExtendSpace(problem, 15, source.Take(rng.Next(2, 6)).Concat(fresh), rng);
        }
    }

    private static readonly Lazy<PairLimits[]> SpaceLimits = new(() => SpaceProblems.Value
        .Select(t => new PairLimits(t.P, t.Axis)).ToArray());

    private static CorePlan RefreshSpacePool(CorePlan plan)
    {
        if (plan.Spaces is not { Pool: { } pool } s)
            return plan;
        var active = pool.Where(seed =>
        {
            int slot = (seed.P == 3 ? 0 : 3) + seed.Axis;
            return !SpaceLimits.Value[slot].ExcludesSeed(SpaceProblems.Value[slot], seed);
        }).ToArray();
        return plan with { Spaces = s with { Pool = active, Retired = s.Retired + pool.Length - active.Length } };
    }
}
