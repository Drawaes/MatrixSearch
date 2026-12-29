using Microsoft.Data.Sqlite;

internal static partial class RankGpu
{
    internal sealed record ArchiveMark(string Id, long Rows);
    internal sealed partial class Progress
    {
        internal StartIndex? Index;
        internal List<(string File, ArchiveMark Mark)> Imports = [];
        public long Archived { get; set; }
    }

    // Rows are append-only across rounds. A durable checkpoint owns exactly
    // the prefix through its last committed row, including after a worker crash.
    internal sealed class StartIndex : IDisposable
    {
        private readonly SqliteConnection db;
        private readonly SqliteCommand add;
        private SqliteTransaction? transaction;
        private SqliteCommand? restriction;
        private SqliteCommand? lookupRestriction;
        private readonly string id;
        private long rows;
        internal ArchiveMark Mark => new(id, rows);
        internal const string FileName = "starts.sqlite";

        private SqliteCommand Command(string sql)
        {
            SqliteCommand cmd = db.CreateCommand();
            cmd.Transaction = transaction;
            cmd.CommandText = sql;
            return cmd;
        }

        private long LastRow()
        {
            using var cmd = Command("SELECT IFNULL(MAX(rowid),0) FROM seen");
            return (long)cmd.ExecuteScalar()!;
        }

        private void Execute(string sql)
        {
            using var cmd = Command(sql);
            cmd.ExecuteNonQuery();
        }

        private static string ConnectionString(string path, SqliteOpenMode mode) =>
            new SqliteConnectionStringBuilder { DataSource = path, Mode = mode, Pooling = false }.ToString();

        internal StartIndex(string directory, ArchiveMark? mark, int[] ranks, Progress[] history)
        {
            string path = Path.Combine(directory, FileName);
            if (mark != null && !File.Exists(path))
                throw new InvalidDataException("Missing starts.sqlite. Copy the matching database alongside checkpoint.json.");
            bool existing = File.Exists(path);
            string marker = path + ".import";
            if (existing && mark == null && !File.Exists(marker))
                throw new InvalidDataException("This checkpoint has no reference to the existing starts.sqlite");
            db = new(ConnectionString(path, existing ? SqliteOpenMode.ReadWrite : SqliteOpenMode.ReadWriteCreate));
            add = db.CreateCommand();
            try
            {
                db.Open();
                Execute("PRAGMA journal_mode=WAL; PRAGMA cache_size=-32768; PRAGMA synchronous=FULL; PRAGMA temp_store=MEMORY");
                if (!existing)
                {
                    id = Guid.NewGuid().ToString("N");
                    File.WriteAllText(marker, id);
                    Execute("BEGIN; CREATE TABLE identity(id TEXT NOT NULL); CREATE TABLE seen(rank INTEGER NOT NULL, key INTEGER NOT NULL, UNIQUE(rank,key));" +
                        $"INSERT INTO identity VALUES('{id}'); COMMIT");
                }
                else
                {
                    using var identity = Command("SELECT id FROM identity");
                    id = (string)identity.ExecuteScalar()!;
                    if (mark == null && File.ReadAllText(marker) != id)
                        throw new InvalidDataException("Unexpected fingerprint database during import");
                    if (mark != null && (id != mark.Id || mark.Rows < 0 || LastRow() < mark.Rows))
                        throw new InvalidDataException("Fingerprint database does not match the checkpoint");
                }
                add.CommandText = "INSERT OR IGNORE INTO seen(rank,key) VALUES($rank,$key)";
                add.Parameters.Add("$rank", SqliteType.Integer);
                add.Parameters.Add("$key", SqliteType.Integer);
                add.Prepare();
                rows = mark?.Rows ?? 0;
                if (mark != null && history.Sum(h => h.Archived) != rows)
                    throw new InvalidDataException("Inconsistent fingerprint counts");
                Begin();
                // Retire only the prefix recorded by the restored checkpoint.
                if (history.FirstOrDefault()?.Core is { } plan)
                {
                    long limit = (plan.Two?.Covered ?? 0) + plan.FreezeRoutes.Sum(t => t.Covered) + plan.Sums.Covered + plan.Extensions.Results.Covered + plan.Repair.Covered;
                    Execute("CREATE TABLE IF NOT EXISTS restrictions_v4(key BLOB UNIQUE NOT NULL, evidence BLOB)");
                    Execute($"DELETE FROM restrictions_v4 WHERE rowid>{limit}");
                    using var last = Command("SELECT IFNULL(MAX(rowid),0) FROM restrictions_v4");
                    if ((long)last.ExecuteScalar()! != limit)
                        throw new InvalidDataException("Incomplete restriction index");
                    restriction = Command("INSERT OR IGNORE INTO restrictions_v4(key) VALUES($k)");
                    restriction.Parameters.Add("$k", SqliteType.Blob);
                }
                // An interrupted first import can leave the legacy JSON alongside our new index.
                Execute($"DELETE FROM seen WHERE rowid > {rows}");
                for (int slot = 0; slot < history.Length; slot++)
                {
                    Progress h = history[slot];
                    h.Index = this;
                    if (mark == null)
                        h.Archived = 0;
                    foreach (ulong key in h.Tested)
                        if (Insert(ranks[slot], key))
                            h.Archived++;
                    h.Tested = [];
                    foreach (var (file, source) in h.Imports)
                        h.Archived += CopyRank(file, source, ranks[slot]);
                    h.Imports.Clear();
                }
                Commit();
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private long CopyRank(string file, ArchiveMark mark, int rank)
        {
            using var source = new SqliteConnection(ConnectionString(file, SqliteOpenMode.ReadOnly));
            source.Open();
            using var cmd = source.CreateCommand();
            cmd.CommandText = "SELECT id FROM identity WHERE (SELECT IFNULL(MAX(rowid),0) FROM seen) >= $last";
            cmd.Parameters.AddWithValue("$last", mark.Rows);
            if (cmd.ExecuteScalar() as string != mark.Id)
                throw new InvalidDataException("Mismatched warm-start archive");
            cmd.CommandText = "SELECT key FROM seen WHERE rank=$rank AND rowid <= $last";
            cmd.Parameters.AddWithValue("$rank", rank);
            using var reader = cmd.ExecuteReader();
            long added = 0;
            while (reader.Read())
                if (Insert(rank, unchecked((ulong)reader.GetInt64(0))))
                    added++;
            return added;
        }

        private void Begin()
        {
            transaction = db.BeginTransaction();
            add.Transaction = transaction;
        }

        internal bool Insert(int rank, ulong key)
        {
            if (transaction == null)
                Begin();
            add.Parameters[0].Value = rank;
            add.Parameters[1].Value = unchecked((long)key);
            return add.ExecuteNonQuery() != 0;
        }

        internal bool KnownRestriction(byte[] key)
        {
            if (transaction == null)
                Begin();
            if (lookupRestriction == null)
            {
                lookupRestriction = Command("SELECT 1 FROM restrictions_v4 WHERE key=$k");
                lookupRestriction.Parameters.Add("$k", SqliteType.Blob);
            }
            lookupRestriction.Transaction = transaction;
            lookupRestriction.Parameters[0].Value = key;
            return lookupRestriction.ExecuteScalar() != null;
        }

        internal bool Admit(byte[] key)
        {
            if (restriction == null)
                throw new InvalidOperationException("Missing restriction index");
            if (transaction == null)
                Begin();
            restriction.Transaction = transaction;
            restriction.Parameters[0].Value = key;
            return restriction.ExecuteNonQuery() != 0;
        }

        internal void Witness(byte[] key, byte[] evidence)
        {
            using var save = Command("UPDATE restrictions_v4 SET evidence=$e WHERE key=$k");
            save.Parameters.AddWithValue("$e", evidence);
            save.Parameters.AddWithValue("$k", key);
            if (save.ExecuteNonQuery() != 1)
                throw new InvalidDataException("Missing restriction");
        }

        internal void Commit()
        {
            if (transaction == null)
                return;
            rows = LastRow();
            transaction.Commit();
            transaction.Dispose();
            transaction = null;
            add.Transaction = null;
        }

        public void Dispose()
        {
            lookupRestriction?.Dispose();
            restriction?.Dispose();
            add.Dispose();
            transaction?.Dispose();
            db.Dispose();
        }
    }
}
