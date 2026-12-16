//! SQLite database engine owned by `frigate-core`.
//!
//! Serializes all writes through a single `rusqlite::Connection` protected by
//! a `Mutex`, runs the frozen 43-migration SQL chain on startup, registers the
//! linear-time `REGEXP` UDF, and optionally loads `sqlite-vec` (`vec0`).

pub mod embeddings;
pub mod migrations;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use regex::Regex;
use rusqlite::functions::FunctionFlags;
use rusqlite::{Connection, OpenFlags};

/// Default path to the `sqlite-vec` extension (platform suffix resolved by SQLite).
pub const DEFAULT_SQLITE_VEC_PATH: &str = "/usr/local/lib/vec0";

/// WAL size threshold above which `RecordingCleanup` triggers `wal_checkpoint(TRUNCATE)`.
pub const MAX_WAL_SIZE_MB: f64 = 10.0;

/// Two weeks in seconds for periodic `VACUUM`.
const TWO_WEEKS_SECS: u64 = 14 * 24 * 60 * 60;

#[derive(Clone)]
pub struct CoreDb {
    path: PathBuf,
    conn: Arc<Mutex<Connection>>,
    vec_loaded: bool,
}

impl CoreDb {
    /// Open `db_path`, run pending migrations (creating `backup.db` when
    /// upgrading an existing DB), run bi-weekly `VACUUM` if due, apply runtime
    /// pragmas, register `REGEXP`, and attempt to load `sqlite-vec`.
    pub fn open(
        db_path: impl AsRef<Path>,
        enabled_cameras: usize,
        sqlite_vec_path: Option<&str>,
        run_vacuum_check: bool,
    ) -> Result<Self, String> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create db parent dir {}: {e}", parent.display()))?;
        }

        let mut conn = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
        )
        .map_err(|e| format!("open sqlite {}: {e}", db_path.display()))?;

        let timeout_secs = (enabled_cameras as u64 * 10).max(60);
        conn.busy_timeout(Duration::from_secs(timeout_secs))
            .map_err(|e| format!("set busy_timeout: {e}"))?;

        // Run migrations (with backup if upgrading an existing DB)
        migrations::run_migrations(&mut conn, &db_path)?;

        // Periodic bi-weekly VACUUM check (matches frigate/app.py:init_database)
        if run_vacuum_check && let Some(parent) = db_path.parent() {
            maybe_run_vacuum(&conn, parent);
        }

        // Apply Frigate runtime pragmas
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA auto_vacuum = FULL;
             PRAGMA cache_size = -512000;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = OFF;",
        )
        .map_err(|e| format!("apply sqlite pragmas: {e}"))?;

        register_regexp_udf(&conn)?;
        let vec_loaded = try_load_sqlite_vec(&conn, sqlite_vec_path);

        crate::ownership::chown_db_files(&db_path);

        Ok(Self {
            path: db_path,
            conn: Arc::new(Mutex::new(conn)),
            vec_loaded,
        })
    }

    /// Open an in-memory SQLite DB with all 43 migrations applied (for unit tests).
    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self, String> {
        let mut conn = Connection::open_in_memory().map_err(|e| e.to_string())?;
        migrations::run_migrations(&mut conn, Path::new(":memory:"))?;
        conn.execute_batch("PRAGMA foreign_keys = OFF;")
            .map_err(|e| e.to_string())?;
        register_regexp_udf(&conn)?;
        Ok(Self {
            path: PathBuf::from(":memory:"),
            conn: Arc::new(Mutex::new(conn)),
            vec_loaded: false,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn vec_loaded(&self) -> bool {
        self.vec_loaded
    }

    pub fn lock(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap()
    }

    /// Execute a closure with exclusive access to the SQLite connection.
    pub fn with_conn<T>(&self, f: impl FnOnce(&mut Connection) -> T) -> T {
        let mut guard = self.conn.lock().unwrap();
        f(&mut guard)
    }

    /// Execute a fallible `rusqlite` closure with exclusive access to the SQLite connection.
    pub fn query<T>(
        &self,
        f: impl FnOnce(&mut Connection) -> rusqlite::Result<T>,
    ) -> rusqlite::Result<T> {
        let mut guard = self.conn.lock().unwrap();
        f(&mut guard)
    }

    /// Close dangling events left open from a previous process crash.
    pub fn close_dangling_events_on_startup(&self) -> Result<usize, String> {
        let conn = self.lock();
        conn.execute(
            "UPDATE event SET end_time = start_time + 30 WHERE end_time IS NULL",
            [],
        )
        .map_err(|e| format!("close dangling events: {e}"))
    }

    /// Close ongoing review segments on startup or shutdown.
    pub fn clear_ongoing_review_segments(&self, now_ts: f64) -> Result<usize, String> {
        let conn = self.lock();
        conn.execute(
            "UPDATE reviewsegment SET end_time = ?1 WHERE end_time IS NULL",
            [now_ts],
        )
        .map_err(|e| format!("clear ongoing review segments: {e}"))
    }

    /// Close open events and review segments during clean shutdown before recording flush.
    pub fn close_open_rows_on_shutdown(&self, now_ts: f64) -> Result<(), String> {
        let conn = self.lock();
        conn.execute(
            "UPDATE event SET end_time = ?1, has_snapshot = 0 WHERE end_time IS NULL",
            [now_ts],
        )
        .map_err(|e| format!("close open events on shutdown: {e}"))?;
        conn.execute(
            "UPDATE reviewsegment SET end_time = ?1 WHERE end_time IS NULL",
            [now_ts],
        )
        .map_err(|e| format!("close open review segments on shutdown: {e}"))?;
        Ok(())
    }

    /// Checkpoint and truncate WAL if `{db_path}-wal` exceeds 10 MB.
    pub fn truncate_wal_if_large(&self) -> bool {
        let wal_path = PathBuf::from(format!("{}-wal", self.path.display()));
        let Ok(meta) = fs::metadata(&wal_path) else {
            return false;
        };
        let size_mb = meta.len() as f64 / (1024.0 * 1024.0);
        if size_mb <= MAX_WAL_SIZE_MB {
            return false;
        }
        let conn = self.lock();
        match conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);") {
            Ok(()) => {
                crate::info!("Truncated SQLite WAL (was {size_mb:.1} MB)");
                true
            }
            Err(e) => {
                crate::warning!("Failed to truncate SQLite WAL: {e}");
                false
            }
        }
    }
}

fn register_regexp_udf(conn: &Connection) -> Result<(), String> {
    conn.create_scalar_function(
        "REGEXP",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let expr: Option<String> = ctx.get(0)?;
            let item: Option<String> = ctx.get(1)?;
            let (Some(expr), Some(item)) = (expr, item) else {
                return Ok(false);
            };
            match Regex::new(&expr) {
                Ok(re) => Ok(re.is_match(&item)),
                Err(_) => Ok(false),
            }
        },
    )
    .map_err(|e| format!("register REGEXP udf: {e}"))
}

fn try_load_sqlite_vec(conn: &Connection, sqlite_vec_path: Option<&str>) -> bool {
    let vec_path = sqlite_vec_path.unwrap_or(DEFAULT_SQLITE_VEC_PATH);
    let res = unsafe {
        let _ = conn.load_extension_enable();
        let r = conn.load_extension(vec_path, None::<&str>);
        let _ = conn.load_extension_disable();
        r
    };
    match res {
        Ok(()) => {
            crate::info!("Loaded sqlite-vec extension from {vec_path}");
            true
        }
        Err(e) => {
            crate::warning!("Unable to load sqlite-vec extension from {vec_path}: {e}");
            false
        }
    }
}

fn maybe_run_vacuum(conn: &Connection, config_dir: &Path) {
    let marker = config_dir.join(".vacuum");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let needs_vacuum = match fs::read_to_string(&marker) {
        Ok(raw) => match raw.trim().parse::<f64>() {
            Ok(ts) => (ts.round() as u64) < now.saturating_sub(TWO_WEEKS_SECS),
            Err(_) => true,
        },
        Err(_) => true,
    };

    if needs_vacuum {
        crate::info!("Running periodic SQLite VACUUM");
        if let Err(e) = conn.execute_batch("VACUUM;") {
            crate::warning!("SQLite VACUUM failed: {e}");
            return;
        }
        let _ = fs::write(&marker, format!("{now}"));
    }
}

pub fn now_unix_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// Generate a Frigate-format `{unix_ts}-{6_alnum}` unique ID.
pub fn generate_frigate_id(ts: f64) -> String {
    use rand::RngExt;
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut rng = rand::rng();
    let suffix: String = (0..6)
        .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
        .collect();
    format!("{ts}-{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regexp_udf_matches_and_handles_null_and_invalid_regex() {
        let db = CoreDb::open_in_memory().unwrap();
        let conn = db.lock();
        let ok: bool = conn
            .query_row("SELECT 'ABC-123' REGEXP '^[A-Z]+-[0-9]+$'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert!(ok);
        let no: bool = conn
            .query_row("SELECT 'abc' REGEXP '^[0-9]+$'", [], |r| r.get(0))
            .unwrap();
        assert!(!no);
        let null_item: bool = conn
            .query_row("SELECT NULL REGEXP '.*'", [], |r| r.get(0))
            .unwrap();
        assert!(!null_item);
        let bad_re: bool = conn
            .query_row("SELECT 'abc' REGEXP '[unclosed'", [], |r| r.get(0))
            .unwrap();
        assert!(!bad_re);
    }
}
