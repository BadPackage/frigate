//! SQLite + sqlite-vec database access for embeddings, events, triggers, and recordings.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use base64::Engine as _;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params, params_from_iter};
use serde_json::{Value, json};

pub const DEFAULT_SQLITE_VEC_PATH: &str = "/usr/local/lib/vec0";
pub const DEFAULT_CORE_COMMS_ENDPOINT: &str = "ipc:///tmp/cache/core_comms";

struct CoreDbWriter {
    ctx: zmq::Context,
    endpoint: String,
    sock: Mutex<Option<zmq::Socket>>,
}

impl CoreDbWriter {
    fn probe(endpoint: &str) -> bool {
        let ctx = zmq::Context::new();
        let Ok(sock) = ctx.socket(zmq::REQ) else {
            return false;
        };
        let _ = sock.set_linger(0);
        let _ = sock.set_rcvtimeo(250);
        let _ = sock.set_sndtimeo(250);
        if sock.connect(endpoint).is_err() {
            return false;
        }
        if sock.send(r#"["ping",{}]"#, 0).is_err() {
            return false;
        }
        let Ok(Ok(raw)) = sock.recv_string(0) else {
            return false;
        };
        serde_json::from_str::<Value>(&raw)
            .ok()
            .and_then(|v| v.get("ok").and_then(Value::as_bool))
            .unwrap_or(false)
    }

    fn new(endpoint: String) -> Self {
        Self {
            ctx: zmq::Context::new(),
            endpoint,
            sock: Mutex::new(None),
        }
    }

    fn connect(&self) -> Result<zmq::Socket, String> {
        let sock = self
            .ctx
            .socket(zmq::REQ)
            .map_err(|e| format!("core db REQ socket: {e}"))?;
        let _ = sock.set_linger(0);
        let _ = sock.set_rcvtimeo(10_000);
        let _ = sock.set_sndtimeo(5_000);
        sock.connect(&self.endpoint)
            .map_err(|e| format!("core db connect {}: {e}", self.endpoint))?;
        Ok(sock)
    }

    fn rpc(&self, op: &str, payload: Value) -> Result<Value, String> {
        let body = serde_json::to_string(&json!([op, payload]))
            .map_err(|e| format!("serialize core db rpc {op}: {e}"))?;
        let mut guard = self.sock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(self.connect()?);
        }
        let resp = if let Some(sock) = guard.as_ref() {
            match sock.send(&body, 0).and_then(|_| sock.recv_string(0)) {
                Ok(Ok(raw)) => Ok(raw),
                Ok(Err(_)) => Err(format!("non-utf8 reply for core db rpc {op}")),
                Err(e) => Err(format!("core db rpc {op} failed: {e}")),
            }
        } else {
            Err(format!("core db socket unavailable for {op}"))
        };
        let raw = match resp {
            Ok(s) => s,
            Err(e) => {
                *guard = None;
                return Err(e);
            }
        };
        let parsed: Value =
            serde_json::from_str(&raw).map_err(|e| format!("invalid core db reply {op}: {e}"))?;
        if parsed.get("ok").and_then(Value::as_bool) == Some(true) {
            Ok(parsed)
        } else {
            let err = parsed
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            Err(format!("core db rpc {op} error: {err}"))
        }
    }
}

#[derive(Clone, Debug)]
pub struct EventRow {
    pub id: String,
    pub camera: String,
    pub start_time: f64,
    pub end_time: Option<f64>,
    pub has_clip: bool,
    pub has_snapshot: bool,
    pub thumbnail: Option<String>,
    pub data: Value,
}

#[derive(Clone, Debug)]
pub struct TriggerRow {
    pub camera: String,
    pub name: String,
    pub trigger_type: String,
    pub data: String,
    pub threshold: f64,
    pub model: String,
    pub embedding: Option<Vec<u8>>,
    pub triggering_event_id: String,
    pub last_triggered: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct RecordingRow {
    pub path: String,
    pub start_time: f64,
    pub end_time: f64,
    pub duration: f64,
}

/// Thread-safe SQLite handle for the embeddings maintainer.
///
/// Uses WAL mode, `busy_timeout`, and a serialized `Mutex<Connection>` so live
/// embedding upserts and background reindexing never interleave a `vec0`
/// delete+insert pair.
pub struct EmbeddingsDb {
    conn: Mutex<Connection>,
    vec_loaded: bool,
    core_writer: Option<CoreDbWriter>,
    #[allow(dead_code)]
    path: PathBuf,
}

impl EmbeddingsDb {
    pub fn open(
        db_path: &Path,
        timeout_secs: u64,
        sqlite_vec_path: Option<&str>,
    ) -> Result<Self, String> {
        let core_endpoint = if std::env::var_os("FRIGATE_DETECTOR_DIRECT_DB").is_some() {
            None
        } else {
            let candidate = std::env::var("FRIGATE_CORE_COMMS")
                .unwrap_or_else(|_| DEFAULT_CORE_COMMS_ENDPOINT.to_string());
            if CoreDbWriter::probe(&candidate) {
                Some(candidate)
            } else {
                None
            }
        };
        Self::open_with_core_writer(db_path, timeout_secs, sqlite_vec_path, core_endpoint)
    }

    pub fn open_with_core_writer(
        db_path: &Path,
        timeout_secs: u64,
        sqlite_vec_path: Option<&str>,
        core_endpoint: Option<String>,
    ) -> Result<Self, String> {
        let (conn, core_writer) = if let Some(ep) = core_endpoint {
            // Core owns all SQLite writes; detector only reads under WAL.
            let conn = Connection::open_with_flags(
                db_path,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )
            .map_err(|e| {
                format!(
                    "failed to open read-only SQLite DB {}: {e}",
                    db_path.display()
                )
            })?;
            conn.busy_timeout(Duration::from_secs(timeout_secs.max(10)))
                .map_err(|e| format!("failed setting busy_timeout: {e}"))?;
            let _ = conn.execute_batch("PRAGMA cache_size = -32000;");
            crate::info!("Routing embedding SQLite writes through frigate-core at {ep}");
            (conn, Some(CoreDbWriter::new(ep)))
        } else {
            let conn = Connection::open(db_path)
                .map_err(|e| format!("failed to open SQLite DB {}: {e}", db_path.display()))?;
            Self::configure_conn(&conn, timeout_secs, sqlite_vec_path)?;
            (conn, None)
        };

        let vec_loaded = Self::try_load_vec(&conn, sqlite_vec_path);

        Ok(Self {
            conn: Mutex::new(conn),
            vec_loaded,
            core_writer,
            path: db_path.to_path_buf(),
        })
    }

    #[cfg(test)]
    pub fn open_in_memory(sqlite_vec_path: Option<&str>) -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("failed to open in-memory SQLite DB: {e}"))?;
        let vec_loaded = Self::try_load_vec(&conn, sqlite_vec_path);
        Ok(Self {
            conn: Mutex::new(conn),
            vec_loaded,
            core_writer: None,
            path: PathBuf::from(":memory:"),
        })
    }

    fn configure_conn(
        conn: &Connection,
        timeout_secs: u64,
        _sqlite_vec_path: Option<&str>,
    ) -> Result<(), String> {
        conn.busy_timeout(Duration::from_secs(timeout_secs.max(10)))
            .map_err(|e| format!("failed setting busy_timeout: {e}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA cache_size = -32000;
             PRAGMA synchronous = NORMAL;",
        )
        .map_err(|e| format!("failed configuring SQLite pragmas: {e}"))?;
        Ok(())
    }

    fn try_load_vec(conn: &Connection, sqlite_vec_path: Option<&str>) -> bool {
        let vec_path = sqlite_vec_path.unwrap_or(DEFAULT_SQLITE_VEC_PATH);
        let load_res = unsafe {
            let _ = conn.load_extension_enable();
            let res = conn.load_extension(vec_path, None::<&str>);
            let _ = conn.load_extension_disable();
            res
        };
        match load_res {
            Ok(()) => true,
            Err(err) => {
                crate::warning!("Unable to load sqlite-vec extension from {vec_path}: {err}");
                false
            }
        }
    }

    pub fn vec_loaded(&self) -> bool {
        self.vec_loaded
    }

    fn table_exists(conn: &Connection, table: &str) -> Result<bool, String> {
        let found: Option<String> = conn
            .query_row(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?1",
                params![table],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| format!("sqlite_master query failed: {e}"))?;
        Ok(found.is_some())
    }

    fn restore_vec_info_table(conn: &Connection, table: &str) -> Result<(), String> {
        let info_table = format!("{table}_info");
        if !Self::table_exists(conn, table)? || Self::table_exists(conn, &info_table)? {
            return Ok(());
        }
        conn.execute(
            &format!(r#"CREATE TABLE "{info_table}" (key TEXT PRIMARY KEY, value ANY)"#),
            [],
        )
        .map_err(|e| format!("failed restoring {info_table}: {e}"))?;
        Ok(())
    }

    pub fn create_embeddings_tables(&self) -> Result<(), String> {
        if let Some(core) = &self.core_writer {
            core.rpc("db_create_embeddings_tables", json!({}))?;
            return Ok(());
        }
        if !self.vec_loaded {
            return Err("sqlite-vec extension is not loaded".to_string());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vec_thumbnails USING vec0(
                id TEXT PRIMARY KEY,
                thumbnail_embedding FLOAT[768] distance_metric=cosine
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_descriptions USING vec0(
                id TEXT PRIMARY KEY,
                description_embedding FLOAT[768] distance_metric=cosine
            );",
        )
        .map_err(|e| format!("failed creating vec0 tables: {e}"))
    }

    pub fn drop_embeddings_tables(&self) -> Result<(), String> {
        if let Some(core) = &self.core_writer {
            core.rpc("db_drop_embeddings_tables", json!({}))?;
            return Ok(());
        }
        if !self.vec_loaded {
            return Err("sqlite-vec extension is not loaded".to_string());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        for table in ["vec_descriptions", "vec_thumbnails"] {
            Self::restore_vec_info_table(&conn, table)?;
            conn.execute(&format!("DROP TABLE IF EXISTS {table}"), [])
                .map_err(|e| format!("failed dropping {table}: {e}"))?;
        }
        Ok(())
    }

    /// Replace embeddings in a `vec0` virtual table (delete then insert under lock).
    pub fn upsert_embeddings(
        &self,
        table: &str,
        column: &str,
        items: &[(String, Vec<u8>)],
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        if let Some(core) = &self.core_writer {
            let encoded: Vec<Value> = items
                .iter()
                .map(|(id, blob)| {
                    json!([id, base64::engine::general_purpose::STANDARD.encode(blob)])
                })
                .collect();
            core.rpc(
                "db_upsert_embeddings",
                json!({
                    "table": table,
                    "column": column,
                    "items": encoded,
                }),
            )?;
            return Ok(());
        }
        if !self.vec_loaded {
            return Ok(());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let placeholders = vec!["?"; items.len()].join(",");
        let delete_sql = format!("DELETE FROM {table} WHERE id IN ({placeholders})");
        let ids: Vec<&str> = items.iter().map(|(id, _)| id.as_str()).collect();
        conn.execute(&delete_sql, params_from_iter(ids))
            .map_err(|e| format!("failed deleting existing rows from {table}: {e}"))?;

        let values = vec!["(?, ?)"; items.len()].join(", ");
        let insert_sql = format!("INSERT INTO {table}(id, {column}) VALUES {values}");
        let mut insert_params: Vec<rusqlite::types::Value> = Vec::with_capacity(items.len() * 2);
        for (id, blob) in items {
            insert_params.push(rusqlite::types::Value::Text(id.clone()));
            insert_params.push(rusqlite::types::Value::Blob(blob.clone()));
        }
        conn.execute(&insert_sql, params_from_iter(insert_params))
            .map_err(|e| format!("failed inserting rows into {table}: {e}"))?;
        Ok(())
    }

    pub fn get_embedding(
        &self,
        table: &str,
        column: &str,
        event_id: &str,
    ) -> Result<Option<Vec<u8>>, String> {
        if !self.vec_loaded {
            return Ok(None);
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let sql = format!("SELECT {column} FROM {table} WHERE id = ?1");
        conn.query_row(&sql, params![event_id], |row| row.get::<_, Vec<u8>>(0))
            .optional()
            .map_err(|e| format!("failed querying {table} for {event_id}: {e}"))
    }

    pub fn knn_search(
        &self,
        table: &str,
        column: &str,
        query_blob: &[u8],
        event_ids: Option<&[String]>,
        k: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        if !self.vec_loaded {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut sql =
            format!("SELECT id, distance FROM {table} WHERE {column} MATCH ? AND k = {k}");
        let mut query_params: Vec<rusqlite::types::Value> = Vec::new();
        query_params.push(rusqlite::types::Value::Blob(query_blob.to_vec()));

        if let Some(ids) = event_ids
            && !ids.is_empty()
        {
            let placeholders = vec!["?"; ids.len()].join(",");
            sql.push_str(&format!(" AND id IN ({placeholders})"));
            for id in ids {
                query_params.push(rusqlite::types::Value::Text(id.clone()));
            }
        }
        sql.push_str(" ORDER BY distance");

        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| format!("failed preparing KNN search on {table}: {e}"))?;
        let rows = stmt
            .query_map(params_from_iter(query_params), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
            })
            .map_err(|e| format!("failed executing KNN search on {table}: {e}"))?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row.map_err(|e| format!("failed reading KNN row: {e}"))?);
        }
        Ok(results)
    }

    pub fn count_events(&self) -> Result<u64, String> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM event", [], |row| row.get(0))
            .map_err(|e| format!("failed counting events: {e}"))?;
        Ok(count.max(0) as u64)
    }

    pub fn get_event(&self, event_id: &str) -> Result<Option<EventRow>, String> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.query_row(
            "SELECT id, camera, start_time, end_time, has_clip, has_snapshot, thumbnail, data
             FROM event WHERE id = ?1",
            params![event_id],
            Self::map_event_row,
        )
        .optional()
        .map_err(|e| format!("failed querying event {event_id}: {e}"))
    }

    pub fn list_events_page(&self, limit: usize, offset: usize) -> Result<Vec<EventRow>, String> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn
            .prepare(
                "SELECT id, camera, start_time, end_time, has_clip, has_snapshot, thumbnail, data
                 FROM event ORDER BY start_time DESC LIMIT ?1 OFFSET ?2",
            )
            .map_err(|e| format!("failed preparing event page query: {e}"))?;
        let rows = stmt
            .query_map(params![limit as i64, offset as i64], Self::map_event_row)
            .map_err(|e| format!("failed querying event page: {e}"))?;

        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("failed reading event row: {e}"))?);
        }
        Ok(out)
    }

    fn map_event_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<EventRow> {
        let data_raw: Option<String> = row.get(7)?;
        let data = data_raw
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .unwrap_or(Value::Object(serde_json::Map::new()));
        Ok(EventRow {
            id: row.get(0)?,
            camera: row.get(1)?,
            start_time: row.get(2)?,
            end_time: row.get(3)?,
            has_clip: row.get::<_, bool>(4).unwrap_or(false),
            has_snapshot: row.get::<_, bool>(5).unwrap_or(false),
            thumbnail: row.get(6)?,
            data,
        })
    }

    pub fn select_triggers_for_camera(&self, camera: &str) -> Result<Vec<TriggerRow>, String> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn
            .prepare(
                "SELECT camera, name, type, data, threshold, model, embedding, triggering_event_id, last_triggered
                 FROM trigger WHERE camera = ?1",
            )
            .map_err(|e| format!("failed preparing trigger query: {e}"))?;
        let rows = stmt
            .query_map(params![camera], |row| {
                Ok(TriggerRow {
                    camera: row.get(0)?,
                    name: row.get(1)?,
                    trigger_type: row.get(2)?,
                    data: row.get(3)?,
                    threshold: row.get(4)?,
                    model: row.get(5)?,
                    embedding: row.get(6)?,
                    triggering_event_id: row.get::<_, Option<String>>(7)?.unwrap_or_default(),
                    last_triggered: row.get(8)?,
                })
            })
            .map_err(|e| format!("failed querying triggers for {camera}: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("failed reading trigger row: {e}"))?);
        }
        Ok(out)
    }

    pub fn insert_trigger(&self, trigger: &TriggerRow) -> Result<(), String> {
        if let Some(core) = &self.core_writer {
            let emb_b64 = trigger
                .embedding
                .as_ref()
                .map(|b| base64::engine::general_purpose::STANDARD.encode(b));
            core.rpc(
                "db_insert_trigger",
                json!({
                    "camera": trigger.camera,
                    "name": trigger.name,
                    "type": trigger.trigger_type,
                    "data": trigger.data,
                    "threshold": trigger.threshold,
                    "model": trigger.model,
                    "embedding_b64": emb_b64,
                    "triggering_event_id": trigger.triggering_event_id,
                    "last_triggered": trigger.last_triggered,
                }),
            )?;
            return Ok(());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "INSERT OR IGNORE INTO trigger
             (camera, name, type, data, threshold, model, embedding, triggering_event_id, last_triggered)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                trigger.camera,
                trigger.name,
                trigger.trigger_type,
                trigger.data,
                trigger.threshold,
                trigger.model,
                trigger.embedding,
                trigger.triggering_event_id,
                trigger.last_triggered,
            ],
        )
        .map_err(|e| format!("failed inserting trigger {}: {e}", trigger.name))?;
        Ok(())
    }

    pub fn update_trigger(&self, trigger: &TriggerRow) -> Result<(), String> {
        if let Some(core) = &self.core_writer {
            let emb_b64 = trigger
                .embedding
                .as_ref()
                .map(|b| base64::engine::general_purpose::STANDARD.encode(b));
            core.rpc(
                "db_update_trigger",
                json!({
                    "camera": trigger.camera,
                    "name": trigger.name,
                    "type": trigger.trigger_type,
                    "data": trigger.data,
                    "threshold": trigger.threshold,
                    "model": trigger.model,
                    "embedding_b64": emb_b64,
                    "triggering_event_id": trigger.triggering_event_id,
                    "last_triggered": trigger.last_triggered,
                }),
            )?;
            return Ok(());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE trigger
             SET type = ?1, data = ?2, threshold = ?3, embedding = ?4
             WHERE camera = ?5 AND name = ?6",
            params![
                trigger.trigger_type,
                trigger.data,
                trigger.threshold,
                trigger.embedding,
                trigger.camera,
                trigger.name,
            ],
        )
        .map_err(|e| format!("failed updating trigger {}: {e}", trigger.name))?;
        Ok(())
    }

    pub fn update_trigger_fired(
        &self,
        camera: &str,
        name: &str,
        event_id: &str,
        timestamp: f64,
    ) -> Result<(), String> {
        if let Some(core) = &self.core_writer {
            core.rpc(
                "db_update_trigger_fired",
                json!({
                    "camera": camera,
                    "name": name,
                    "event_id": event_id,
                    "timestamp": timestamp,
                }),
            )?;
            return Ok(());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.execute(
            "UPDATE trigger
             SET triggering_event_id = ?1, last_triggered = ?2
             WHERE camera = ?3 AND name = ?4",
            params![event_id, timestamp, camera, name],
        )
        .map_err(|e| format!("failed updating trigger fired state for {name}: {e}"))?;
        Ok(())
    }

    pub fn delete_triggers(&self, camera: &str, names: &[String]) -> Result<(), String> {
        if names.is_empty() {
            return Ok(());
        }
        if let Some(core) = &self.core_writer {
            core.rpc(
                "db_delete_triggers",
                json!({
                    "camera": camera,
                    "names": names,
                }),
            )?;
            return Ok(());
        }
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let placeholders = vec!["?"; names.len()].join(",");
        let sql = format!("DELETE FROM trigger WHERE camera = ? AND name IN ({placeholders})");
        let mut p: Vec<rusqlite::types::Value> = Vec::with_capacity(names.len() + 1);
        p.push(rusqlite::types::Value::Text(camera.to_string()));
        for name in names {
            p.push(rusqlite::types::Value::Text(name.clone()));
        }
        conn.execute(&sql, params_from_iter(p))
            .map_err(|e| format!("failed deleting triggers for {camera}: {e}"))?;
        Ok(())
    }

    pub fn query_recordings_for_audio(
        &self,
        camera: &str,
        start_ts: f64,
        end_ts: f64,
    ) -> Result<Vec<RecordingRow>, String> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        for stream_type in ["main", "sub"] {
            let mut stmt = conn
                .prepare(
                    "SELECT path, start_time, end_time, duration
                     FROM recordings
                     WHERE camera = ?1 AND stream_type = ?2
                       AND end_time >= ?3 AND start_time <= ?4
                     ORDER BY start_time ASC",
                )
                .map_err(|e| format!("failed preparing recordings query: {e}"))?;
            let rows = stmt
                .query_map(params![camera, stream_type, start_ts, end_ts], |row| {
                    Ok(RecordingRow {
                        path: row.get(0)?,
                        start_time: row.get(1)?,
                        end_time: row.get(2)?,
                        duration: row.get(3)?,
                    })
                })
                .map_err(|e| format!("failed querying recordings: {e}"))?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r.map_err(|e| format!("failed reading recording row: {e}"))?);
            }
            if !out.is_empty() {
                return Ok(out);
            }
        }
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigger_and_event_crud_in_memory() {
        let db = EmbeddingsDb::open_in_memory(Some("/nonexistent/vec0")).unwrap();
        assert!(!db.vec_loaded());
        {
            let conn = db.conn.lock().unwrap();
            conn.execute_batch(
                "CREATE TABLE event (
                    id TEXT PRIMARY KEY,
                    camera TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL,
                    has_clip INTEGER NOT NULL DEFAULT 0,
                    has_snapshot INTEGER NOT NULL DEFAULT 0,
                    thumbnail TEXT,
                    data TEXT
                );
                CREATE TABLE trigger (
                    camera TEXT NOT NULL,
                    name TEXT NOT NULL,
                    type TEXT NOT NULL,
                    data TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    model TEXT NOT NULL,
                    embedding BLOB,
                    triggering_event_id TEXT,
                    last_triggered REAL,
                    PRIMARY KEY (camera, name)
                );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO event (id, camera, start_time, has_clip, has_snapshot, data)
                 VALUES ('evt1', 'front', 100.0, 1, 1, '{\"type\":\"object\",\"description\":\"a dog\"}')",
                [],
            )
            .unwrap();
        }

        assert_eq!(db.count_events().unwrap(), 1);
        let ev = db.get_event("evt1").unwrap().unwrap();
        assert_eq!(ev.camera, "front");
        assert_eq!(ev.data["description"], "a dog");

        let trig = TriggerRow {
            camera: "front".to_string(),
            name: "dog_alert".to_string(),
            trigger_type: "description".to_string(),
            data: "a dog".to_string(),
            threshold: 0.7,
            model: "jinav1".to_string(),
            embedding: Some(vec![1, 2, 3, 4]),
            triggering_event_id: String::new(),
            last_triggered: None,
        };
        db.insert_trigger(&trig).unwrap();
        let list = db.select_triggers_for_camera("front").unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "dog_alert");

        db.update_trigger_fired("front", "dog_alert", "evt1", 105.0)
            .unwrap();
        let list = db.select_triggers_for_camera("front").unwrap();
        assert_eq!(list[0].triggering_event_id, "evt1");
        assert_eq!(list[0].last_triggered, Some(105.0));

        db.delete_triggers("front", &["dog_alert".to_string()])
            .unwrap();
        assert!(db.select_triggers_for_camera("front").unwrap().is_empty());
    }
}
