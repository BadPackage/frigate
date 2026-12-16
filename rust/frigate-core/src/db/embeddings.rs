//! `sqlite-vec` embedding and semantic `trigger` table write operations.
//!
//! Routes all embedding/trigger SQLite writes through `frigate-core` so that
//! `frigate-detector` never acquires a SQLite write lock once Step 1.3 lands.

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::db::CoreDb;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriggerRow {
    pub camera: String,
    pub name: String,
    #[serde(rename = "type")]
    pub trigger_type: String,
    pub model: String,
    pub data: String,
    pub threshold: f64,
    /// Raw little-endian f32 embedding bytes (base64 in JSON RPC).
    pub embedding: Option<Vec<u8>>,
    pub triggering_event_id: Option<String>,
    pub last_triggered: Option<f64>,
}

fn validate_vec_table(table: &str, column: &str) -> Result<(), String> {
    match (table, column) {
        ("vec_thumbnails", "thumbnail_embedding")
        | ("vec_descriptions", "description_embedding") => Ok(()),
        _ => Err(format!("invalid vec table/column: {table}.{column}")),
    }
}

fn table_exists(conn: &Connection, name: &str) -> bool {
    conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [name],
        |_| Ok(()),
    )
    .is_ok()
}

/// Restore missing `{table}_info` shadow table for Frigate <= 0.17 DBs before `DROP TABLE`.
fn restore_legacy_vec_info_table(conn: &Connection, table: &str) {
    let info_table = format!("{table}_info");
    if table_exists(conn, table) && !table_exists(conn, &info_table) {
        let _ = conn.execute(
            &format!(r#"CREATE TABLE "{info_table}" (key TEXT PRIMARY KEY, value ANY)"#),
            [],
        );
    }
}

impl CoreDb {
    pub fn create_embeddings_tables(&self) -> Result<(), String> {
        if !self.vec_loaded() {
            return Ok(());
        }
        let conn = self.lock();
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
        .map_err(|e| format!("create vec0 tables: {e}"))
    }

    pub fn drop_embeddings_tables(&self) -> Result<(), String> {
        if !self.vec_loaded() {
            return Ok(());
        }
        let conn = self.lock();
        restore_legacy_vec_info_table(&conn, "vec_descriptions");
        restore_legacy_vec_info_table(&conn, "vec_thumbnails");
        conn.execute_batch(
            "DROP TABLE IF EXISTS vec_descriptions;
             DROP TABLE IF EXISTS vec_thumbnails;",
        )
        .map_err(|e| format!("drop vec0 tables: {e}"))
    }

    /// Atomically replace `(id, blob)` embeddings in `vec_thumbnails` or `vec_descriptions`.
    pub fn upsert_embeddings(
        &self,
        table: &str,
        column: &str,
        items: &[(String, Vec<u8>)],
    ) -> Result<(), String> {
        validate_vec_table(table, column)?;
        if !self.vec_loaded() || items.is_empty() {
            return Ok(());
        }
        let mut conn = self.lock();
        let tx = conn
            .transaction()
            .map_err(|e| format!("begin upsert_embeddings tx: {e}"))?;

        let del_sql = format!("DELETE FROM {table} WHERE id = ?1");
        let ins_sql = format!("INSERT INTO {table}(id, {column}) VALUES (?1, ?2)");
        {
            let mut del_stmt = tx
                .prepare(&del_sql)
                .map_err(|e| format!("prepare vec delete: {e}"))?;
            let mut ins_stmt = tx
                .prepare(&ins_sql)
                .map_err(|e| format!("prepare vec insert: {e}"))?;
            for (id, blob) in items {
                del_stmt
                    .execute([id.as_str()])
                    .map_err(|e| format!("vec delete {id}: {e}"))?;
                ins_stmt
                    .execute(params![id.as_str(), blob.as_slice()])
                    .map_err(|e| format!("vec insert {id}: {e}"))?;
            }
        }
        tx.commit()
            .map_err(|e| format!("commit upsert_embeddings: {e}"))
    }

    /// Best-effort deletion of embedding rows for expired/deleted events.
    pub fn delete_embeddings(&self, table: &str, event_ids: &[String]) {
        if event_ids.is_empty() || !self.vec_loaded() {
            return;
        }
        if table != "vec_thumbnails" && table != "vec_descriptions" {
            return;
        }
        let conn = self.lock();
        if !table_exists(&conn, table) {
            return;
        }
        for chunk in event_ids.chunks(500) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!("DELETE FROM {table} WHERE id IN ({placeholders})");
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            if let Err(e) = conn.execute(&sql, params_vec.as_slice()) {
                crate::warning!("Failed deleting from {table}: {e}");
            }
        }
    }

    pub fn insert_trigger(&self, row: &TriggerRow) -> Result<(), String> {
        let conn = self.lock();
        conn.execute(
            "INSERT OR IGNORE INTO trigger
             (camera, name, type, data, threshold, model, embedding, triggering_event_id, last_triggered)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                row.camera,
                row.name,
                row.trigger_type,
                row.data,
                row.threshold,
                row.model,
                row.embedding,
                row.triggering_event_id,
                row.last_triggered,
            ],
        )
        .map_err(|e| format!("insert_trigger: {e}"))?;
        Ok(())
    }

    pub fn update_trigger(&self, row: &TriggerRow) -> Result<(), String> {
        let conn = self.lock();
        conn.execute(
            "UPDATE trigger SET type = ?1, data = ?2, threshold = ?3, embedding = ?4
             WHERE camera = ?5 AND name = ?6",
            params![
                row.trigger_type,
                row.data,
                row.threshold,
                row.embedding,
                row.camera,
                row.name,
            ],
        )
        .map_err(|e| format!("update_trigger: {e}"))?;
        Ok(())
    }

    pub fn update_trigger_fired(
        &self,
        camera: &str,
        name: &str,
        event_id: &str,
        timestamp: f64,
    ) -> Result<(), String> {
        let conn = self.lock();
        conn.execute(
            "UPDATE trigger SET triggering_event_id = ?1, last_triggered = ?2
             WHERE camera = ?3 AND name = ?4",
            params![event_id, timestamp, camera, name],
        )
        .map_err(|e| format!("update_trigger_fired: {e}"))?;
        Ok(())
    }

    pub fn delete_triggers(&self, camera: &str, names: &[String]) -> Result<(), String> {
        if names.is_empty() {
            return Ok(());
        }
        let conn = self.lock();
        for chunk in names.chunks(500) {
            let placeholders = (0..chunk.len())
                .map(|i| format!("?{}", i + 2))
                .collect::<Vec<_>>()
                .join(",");
            let sql = format!("DELETE FROM trigger WHERE camera = ?1 AND name IN ({placeholders})");
            let mut params_vec: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(chunk.len() + 1);
            params_vec.push(&camera);
            for n in chunk {
                params_vec.push(n);
            }
            conn.execute(&sql, params_vec.as_slice())
                .map_err(|e| format!("delete_triggers: {e}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigger_crud_round_trips() {
        let db = CoreDb::open_in_memory().unwrap();
        let row = TriggerRow {
            camera: "front".to_string(),
            name: "delivery".to_string(),
            trigger_type: "description".to_string(),
            model: "jina-v1".to_string(),
            data: "person holding package".to_string(),
            threshold: 0.7,
            embedding: Some(vec![1, 2, 3, 4]),
            triggering_event_id: None,
            last_triggered: None,
        };
        db.insert_trigger(&row).unwrap();
        db.update_trigger_fired("front", "delivery", "ev-99", 1700000000.0)
            .unwrap();

        let (ev_id, ts): (Option<String>, Option<f64>) = db
            .lock()
            .query_row(
                "SELECT triggering_event_id, last_triggered FROM trigger WHERE camera='front' AND name='delivery'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(ev_id.as_deref(), Some("ev-99"));
        assert_eq!(ts, Some(1700000000.0));

        db.delete_triggers("front", &["delivery".to_string()])
            .unwrap();
        let count: i64 = db
            .lock()
            .query_row("SELECT COUNT(*) FROM trigger", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }
}
