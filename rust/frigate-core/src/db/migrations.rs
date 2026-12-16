//! Frozen 43-step SQLite migration chain ported from `migrations/001..043`.
//!
//! Tracks applied migrations in `migratehistory` (`id`, `name`, `migrated_at`)
//! identically to `peewee_migrate`, so both fresh databases and existing stock
//! Frigate databases upgrade cleanly in place.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, Transaction};

type MigrationFn = fn(&Transaction<'_>) -> Result<(), rusqlite::Error>;

struct Migration {
    name: &'static str,
    run: MigrationFn,
}

const MIGRATIONS: &[Migration] = &[
    Migration {
        name: "001_create_events_table",
        run: m001,
    },
    Migration {
        name: "002_add_clip_snapshot",
        run: m002,
    },
    Migration {
        name: "003_create_recordings_table",
        run: m003,
    },
    Migration {
        name: "004_add_bbox_region_area",
        run: m004,
    },
    Migration {
        name: "005_make_end_time_nullable",
        run: m005,
    },
    Migration {
        name: "006_add_motion_active_objects",
        run: m006,
    },
    Migration {
        name: "007_add_retain_indefinitely",
        run: m007,
    },
    Migration {
        name: "008_add_sub_label",
        run: m008,
    },
    Migration {
        name: "009_add_object_filter_ratio",
        run: m009,
    },
    Migration {
        name: "010_add_plus_image_id",
        run: m010,
    },
    Migration {
        name: "011_update_indexes",
        run: m011,
    },
    Migration {
        name: "012_add_segment_size",
        run: m012,
    },
    Migration {
        name: "013_create_timeline_table",
        run: m013,
    },
    Migration {
        name: "014_event_updates_for_fp",
        run: m014,
    },
    Migration {
        name: "015_event_refactor",
        run: m015,
    },
    Migration {
        name: "016_sublabel_increase",
        run: m016,
    },
    Migration {
        name: "017_update_indexes",
        run: m017,
    },
    Migration {
        name: "018_add_dbfs",
        run: m018,
    },
    Migration {
        name: "019_create_regions_table",
        run: m019,
    },
    Migration {
        name: "020_update_index_recordings",
        run: m020,
    },
    Migration {
        name: "021_create_previews_table",
        run: m021,
    },
    Migration {
        name: "022_create_review_segment_table",
        run: m022,
    },
    Migration {
        name: "023_add_regions",
        run: m023,
    },
    Migration {
        name: "024_create_export_table",
        run: m024,
    },
    Migration {
        name: "025_create_user_table",
        run: m025,
    },
    Migration {
        name: "026_add_notification_tokens",
        run: m026,
    },
    Migration {
        name: "027_create_explore_index",
        run: m027,
    },
    Migration {
        name: "028_optional_event_thumbnail",
        run: m028,
    },
    Migration {
        name: "029_add_user_role",
        run: m029,
    },
    Migration {
        name: "030_create_user_review_status",
        run: m030,
    },
    Migration {
        name: "031_create_trigger_table",
        run: m031,
    },
    Migration {
        name: "032_add_password_changed_at",
        run: m032,
    },
    Migration {
        name: "033_create_export_case_table",
        run: m033,
    },
    Migration {
        name: "034_add_export_case_to_exports",
        run: m034,
    },
    Migration {
        name: "035_add_motion_heatmap",
        run: m035,
    },
    Migration {
        name: "036_add_recordings_stream_metadata",
        run: m036,
    },
    Migration {
        name: "037_add_recordings_stream_index",
        run: m037,
    },
    Migration {
        name: "038_create_notices",
        run: m038,
    },
    Migration {
        name: "039_add_perf_indexes",
        run: m039,
    },
    Migration {
        name: "040_add_recordings_audio_duration",
        run: m040,
    },
    Migration {
        name: "041_remove_retain_indefinitely",
        run: m041,
    },
    Migration {
        name: "042_remove_analytics_notice_fields",
        run: m042,
    },
    Migration {
        name: "043_remove_plus_id",
        run: m043,
    },
];

pub fn all_migration_names() -> Vec<&'static str> {
    MIGRATIONS.iter().map(|m| m.name).collect()
}

/// Run any pending migrations from `MIGRATIONS` against `conn`.
///
/// If upgrading an existing on-disk database with pending migrations, writes a
/// backup copy (`frigate.db` -> `backup.db`) before mutating the schema.
pub fn run_migrations(conn: &mut Connection, db_path: &Path) -> Result<usize, String> {
    conn.execute_batch(
        r#"
        PRAGMA foreign_keys = OFF;
        CREATE TABLE IF NOT EXISTS "migratehistory" (
            "id" INTEGER NOT NULL PRIMARY KEY,
            "name" VARCHAR(255) NOT NULL,
            "migrated_at" DATETIME NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS "migratehistory_name" ON "migratehistory" ("name");
        "#,
    )
    .map_err(|e| format!("init migratehistory: {e}"))?;

    let applied: HashSet<String> = {
        let mut stmt = conn
            .prepare("SELECT name FROM migratehistory")
            .map_err(|e| format!("read migratehistory: {e}"))?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(|e| format!("query migratehistory: {e}"))?;
        rows.collect::<Result<HashSet<_>, _>>()
            .map_err(|e| format!("collect migratehistory: {e}"))?
    };

    let pending: Vec<&Migration> = MIGRATIONS
        .iter()
        .filter(|m| !applied.contains(m.name))
        .collect();

    if pending.is_empty() {
        return Ok(0);
    }

    // Back up existing on-disk database before applying upgrades
    if !applied.is_empty() && db_path != Path::new(":memory:") && db_path.exists() {
        let path_str = db_path.to_string_lossy();
        if path_str.contains("frigate.db") {
            let backup = path_str.replace("frigate.db", "backup.db");
            if let Err(e) = fs::copy(db_path, &backup) {
                crate::warning!("Failed to create pre-migration backup {backup}: {e}");
            }
        }
    }

    let mut count = 0usize;
    for m in pending {
        crate::info!("Running database migration {}", m.name);
        let tx = conn
            .transaction()
            .map_err(|e| format!("begin tx for {}: {e}", m.name))?;
        (m.run)(&tx).map_err(|e| format!("migration {} failed: {e}", m.name))?;
        let now_str = format_utc_now();
        tx.execute(
            "INSERT INTO migratehistory (name, migrated_at) VALUES (?1, ?2)",
            rusqlite::params![m.name, now_str],
        )
        .map_err(|e| format!("record migratehistory {}: {e}", m.name))?;
        tx.commit()
            .map_err(|e| format!("commit migration {}: {e}", m.name))?;
        count += 1;
    }

    Ok(count)
}

fn format_utc_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as libc::time_t;
    let micros = dur.subsec_micros();
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::gmtime_r(&secs, &mut tm);
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:06}+00:00",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        micros
    )
}

/// Rebuild a SQLite table to alter column nullability or declared types while
/// preserving existing rows and recreating indexes.
fn rebuild_table(
    tx: &Transaction<'_>,
    table: &str,
    tmp_create_sql: &str,
    columns: &[&str],
    indexes: &[&str],
) -> Result<(), rusqlite::Error> {
    let tmp = format!("{table}__tmp__");
    let cols_quoted = columns
        .iter()
        .map(|c| format!("\"{c}\""))
        .collect::<Vec<_>>()
        .join(", ");

    tx.execute_batch(tmp_create_sql)?;
    tx.execute(
        &format!("INSERT INTO \"{tmp}\" ({cols_quoted}) SELECT {cols_quoted} FROM \"{table}\""),
        [],
    )?;
    tx.execute(&format!("DROP TABLE \"{table}\""), [])?;
    tx.execute(&format!("ALTER TABLE \"{tmp}\" RENAME TO \"{table}\""), [])?;
    for idx_sql in indexes {
        tx.execute_batch(idx_sql)?;
    }
    Ok(())
}

fn m001(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "event" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME NOT NULL,
            "top_score" REAL NOT NULL,
            "false_positive" INTEGER NOT NULL,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");
        CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");
        "#,
    )
}

fn m002(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "event" ADD COLUMN "has_clip" INTEGER NOT NULL DEFAULT 1;
        ALTER TABLE "event" ADD COLUMN "has_snapshot" INTEGER NOT NULL DEFAULT 1;
        "#,
    )?;
    // Strip DEFAULT to match Peewee's add_not_null schema exactly
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME NOT NULL,
            "top_score" REAL NOT NULL,
            "false_positive" INTEGER NOT NULL,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
        ],
    )
}

fn m003(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "recordings" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "camera" VARCHAR(20) NOT NULL,
            "path" VARCHAR(255) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME NOT NULL,
            "duration" REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS "recordings_camera" ON "recordings" ("camera");
        CREATE UNIQUE INDEX IF NOT EXISTS "recordings_path" ON "recordings" ("path");
        CREATE INDEX IF NOT EXISTS "recordings_start_time_end_time" ON "recordings" (start_time, end_time);
        "#,
    )
}

fn m004(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "event" ADD COLUMN "region" TEXT;
        UPDATE "event" SET "region" = json('[]') WHERE "region" IS NULL;
        ALTER TABLE "event" ADD COLUMN "box" TEXT;
        UPDATE "event" SET "box" = json('[]') WHERE "box" IS NULL;
        ALTER TABLE "event" ADD COLUMN "area" INTEGER;
        UPDATE "event" SET "area" = 0 WHERE "area" IS NULL;
        "#,
    )?;
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME NOT NULL,
            "top_score" REAL NOT NULL,
            "false_positive" INTEGER NOT NULL,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL,
            "region" TEXT NOT NULL,
            "box" TEXT NOT NULL,
            "area" INTEGER NOT NULL
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
            "region",
            "box",
            "area",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
        ],
    )
}

fn m005(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME,
            "top_score" REAL NOT NULL,
            "false_positive" INTEGER NOT NULL,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL,
            "region" TEXT NOT NULL,
            "box" TEXT NOT NULL,
            "area" INTEGER NOT NULL
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
            "region",
            "box",
            "area",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
        ],
    )
}

fn m006(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "recordings" ADD COLUMN "objects" INTEGER;
        ALTER TABLE "recordings" ADD COLUMN "motion" INTEGER;
        CREATE INDEX IF NOT EXISTS "recordings_activity" ON "recordings" ("camera", "start_time" DESC, "regions");
        "#,
    )
}

fn m007(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"ALTER TABLE "event" ADD COLUMN "retain_indefinitely" INTEGER NOT NULL DEFAULT 0;"#,
    )
}

fn m008(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "event" ADD COLUMN "sub_label" VARCHAR(20);"#)
}

fn m009(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "event" ADD COLUMN "ratio" REAL;
        UPDATE "event" SET "ratio" = 1.0 WHERE "ratio" IS NULL;
        "#,
    )?;
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME,
            "top_score" REAL NOT NULL,
            "false_positive" INTEGER NOT NULL,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL,
            "region" TEXT NOT NULL,
            "box" TEXT NOT NULL,
            "area" INTEGER NOT NULL,
            "retain_indefinitely" INTEGER NOT NULL DEFAULT 0,
            "sub_label" VARCHAR(20),
            "ratio" REAL NOT NULL
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
            "region",
            "box",
            "area",
            "retain_indefinitely",
            "sub_label",
            "ratio",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
        ],
    )
}

fn m010(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "event" ADD COLUMN "plus_id" VARCHAR(30);"#)
}

fn m011(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE INDEX IF NOT EXISTS "event_start_time_end_time" ON "event" ("start_time" DESC, "end_time" DESC);
        DROP INDEX IF EXISTS "recordings_start_time_end_time";
        CREATE INDEX IF NOT EXISTS "recordings_end_time_start_time" ON "recordings" ("end_time" DESC, "start_time" DESC);
        "#,
    )
}

fn m012(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "recordings" ADD COLUMN "segment_size" REAL;
        UPDATE "recordings" SET "segment_size" = 0.0 WHERE "segment_size" IS NULL;
        "#,
    )?;
    rebuild_table(
        tx,
        "recordings",
        r#"CREATE TABLE "recordings__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "camera" VARCHAR(20) NOT NULL,
            "path" VARCHAR(255) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME NOT NULL,
            "duration" REAL NOT NULL,
            "objects" INTEGER,
            "motion" INTEGER,
            "segment_size" REAL NOT NULL
        )"#,
        &[
            "id",
            "camera",
            "path",
            "start_time",
            "end_time",
            "duration",
            "objects",
            "motion",
            "segment_size",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "recordings_camera" ON "recordings" ("camera");"#,
            r#"CREATE UNIQUE INDEX IF NOT EXISTS "recordings_path" ON "recordings" ("path");"#,
            r#"CREATE INDEX IF NOT EXISTS "recordings_activity" ON "recordings" ("camera", "start_time" DESC, "regions");"#,
            r#"CREATE INDEX IF NOT EXISTS "recordings_end_time_start_time" ON "recordings" ("end_time" DESC, "start_time" DESC);"#,
        ],
    )
}

fn m013(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "timeline" (
            "timestamp" DATETIME NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "source" VARCHAR(20) NOT NULL,
            "source_id" VARCHAR(30),
            "class_type" VARCHAR(50) NOT NULL,
            "data" JSON
        );
        CREATE INDEX IF NOT EXISTS "timeline_camera" ON "timeline" ("camera");
        CREATE INDEX IF NOT EXISTS "timeline_source" ON "timeline" ("source");
        CREATE INDEX IF NOT EXISTS "timeline_source_id" ON "timeline" ("source_id");
        "#,
    )
}

fn m014(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "event" ADD COLUMN "score" REAL;
        ALTER TABLE "event" ADD COLUMN "model_hash" VARCHAR(32);
        ALTER TABLE "event" ADD COLUMN "detector_type" VARCHAR(32);
        ALTER TABLE "event" ADD COLUMN "model_type" VARCHAR(32);
        UPDATE "event" SET "false_positive" = 0;
        "#,
    )?;
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME,
            "top_score" REAL NOT NULL,
            "false_positive" INTEGER,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL,
            "region" TEXT NOT NULL,
            "box" TEXT NOT NULL,
            "area" INTEGER,
            "retain_indefinitely" INTEGER NOT NULL DEFAULT 0,
            "sub_label" VARCHAR(20),
            "ratio" REAL NOT NULL,
            "plus_id" VARCHAR(30),
            "score" REAL,
            "model_hash" VARCHAR(32),
            "detector_type" VARCHAR(32),
            "model_type" VARCHAR(32)
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
            "region",
            "box",
            "area",
            "retain_indefinitely",
            "sub_label",
            "ratio",
            "plus_id",
            "score",
            "model_hash",
            "detector_type",
            "model_type",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_start_time_end_time" ON "event" ("start_time" DESC, "end_time" DESC);"#,
        ],
    )
}

fn m015(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "event" ADD COLUMN "data" TEXT;
        UPDATE "event" SET "data" = json('{}') WHERE "data" IS NULL;
        "#,
    )?;
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME,
            "top_score" REAL,
            "false_positive" INTEGER,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL,
            "region" TEXT,
            "box" TEXT,
            "area" INTEGER,
            "retain_indefinitely" INTEGER NOT NULL DEFAULT 0,
            "sub_label" VARCHAR(20),
            "ratio" REAL,
            "plus_id" VARCHAR(30),
            "score" REAL,
            "model_hash" VARCHAR(32),
            "detector_type" VARCHAR(32),
            "model_type" VARCHAR(32),
            "data" TEXT NOT NULL
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
            "region",
            "box",
            "area",
            "retain_indefinitely",
            "sub_label",
            "ratio",
            "plus_id",
            "score",
            "model_hash",
            "detector_type",
            "model_type",
            "data",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_start_time_end_time" ON "event" ("start_time" DESC, "end_time" DESC);"#,
        ],
    )
}

fn m016(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME,
            "top_score" REAL,
            "false_positive" INTEGER,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT NOT NULL,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL,
            "region" TEXT,
            "box" TEXT,
            "area" INTEGER,
            "retain_indefinitely" INTEGER NOT NULL DEFAULT 0,
            "sub_label" VARCHAR(100),
            "ratio" REAL,
            "plus_id" VARCHAR(30),
            "score" REAL,
            "model_hash" VARCHAR(32),
            "detector_type" VARCHAR(32),
            "model_type" VARCHAR(32),
            "data" TEXT NOT NULL
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
            "region",
            "box",
            "area",
            "retain_indefinitely",
            "sub_label",
            "ratio",
            "plus_id",
            "score",
            "model_hash",
            "detector_type",
            "model_type",
            "data",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_start_time_end_time" ON "event" ("start_time" DESC, "end_time" DESC);"#,
        ],
    )
}

fn m017(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"CREATE INDEX IF NOT EXISTS "recordings_camera_segment_size" ON "recordings" ("camera", "segment_size");"#,
    )
}

fn m018(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "recordings" ADD COLUMN "dBFS" INTEGER;"#)
}

fn m019(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "regions" (
            "camera" VARCHAR(20) NOT NULL PRIMARY KEY,
            "last_update" DATETIME NOT NULL,
            "grid" JSON
        );
        "#,
    )
}

fn m020(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        DROP INDEX IF EXISTS "recordings_end_time_start_time";
        CREATE INDEX IF NOT EXISTS "recordings_camera_start_time_end_time" ON "recordings" ("camera", "start_time" DESC, "end_time" DESC);
        CREATE INDEX IF NOT EXISTS "recordings_api_recordings_summary" ON "recordings" ("camera", "start_time" DESC, "duration", "motion", "objects");
        CREATE INDEX IF NOT EXISTS "recordings_start_time" ON "recordings" ("start_time");
        "#,
    )
}

fn m021(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "previews" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "camera" VARCHAR(20) NOT NULL,
            "path" VARCHAR(255) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME NOT NULL,
            "duration" REAL NOT NULL
        );
        "#,
    )
}

fn m022(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "reviewsegment" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME,
            "has_been_reviewed" INTEGER NOT NULL,
            "severity" VARCHAR(30) NOT NULL,
            "thumb_path" VARCHAR(255) NOT NULL,
            "data" JSON NOT NULL
        );
        CREATE INDEX IF NOT EXISTS "review_segment_camera" ON "reviewsegment" ("camera");
        CREATE INDEX IF NOT EXISTS "review_segment_start_time_end_time" ON "reviewsegment" ("start_time" DESC, "end_time" DESC);
        "#,
    )
}

fn m023(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "recordings" ADD COLUMN "regions" INTEGER;"#)
}

fn m024(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "export" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "camera" VARCHAR(20) NOT NULL,
            "name" VARCHAR(100) NOT NULL,
            "date" DATETIME NOT NULL,
            "video_path" VARCHAR(255) NOT NULL,
            "thumb_path" VARCHAR(255) NOT NULL,
            "in_progress" INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS "export_camera" ON "export" ("camera");
        "#,
    )
}

fn m025(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "user" (
            "username" VARCHAR(30) NOT NULL PRIMARY KEY,
            "password_hash" VARCHAR(120) NOT NULL
        );
        "#,
    )
}

fn m026(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "user" ADD COLUMN "notification_tokens" TEXT;
        UPDATE "user" SET "notification_tokens" = json('[]') WHERE "notification_tokens" IS NULL;
        "#,
    )?;
    rebuild_table(
        tx,
        "user",
        r#"CREATE TABLE "user__tmp__" (
            "username" VARCHAR(30) NOT NULL PRIMARY KEY,
            "password_hash" VARCHAR(120) NOT NULL,
            "notification_tokens" TEXT NOT NULL
        )"#,
        &["username", "password_hash", "notification_tokens"],
        &[],
    )
}

fn m027(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"CREATE INDEX IF NOT EXISTS "event_label_start_time" ON "event" ("label", "start_time" DESC);"#,
    )
}

fn m028(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    rebuild_table(
        tx,
        "event",
        r#"CREATE TABLE "event__tmp__" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "label" VARCHAR(20) NOT NULL,
            "camera" VARCHAR(20) NOT NULL,
            "start_time" DATETIME NOT NULL,
            "end_time" DATETIME,
            "top_score" REAL,
            "false_positive" INTEGER,
            "zones" JSON NOT NULL,
            "thumbnail" TEXT,
            "has_clip" INTEGER NOT NULL,
            "has_snapshot" INTEGER NOT NULL,
            "region" TEXT,
            "box" TEXT,
            "area" INTEGER,
            "retain_indefinitely" INTEGER NOT NULL DEFAULT 0,
            "sub_label" VARCHAR(100),
            "ratio" REAL,
            "plus_id" VARCHAR(30),
            "score" REAL,
            "model_hash" VARCHAR(32),
            "detector_type" VARCHAR(32),
            "model_type" VARCHAR(32),
            "data" TEXT NOT NULL
        )"#,
        &[
            "id",
            "label",
            "camera",
            "start_time",
            "end_time",
            "top_score",
            "false_positive",
            "zones",
            "thumbnail",
            "has_clip",
            "has_snapshot",
            "region",
            "box",
            "area",
            "retain_indefinitely",
            "sub_label",
            "ratio",
            "plus_id",
            "score",
            "model_hash",
            "detector_type",
            "model_type",
            "data",
        ],
        &[
            r#"CREATE INDEX IF NOT EXISTS "event_label" ON "event" ("label");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_camera" ON "event" ("camera");"#,
            r#"CREATE INDEX IF NOT EXISTS "event_start_time_end_time" ON "event" ("start_time" DESC, "end_time" DESC);"#,
            r#"CREATE INDEX IF NOT EXISTS "event_label_start_time" ON "event" ("label", "start_time" DESC);"#,
        ],
    )
}

fn m029(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "user" ADD COLUMN "role" VARCHAR(20) NOT NULL DEFAULT 'admin';
        UPDATE "user" SET "role" = 'admin' WHERE "role" IS NULL;
        "#,
    )
}

fn m030(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "userreviewstatus" (
            "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
            "user_id" VARCHAR(30) NOT NULL,
            "review_segment_id" VARCHAR(30) NOT NULL,
            "has_been_reviewed" INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY ("review_segment_id") REFERENCES "reviewsegment" ("id") ON DELETE CASCADE
        );
        CREATE UNIQUE INDEX IF NOT EXISTS "userreviewstatus_user_segment"
            ON "userreviewstatus" ("user_id", "review_segment_id");
        "#,
    )?;

    let user_count: i64 = tx.query_row(r#"SELECT COUNT(*) FROM "user""#, [], |r| r.get(0))?;
    if user_count > 0 {
        tx.execute(
            r#"
            INSERT OR IGNORE INTO "userreviewstatus" ("user_id", "review_segment_id", "has_been_reviewed")
            SELECT u.username, r.id, 1
            FROM (
                SELECT "username" FROM "user"
                UNION ALL
                SELECT 'anonymous' AS "username"
            ) AS u
            CROSS JOIN "reviewsegment" AS r
            WHERE r."has_been_reviewed" = 1
            "#,
            [],
        )?;
    }

    tx.execute_batch(r#"ALTER TABLE "reviewsegment" DROP COLUMN "has_been_reviewed";"#)
}

fn m031(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS trigger (
            camera VARCHAR(20) NOT NULL,
            name VARCHAR NOT NULL,
            type VARCHAR(10) NOT NULL,
            model VARCHAR(30) NOT NULL,
            data TEXT NOT NULL,
            threshold REAL,
            embedding BLOB,
            triggering_event_id VARCHAR(30),
            last_triggered DATETIME,
            PRIMARY KEY (camera, name)
        );
        "#,
    )
}

fn m032(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "user" ADD COLUMN "password_changed_at" DATETIME NULL;"#)
}

fn m033(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "exportcase" (
            "id" VARCHAR(30) NOT NULL PRIMARY KEY,
            "name" VARCHAR(100) NOT NULL,
            "description" TEXT NULL,
            "created_at" DATETIME NOT NULL,
            "updated_at" DATETIME NOT NULL
        );
        CREATE INDEX IF NOT EXISTS "exportcase_name" ON "exportcase" ("name");
        CREATE INDEX IF NOT EXISTS "exportcase_created_at" ON "exportcase" ("created_at");
        "#,
    )
}

fn m034(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "export" ADD COLUMN "export_case_id" VARCHAR(30) NULL;
        CREATE INDEX IF NOT EXISTS "export_export_case_id" ON "export" ("export_case_id");
        "#,
    )
}

fn m035(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "recordings" ADD COLUMN "motion_heatmap" TEXT NULL;"#)
}

fn m036(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        ALTER TABLE "recordings" ADD COLUMN "stream_type" VARCHAR(8) NOT NULL DEFAULT 'main';
        CREATE INDEX IF NOT EXISTS "recordings_camera_stream_type" ON "recordings" ("camera", "stream_type");
        ALTER TABLE "recordings" ADD COLUMN "has_audio" INTEGER;
        ALTER TABLE "recordings" ADD COLUMN "audio_rate" INTEGER;
        ALTER TABLE "recordings" ADD COLUMN "audio_codec" TEXT;
        ALTER TABLE "recordings" ADD COLUMN "video_codec" TEXT;
        ALTER TABLE "recordings" ADD COLUMN "keyframes" TEXT;
        "#,
    )
}

fn m037(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE INDEX IF NOT EXISTS "recordings_camera_stream_type_start_time"
            ON "recordings" ("camera", "stream_type", "start_time" DESC);
        DROP INDEX IF EXISTS "recordings_camera_stream_type";
        "#,
    )
}

fn m038(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS "notice" (
            "id" VARCHAR(150) NOT NULL PRIMARY KEY,
            "kind" VARCHAR(50) NOT NULL,
            "scope" VARCHAR(100),
            "params" TEXT NOT NULL,
            "first_seen" DATETIME NOT NULL,
            "last_seen" DATETIME NOT NULL,
            "count" INTEGER NOT NULL,
            "acknowledged_at" DATETIME,
            "muted_at" DATETIME
        );
        CREATE INDEX IF NOT EXISTS "notice_kind" ON "notice" ("kind");
        CREATE TABLE IF NOT EXISTS "noticestats" (
            "kind" VARCHAR(50) NOT NULL PRIMARY KEY,
            "occurrences" INTEGER NOT NULL,
            "acknowledgements" INTEGER NOT NULL,
            "mutes" INTEGER NOT NULL,
            "first_seen" DATETIME NOT NULL,
            "last_seen" DATETIME NOT NULL,
            "reported_occurrences" INTEGER NOT NULL DEFAULT 0,
            "reported_acknowledgements" INTEGER NOT NULL DEFAULT 0,
            "reported_mutes" INTEGER NOT NULL DEFAULT 0
        );
        "#,
    )
}

fn m039(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"CREATE INDEX IF NOT EXISTS "event_camera_start_time" ON "event" ("camera", "start_time");"#,
    )
}

fn m040(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "recordings" ADD COLUMN "audio_duration" REAL;"#)
}

fn m041(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "event" DROP COLUMN "retain_indefinitely";"#)
}

fn m042(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(
        r#"
        DELETE FROM "notice" WHERE "kind" = 'analytics_prompt';
        DELETE FROM "noticestats" WHERE "kind" = 'analytics_prompt';
        ALTER TABLE "noticestats" DROP COLUMN "reported_occurrences";
        ALTER TABLE "noticestats" DROP COLUMN "reported_acknowledgements";
        ALTER TABLE "noticestats" DROP COLUMN "reported_mutes";
        "#,
    )
}

fn m043(tx: &Transaction<'_>) -> Result<(), rusqlite::Error> {
    tx.execute_batch(r#"ALTER TABLE "event" DROP COLUMN "plus_id";"#)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn fresh_db_matches_python_migrated_schema_and_is_idempotent() {
        let mut conn = Connection::open_in_memory().unwrap();
        let ran = run_migrations(&mut conn, Path::new(":memory:")).unwrap();
        assert_eq!(ran, 43);

        // Second run must be a no-op
        let ran2 = run_migrations(&mut conn, Path::new(":memory:")).unwrap();
        assert_eq!(ran2, 0);

        let tables: BTreeSet<String> = conn
            .prepare(
                "SELECT name FROM sqlite_master WHERE type='table' AND name != 'sqlite_sequence'",
            )
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let expected_tables: BTreeSet<String> = [
            "event",
            "export",
            "exportcase",
            "migratehistory",
            "notice",
            "noticestats",
            "previews",
            "recordings",
            "regions",
            "reviewsegment",
            "timeline",
            "trigger",
            "user",
            "userreviewstatus",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(tables, expected_tables);

        // Verify all 25 indexes exist
        let indexes: BTreeSet<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(indexes.len(), 25);
        assert!(indexes.contains("recordings_camera_stream_type_start_time"));
        assert!(indexes.contains("event_camera_start_time"));
        assert!(indexes.contains("userreviewstatus_user_segment"));

        // Verify event columns match post-043 state (no retain_indefinitely, no plus_id)
        let event_cols: Vec<String> = conn
            .prepare("PRAGMA table_info(event)")
            .unwrap()
            .query_map([], |r| r.get(1))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(!event_cols.contains(&"retain_indefinitely".to_string()));
        assert!(!event_cols.contains(&"plus_id".to_string()));
        assert!(event_cols.contains(&"data".to_string()));
        assert_eq!(event_cols.len(), 21);

        // Verify migratehistory has all 43 names
        let hist_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM migratehistory", [], |r| r.get(0))
            .unwrap();
        assert_eq!(hist_count, 43);
    }

    #[test]
    fn mid_chain_legacy_db_upgrades_with_data_backfill() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            r#"
            PRAGMA foreign_keys = OFF;
            CREATE TABLE "migratehistory" (
                "id" INTEGER NOT NULL PRIMARY KEY,
                "name" VARCHAR(255) NOT NULL,
                "migrated_at" DATETIME NOT NULL
            );
            "#,
        )
        .unwrap();

        // Simulate a legacy DB at migration 025
        for m in &MIGRATIONS[..25] {
            let tx = conn.transaction().unwrap();
            (m.run)(&tx).unwrap();
            tx.execute(
                "INSERT INTO migratehistory (name, migrated_at) VALUES (?1, '2025-01-01 00:00:00+00:00')",
                [m.name],
            )
            .unwrap();
            tx.commit().unwrap();
        }

        // Insert legacy rows (including reviewed reviewsegment + user)
        conn.execute(
            r#"INSERT INTO "user" (username, password_hash) VALUES ('alice', 'hash1')"#,
            [],
        )
        .unwrap();
        conn.execute(
            r#"INSERT INTO "reviewsegment" (id, camera, start_time, end_time, has_been_reviewed, severity, thumb_path, data)
               VALUES ('rev-1', 'front', 100.0, 120.0, 1, 'alert', '/tmp/t.webp', '{}')"#,
            [],
        )
        .unwrap();
        conn.execute(
            r#"INSERT INTO "event" (id, label, camera, start_time, zones, thumbnail, has_clip, has_snapshot, retain_indefinitely, plus_id, data)
               VALUES ('ev-1', 'person', 'front', 100.0, '[]', '', 1, 1, 1, 'p1', '{}')"#,
            [],
        )
        .unwrap();

        let ran = run_migrations(&mut conn, Path::new(":memory:")).unwrap();
        assert_eq!(ran, 18); // 026..043

        // Check migration 030 backfilled userreviewstatus for alice + anonymous
        let status_users: Vec<String> = conn
            .prepare("SELECT user_id FROM userreviewstatus WHERE review_segment_id = 'rev-1' ORDER BY user_id")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(status_users, vec!["alice", "anonymous"]);

        // Check event row survived migrations 028, 041, 043
        let label: String = conn
            .query_row("SELECT label FROM event WHERE id = 'ev-1'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(label, "person");

        // Check user got notification_tokens='[]' and role='admin'
        let (tokens, role): (String, String) = conn
            .query_row(
                r#"SELECT notification_tokens, role FROM "user" WHERE username = 'alice'"#,
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(tokens, "[]");
        assert_eq!(role, "admin");
    }
}
