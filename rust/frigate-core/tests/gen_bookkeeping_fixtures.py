"""Generate golden DB schema and bookkeeping fixtures from live Python.

Run inside the Frigate container:
  docker run --rm -u "$(id -u):$(id -g)" --entrypoint python3 \
    -v "$PWD:/opt/frigate" -w /opt/frigate frigate:latest-cuda \
    rust/frigate-core/tests/gen_bookkeeping_fixtures.py
"""

import json
import os
import queue
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from peewee import SqliteDatabase
from peewee_migrate import Router

from frigate.config import FrigateConfig
from frigate.events.maintainer import EventProcessor
from frigate.models import (
    Event,
    Export,
    Notice,
    NoticeStats,
    Previews,
    Recordings,
    RecordingsToDelete,
    Regions,
    ReviewSegment,
    Timeline,
    Trigger,
    User,
)
from frigate.timeline import TimelineProcessor

OUT_DIR = Path(__file__).parent / "fixtures" / "bookkeeping"


def generate_schema_fixture() -> dict:
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "frigate.db")
        db = SqliteDatabase(db_path)
        Router(db).run()
        db.close()

        conn = sqlite3.connect(db_path)
        tables = sorted(
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name != 'sqlite_sequence'"
            )
        )
        columns = {}
        for t in tables:
            columns[t] = [
                {
                    "name": r[1],
                    "type": r[2],
                    "notnull": bool(r[3]),
                    "pk": int(r[5]),
                }
                for r in conn.execute(f'PRAGMA table_info("{t}")')
            ]
        indexes = sorted(
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"
            )
        )
        migrations = [
            r[0] for r in conn.execute("SELECT name FROM migratehistory ORDER BY id")
        ]
        conn.close()
        return {
            "tables": tables,
            "columns": columns,
            "indexes": indexes,
            "migrations": migrations,
        }


def generate_event_timeline_fixture() -> dict:
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "frigate.db")
        db = SqliteDatabase(db_path)
        Router(db).run()
        models = [
            Event,
            Export,
            Notice,
            NoticeStats,
            Previews,
            Recordings,
            RecordingsToDelete,
            Regions,
            ReviewSegment,
            Timeline,
            User,
            Trigger,
        ]
        db.bind(models)

        config = FrigateConfig.parse_object(
            {
                "mqtt": {"enabled": False},
                "models": [{"devices": ["onnx:CPU"]}],
                "cameras": {
                    "front": {
                        "ffmpeg": {
                            "inputs": [
                                {"path": "rtsp://example/stream", "roles": ["detect"]}
                            ]
                        },
                        "detect": {"width": 1000, "height": 500, "fps": 5},
                    }
                },
            }
        )

        tl_q: queue.Queue = queue.Queue()
        stop = MagicMock()
        stop.is_set.return_value = True

        ev_proc = EventProcessor.__new__(EventProcessor)
        ev_proc.config = config
        ev_proc.timeline_queue = tl_q
        ev_proc.events_in_process = {}
        ev_proc.event_end_publisher = MagicMock()
        ev_proc.requestor = MagicMock()

        tl_proc = TimelineProcessor.__new__(TimelineProcessor)
        tl_proc.config = config
        tl_proc.pre_event_cache = {}

        steps = [
            (
                "tracked_object",
                "start",
                "front",
                {
                    "id": "1700000000.0-abc123",
                    "label": "person",
                    "start_time": 1700000000.0,
                    "end_time": None,
                    "frame_time": 1700000000.0,
                    "box": [100, 50, 300, 250],
                    "region": [0, 0, 500, 250],
                    "score": 0.78,
                    "computed_score": 0.78,
                    "top_score": 0.78,
                    "current_zones": [],
                    "entered_zones": [],
                    "has_clip": False,
                    "has_snapshot": False,
                    "stationary": False,
                    "attributes": {},
                    "current_attributes": [],
                    "sub_label": None,
                    "snapshot": None,
                    "snapshot_clean": False,
                    "average_estimated_speed": 0.0,
                    "velocity_angle": 0.0,
                    "max_severity": None,
                    "path_data": [],
                },
            ),
            (
                "tracked_object",
                "update",
                "front",
                {
                    "id": "1700000000.0-abc123",
                    "label": "person",
                    "start_time": 1700000000.0,
                    "end_time": None,
                    "frame_time": 1700000001.0,
                    "box": [150, 50, 350, 250],
                    "region": [0, 0, 500, 250],
                    "score": 0.86,
                    "computed_score": 0.85,
                    "top_score": 0.86,
                    "current_zones": ["driveway"],
                    "entered_zones": ["driveway"],
                    "has_clip": True,
                    "has_snapshot": True,
                    "stationary": False,
                    "attributes": {},
                    "current_attributes": [],
                    "sub_label": ["Alice", 0.91],
                    "snapshot": {
                        "score": 0.86,
                        "region": [0, 0, 500, 250],
                        "box": [150, 50, 350, 250],
                        "attributes": [],
                        "frame_time": 1700000001.0,
                        "area": 40000,
                        "current_estimated_speed": 2.5,
                    },
                    "snapshot_clean": True,
                    "average_estimated_speed": 2.5,
                    "velocity_angle": 45.0,
                    "max_severity": "alert",
                    "path_data": [[[0.25, 0.5], 1700000001.0]],
                },
            ),
            (
                "tracked_object",
                "end",
                "front",
                {
                    "id": "1700000000.0-abc123",
                    "label": "person",
                    "start_time": 1700000000.0,
                    "end_time": 1700000005.0,
                    "frame_time": 1700000005.0,
                    "box": [200, 50, 400, 250],
                    "region": [0, 0, 500, 250],
                    "score": 0.82,
                    "computed_score": 0.85,
                    "top_score": 0.86,
                    "current_zones": ["driveway"],
                    "entered_zones": ["driveway"],
                    "has_clip": True,
                    "has_snapshot": True,
                    "stationary": False,
                    "attributes": {},
                    "current_attributes": [],
                    "sub_label": ["Alice", 0.91],
                    "snapshot": {
                        "score": 0.86,
                        "region": [0, 0, 500, 250],
                        "box": [150, 50, 350, 250],
                        "attributes": [],
                        "frame_time": 1700000001.0,
                        "area": 40000,
                        "current_estimated_speed": 2.5,
                    },
                    "snapshot_clean": True,
                    "average_estimated_speed": 2.5,
                    "velocity_angle": 45.0,
                    "max_severity": "alert",
                    "path_data": [[[0.25, 0.5], 1700000001.0]],
                },
            ),
            (
                "api",
                "start",
                "front",
                {
                    "id": "1700000010.0-man001",
                    "label": "doorbell",
                    "sub_label": "visitor",
                    "camera": "front",
                    "start_time": 1700000010.0,
                    "end_time": 1700000020.0,
                    "has_clip": True,
                    "has_snapshot": False,
                    "score": 1.0,
                    "type": "api",
                },
            ),
        ]

        for source_type, event_type, camera, event_data in steps:
            if source_type == "tracked_object":
                prev = ev_proc.events_in_process.get(event_data["id"])
                tl_q.put((camera, source_type, event_type, prev, event_data))
                if event_type == "start" or event_data["id"] not in ev_proc.events_in_process:
                    ev_proc.events_in_process[event_data["id"]] = event_data
                else:
                    ev_proc.handle_object_detection(event_type, camera, event_data)
            else:
                tl_q.put((camera, source_type, event_type, {}, event_data))
                ev_proc.handle_external_detection(event_type, event_data)

        while not tl_q.empty():
            camera, source_type, event_type, prev_ev, ev_data = tl_q.get()
            if source_type == "tracked_object":
                tl_proc.handle_object_detection(camera, event_type, prev_ev, ev_data)
            else:
                tl_proc.handle_api_entry(camera, event_type, ev_data)

        db.close()
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        events_out = []
        for r in conn.execute("SELECT * FROM event ORDER BY start_time ASC"):
            d = dict(r)
            d["zones"] = json.loads(d["zones"])
            d["data"] = json.loads(d["data"])
            events_out.append(d)
        timeline_out = []
        for r in conn.execute("SELECT * FROM timeline ORDER BY rowid ASC"):
            d = dict(r)
            d["data"] = json.loads(d["data"]) if d["data"] else None
            timeline_out.append(d)
        conn.close()

        return {
            "steps": [
                {
                    "source_type": s[0],
                    "event_type": s[1],
                    "camera": s[2],
                    "event_data": s[3],
                }
                for s in steps
            ],
            "events": events_out,
            "timeline": timeline_out,
        }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema = generate_schema_fixture()
    (OUT_DIR / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    ev_tl = generate_event_timeline_fixture()
    (OUT_DIR / "event_timeline.json").write_text(json.dumps(ev_tl, indent=2) + "\n")
    print(f"Wrote golden fixtures to {OUT_DIR}")


if __name__ == "__main__":
    main()
