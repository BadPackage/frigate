"""Tests for the database migrations."""

import logging
import os
import tempfile
import unittest

from peewee import SqliteDatabase
from peewee_migrate import Router

from frigate.models import Event

LAST_UPSTREAM_MIGRATION = "042_remove_analytics_notice_fields"


class TestDbMigrations(unittest.TestCase):
    def setUp(self):
        del logging.getLogger("peewee_migrate").handlers[:]
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)

    def tearDown(self):
        os.remove(self.db_path)

    def migrate(self, name: str | None = None) -> SqliteDatabase:
        """Run the migrations up to name, or all of them, as startup does."""
        db = SqliteDatabase(self.db_path)
        Router(db).run(name)
        return db

    def event_columns(self, db: SqliteDatabase) -> list[str]:
        return [column.name for column in db.get_columns("event")]

    def test_a_database_with_frigate_plus_history_still_starts(self):
        # a database last migrated before the Frigate+ removal has 010 in its
        # history and the plus_id column on event
        db = self.migrate(LAST_UPSTREAM_MIGRATION)
        self.assertIn("plus_id", self.event_columns(db))
        db.close()

        db = self.migrate()

        self.assertNotIn("plus_id", self.event_columns(db))
        with db.bind_ctx([Event]):
            self.assertEqual(Event.select().count(), 0)
        db.close()

    def test_a_new_database_has_no_frigate_plus_column(self):
        db = self.migrate()

        self.assertNotIn("plus_id", self.event_columns(db))
        db.close()

    def test_the_event_model_matches_the_migrated_table(self):
        db = self.migrate()

        model_columns = {field.column_name for field in Event._meta.sorted_fields}
        self.assertEqual(model_columns, set(self.event_columns(db)))
        db.close()


if __name__ == "__main__":
    unittest.main()
