"""Peewee migrations -- 043_remove_plus_id.py."""

import peewee as pw

SQL = pw.SQL


def migrate(migrator, database, fake=False, **kwargs):
    # Frigate+ is gone, so nothing reads or writes the submission id anymore
    migrator.sql('ALTER TABLE "event" DROP COLUMN "plus_id"')


def rollback(migrator, database, fake=False, **kwargs):
    migrator.sql('ALTER TABLE "event" ADD COLUMN "plus_id" VARCHAR(30)')
