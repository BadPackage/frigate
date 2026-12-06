"""Peewee migrations -- 010_add_plus_image_id.py."""

import peewee as pw

SQL = pw.SQL


def migrate(migrator, database, fake=False, **kwargs):
    # Databases from before the Frigate+ removal list this migration as
    # applied, and the router replays every applied migration at startup, so
    # the file has to stay. Raw SQL keeps the dropped field off the Event
    # model (removed in 043).
    migrator.sql('ALTER TABLE "event" ADD COLUMN "plus_id" VARCHAR(30)')


def rollback(migrator, database, fake=False, **kwargs):
    migrator.sql('ALTER TABLE "event" DROP COLUMN "plus_id"')
