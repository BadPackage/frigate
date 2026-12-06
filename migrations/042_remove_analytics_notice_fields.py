"""Peewee migrations -- 042_remove_analytics_notice_fields.py."""

import peewee as pw

SQL = pw.SQL

REPORTED_COLUMNS = (
    "reported_occurrences",
    "reported_acknowledgements",
    "reported_mutes",
)


def migrate(migrator, database, fake=False, **kwargs):
    # the analytics reporter is gone, so its prompt notice has no kind to load
    migrator.sql('DELETE FROM "notice" WHERE "kind" = \'analytics_prompt\'')
    migrator.sql('DELETE FROM "noticestats" WHERE "kind" = \'analytics_prompt\'')

    for column in REPORTED_COLUMNS:
        migrator.sql(f'ALTER TABLE "noticestats" DROP COLUMN "{column}"')


def rollback(migrator, database, fake=False, **kwargs):
    for column in REPORTED_COLUMNS:
        migrator.sql(
            f'ALTER TABLE "noticestats" ADD COLUMN "{column}" INTEGER NOT NULL DEFAULT 0'
        )
