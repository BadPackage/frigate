import peewee as pw

SQL = pw.SQL


def migrate(migrator, database, fake=False, **kwargs):
    migrator.sql('ALTER TABLE "event" DROP COLUMN "plus_id"')


def rollback(migrator, database, fake=False, **kwargs):
    migrator.sql('ALTER TABLE "event" ADD COLUMN "plus_id" VARCHAR(30)')
