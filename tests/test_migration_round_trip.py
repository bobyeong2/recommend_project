from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory


def test_token_version_round_trip():
    scripts = ScriptDirectory(str(Path(__file__).resolve().parents[1] / "alembic"))
    migration = scripts.get_revision("381072040bef").module
    # Run only this revision against a minimal stand-in for its parent schema.
    with sa.create_engine("sqlite://").begin() as connection:
        connection.exec_driver_sql("CREATE TABLE users (id INTEGER PRIMARY KEY)")
        connection.exec_driver_sql("INSERT INTO users (id) VALUES (1)")

        def columns():
            return {c["name"]: c for c in sa.inspect(connection).get_columns("users")}

        with Operations.context(MigrationContext.configure(connection)):
            for step in (migration.upgrade, migration.downgrade, migration.upgrade):
                step()
                if step is migration.downgrade:
                    assert set(columns()) == {"id"}
                else:
                    assert not columns()["token_version"]["nullable"]
                    assert connection.scalar(sa.text("SELECT token_version FROM users")) == 0
