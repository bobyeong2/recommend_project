"""Validate the repository migration graph without connecting to a database."""

from pathlib import Path

from alembic.script import ScriptDirectory
from alembic.util import CommandError


def check_heads(directory: Path) -> None:
    try:
        heads = ScriptDirectory(str(directory)).get_heads()
    except KeyError as exc:
        raise SystemExit(f"Alembic graph references missing revision {exc} (check down_revision)") from None
    except CommandError as exc:
        raise SystemExit(f"Invalid Alembic revision graph: {exc}") from None

    if len(heads) != 1:
        raise SystemExit(f"Expected exactly one Alembic head, found {len(heads)}: {heads}")
    print(f"Alembic head: {heads[0]}")


if __name__ == "__main__":
    check_heads(Path(__file__).resolve().parents[2] / "alembic")
