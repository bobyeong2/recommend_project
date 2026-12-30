"""merge token_version and watchlists heads

Revision ID: a89bb75a4192
Revises: 381072040bef, 59785583ebda
Create Date: 2026-12-30 06:42:22.801525

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a89bb75a4192'
down_revision: Union[str, None] = ('381072040bef', '59785583ebda')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
