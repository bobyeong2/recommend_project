"""merge watchlists and not_interesteds heads

Revision ID: 75ff01b022c3
Revises: 59785583ebda, a41d907bef32
Create Date: 2026-12-30 06:54:20.591935

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '75ff01b022c3'
down_revision: Union[str, None] = ('59785583ebda', 'a41d907bef32')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
