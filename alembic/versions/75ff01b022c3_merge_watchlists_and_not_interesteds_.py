"""merge token_version and not_interesteds heads

Revision ID: 75ff01b022c3
Revises: a89bb75a4192, a41d907bef32
Create Date: 2026-12-30 06:54:20.591935

원래 watchlists(59785583ebda)와 not_interesteds(a41d907bef32)를 합치는
리비전이었으나, watchlists가 되돌려지면서 그 자리를 대신하는
token_version 리비전(a89bb75a4192)과 not_interesteds를 합치도록 고침.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '75ff01b022c3'
down_revision: Union[str, None] = ('a89bb75a4192', 'a41d907bef32')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
