"""add token_version to users for session revocation

Revision ID: 381072040bef
Revises: f85d5cfe0961
Create Date: 2026-12-30 04:23:58.984516

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '381072040bef'
down_revision: Union[str, None] = 'f85d5cfe0961'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('users', sa.Column('token_version', sa.Integer(), server_default='0', nullable=False))


def downgrade() -> None:
    op.drop_column('users', 'token_version')
