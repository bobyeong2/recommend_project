"""add not_interesteds table

Revision ID: a41d907bef32
Revises: f85d5cfe0961

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a41d907bef32'
down_revision: Union[str, None] = 'f85d5cfe0961'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table('not_interesteds',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('movie_id', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.ForeignKeyConstraint(['movie_id'], ['movies.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('user_id', 'movie_id', name='unique_user_movie_not_interested')
    )
    op.create_index(op.f('ix_not_interesteds_movie_id'), 'not_interesteds', ['movie_id'], unique=False)
    op.create_index(op.f('ix_not_interesteds_user_id'), 'not_interesteds', ['user_id'], unique=False)


def downgrade() -> None:
    op.drop_table('not_interesteds')
