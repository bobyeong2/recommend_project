"""baseline schema

Revision ID: 6ec4388c092f
Revises:
Create Date: 2026-12-29 11:35:04.321277

이 마이그레이션은 기존에 alembic 이력 없이 (app/scripts/create_tables.py 등으로) 수동 생성되어 온
핵심 테이블들을 "베이스라인"으로 명시적으로 생성합니다. 기존에 이미 운영 중인 DB는 다음 마이그레이션인
13eeb811d049 또는 그 이후 리비전으로 이미 stamp되어 있으므로, 이 리비전이 다시 실행되지 않습니다.
새로 구축하는 빈 DB만 이 리비전부터 시작해 `alembic upgrade head`로 전체 스키마를 만들 수 있습니다.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '6ec4388c092f'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'users',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('username', sa.String(length=50), nullable=False),
        sa.Column('email', sa.String(length=255), nullable=False),
        sa.Column('hashed_password', sa.String(length=255), nullable=False),
        sa.Column('full_name', sa.String(length=100), nullable=True),
        sa.Column('is_active', sa.Boolean(), nullable=True, server_default=sa.text('1')),
        sa.Column('is_verified', sa.Boolean(), nullable=True, server_default=sa.text('0')),
        sa.Column('role', sa.String(length=20), nullable=True, server_default='user'),
        sa.Column('created_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.Column('updated_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.Column('last_login_at', sa.Date(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_users_username'), 'users', ['username'], unique=True)
    op.create_index(op.f('ix_users_email'), 'users', ['email'], unique=True)

    op.create_table(
        'movies',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('movie_code', sa.Integer(), nullable=True),
        sa.Column('title', sa.String(length=500), nullable=False),
        sa.Column('original_title', sa.String(length=500), nullable=True),
        sa.Column('overview', sa.Text(), nullable=True),
        sa.Column('genres', sa.String(length=255), nullable=True),
        sa.Column('runtime', sa.Integer(), nullable=True),
        sa.Column('release_date', sa.Date(), nullable=True),
        sa.Column('poster_path', sa.String(length=500), nullable=True),
        sa.Column('mean_rating', sa.Float(), nullable=True),
        sa.Column('popularity', sa.Float(), nullable=True, server_default=sa.text('0')),
        sa.Column('created_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.Column('updated_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_movies_movie_code'), 'movies', ['movie_code'], unique=True)
    op.create_index(op.f('ix_movies_title'), 'movies', ['title'], unique=False)

    op.create_table(
        'training_users',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('original_user_id', sa.String(length=100), nullable=False),
        sa.Column('created_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_training_users_original_user_id'), 'training_users', ['original_user_id'], unique=True)

    op.create_table(
        'training_ratings',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('training_user_id', sa.Integer(), nullable=False),
        sa.Column('movie_id', sa.Integer(), nullable=False),
        sa.Column('rating', sa.Integer(), nullable=False),
        sa.Column('source', sa.String(length=20), nullable=True, server_default='crawled'),
        sa.Column('created_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.ForeignKeyConstraint(['training_user_id'], ['training_users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['movie_id'], ['movies.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('training_user_id', 'movie_id', name='unique_training_user_movie'),
    )
    op.create_index(op.f('ix_training_ratings_training_user_id'), 'training_ratings', ['training_user_id'], unique=False)
    op.create_index(op.f('ix_training_ratings_movie_id'), 'training_ratings', ['movie_id'], unique=False)

    # user_ratings는 의도적으로 "원래 상태"(rating=INTEGER, 인덱스명 unique_user_movie)로 생성합니다.
    # 바로 다음 리비전(13eeb811d049)이 이 테이블을 Float로 변경하고 인덱스 이름을 바꾸는 작업을 수행하기 때문입니다.
    op.create_table(
        'user_ratings',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('movie_id', sa.Integer(), nullable=False),
        sa.Column('rating', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.Column('updated_at', sa.Date(), server_default=sa.func.current_date(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['movie_id'], ['movies.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_user_ratings_user_id'), 'user_ratings', ['user_id'], unique=False)
    op.create_index(op.f('ix_user_ratings_movie_id'), 'user_ratings', ['movie_id'], unique=False)
    op.create_index('unique_user_movie', 'user_ratings', ['user_id', 'movie_id'], unique=True)


def downgrade() -> None:
    op.drop_table('user_ratings')
    op.drop_table('training_ratings')
    op.drop_table('training_users')
    op.drop_table('movies')
    op.drop_table('users')
