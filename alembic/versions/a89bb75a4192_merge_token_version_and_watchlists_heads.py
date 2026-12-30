"""merge token_version and watchlists heads

Revision ID: a89bb75a4192
Revises: 381072040bef
Create Date: 2026-12-30 06:42:22.801525

watchlists(59785583ebda)가 되돌려지면서 이 리비전이 참조하던 파일이
삭제돼 down_revision을 남아있는 쪽(381072040bef) 하나로 고침.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a89bb75a4192'
down_revision: Union[str, None] = '381072040bef'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
