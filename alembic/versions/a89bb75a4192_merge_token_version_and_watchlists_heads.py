"""merge token_version and watchlists heads

Revision ID: a89bb75a4192
Revises: 381072040bef
Create Date: 2026-12-30 06:42:22.801525

이 리비전은 원래 token_version(381072040bef)과 watchlists(59785583ebda) 두
head를 합치는 병합 리비전이었음. 이후 PR #67에서 watchlists 기능 자체가
되돌려지면서 59785583ebda 마이그레이션 파일이 삭제됐는데, 이 파일이 여전히
그 리비전을 down_revision으로 참조하고 있어서 `alembic`이 "Revision
59785583ebda ... is not present"로 크래시했음 (모든 브랜치의 CI를 막던
원인). upgrade/downgrade가 둘 다 no-op이라 리비전 ID는 그대로 두고
down_revision만 남아있는 쪽(381072040bef) 하나로 고쳐서 단순 리비전으로
되돌림.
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
