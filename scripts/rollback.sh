#!/bin/bash

# 롤백 스크립트
# Usage: ./rollback.sh [blue|green]
# FROM_COLOR: 방금 실패한(또는 롤백하고 싶은) 색상. TO_COLOR(반대 색)로 되돌림.

set -euo pipefail

FROM_COLOR="${1:-}"

if [ "$FROM_COLOR" != "blue" ] && [ "$FROM_COLOR" != "green" ]; then
    echo "Usage: $0 [blue|green]"
    exit 1
fi

# 반대 색상 계산
if [ "$FROM_COLOR" = "blue" ]; then
    TO_COLOR="green"
else
    TO_COLOR="blue"
fi

echo "===== Rolling back from $FROM_COLOR to $TO_COLOR ====="

# TO_COLOR 컨테이너가 이미 중지되어 있을 수 있음 (예: 정상 배포 완료 후 이전
# 컬러를 내려놓은 상태에서 그 다음 배포가 실패해 여기로 롤백하는 경우).
# 트래픽을 넘기기 전에 반드시 기동 + 준비 상태 확인부터 함. `start`를 쓰는 이유는
# `up --build`를 쓰면 최신(어쩌면 더 망가진) 소스로 다시 빌드해버릴 수 있기 때문.
echo "Ensuring bob_app_$TO_COLOR is running..."
docker compose -f docker-compose.blue-green.yml start "bob_app_$TO_COLOR"

echo "Waiting for bob_app_$TO_COLOR to be ready..."
if ! ./scripts/health_check.sh "$TO_COLOR"; then
    echo "✗ bob_app_$TO_COLOR is not ready - aborting rollback (refusing to switch traffic to an unready target)"
    exit 1
fi

# 트래픽 전환
./scripts/switch_traffic.sh "$TO_COLOR"

# 실패한 컨테이너 중지
docker compose -f docker-compose.blue-green.yml stop "bob_app_$FROM_COLOR"

echo "✓ Rolled back to bob_app_$TO_COLOR"
