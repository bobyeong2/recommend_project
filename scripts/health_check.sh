#!/bin/bash

# Readiness Check 스크립트 (트래픽 전환 전 게이트)
# /health는 liveness(프로세스 생존)만 확인하므로 여기서는 쓰지 않음 - DB/Redis/모델까지
# 실제로 준비됐는지 확인하는 /ready를 체크해야 아직 준비 안 된 컨테이너로 트래픽이
# 전환되는 사고를 막을 수 있음.
# Usage: ./health_check.sh [blue|green]

set -uo pipefail

COLOR="${1:-}"

if [ "$COLOR" = "blue" ]; then
    PORT=8001
elif [ "$COLOR" = "green" ]; then
    PORT=8002
else
    echo "Usage: $0 [blue|green]"
    exit 1
fi

MAX_ATTEMPTS=30
SLEEP_SECONDS=2
ATTEMPT=0

echo "Checking readiness of bob_app_$COLOR on port $PORT (timeout: ~$((MAX_ATTEMPTS * SLEEP_SECONDS))s)..."

while [ "$ATTEMPT" -lt "$MAX_ATTEMPTS" ]; do
    status=$(curl -sS --connect-timeout 2 --max-time 5 \
        --output /dev/null --write-out '%{http_code}' \
        "http://127.0.0.1:${PORT}/ready" 2>/dev/null || true)

    if [ "$status" = "200" ]; then
        echo "✓ bob_app_$COLOR is ready!"
        exit 0
    fi

    ATTEMPT=$((ATTEMPT + 1))
    echo "Attempt $ATTEMPT/$MAX_ATTEMPTS (status=${status:-none}) - Waiting..."
    sleep "$SLEEP_SECONDS"
done

echo "✗ bob_app_$COLOR failed to become ready after $((MAX_ATTEMPTS * SLEEP_SECONDS)) seconds"
exit 1
