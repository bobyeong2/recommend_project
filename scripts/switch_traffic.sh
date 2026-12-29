#!/bin/bash

# Nginx Upstream 전환 스크립트
# Usage: ./switch_traffic.sh [blue|green]
#
# nginx.conf 자체를 sed로 편집하지 않음: Linux에서 sed -i는 임시 파일을 쓴 뒤
# rename하는 방식이라 inode가 바뀌는데, 단일 파일을 바인드 마운트한 컨테이너는
# 기존 inode를 계속 참조해서 nginx -s reload를 해도 실제로는 예전 설정을 보는
# 경우가 있음. 대신 디렉터리째 바인드 마운트된 nginx/active/ 안의 파일을
# "새 임시파일 작성 후 같은 디렉터리 안에서 rename"으로 교체함 - 디렉터리
# 바인드 마운트는 이 변경을 정상적으로 반영함.
#
# 원하는 최종 상태를 그대로 써버리므로 몇 번을 반복 호출해도(재시도 등) 항상
# 같은 결과로 수렴함 (멱등적).

set -euo pipefail

COLOR="${1:-}"
PROJECT_DIR="${DEPLOY_PROJECT_DIR:-/home/deploy/bob_project}"
ACTIVE_DIR="$PROJECT_DIR/nginx/active"
ACTIVE_FILE="$ACTIVE_DIR/upstream.conf"

if [ "$COLOR" != "blue" ] && [ "$COLOR" != "green" ]; then
    echo "Usage: $0 [blue|green]"
    exit 1
fi

echo "===== Switching traffic to $COLOR ====="

TMP_FILE="$(mktemp "$ACTIVE_DIR/upstream.conf.tmp.XXXXXX")"
BACKUP_FILE="$ACTIVE_FILE.bak"
trap 'rm -f "$TMP_FILE"' EXIT
echo "server bob_app_${COLOR}:8000;" > "$TMP_FILE"
if ! cp "$ACTIVE_FILE" "$BACKUP_FILE" || ! mv -f "$TMP_FILE" "$ACTIVE_FILE"; then
    rm -f "$BACKUP_FILE"
    exit 1
fi

# 새로 작성한 설정이 유효한지 먼저 검증한 뒤에만 reload (잘못된 설정으로
# reload를 시도하면 nginx가 기존 워커를 유지하긴 하지만, 애초에 검증해서
# 실패를 더 일찍, 더 명확하게 드러내는 편이 나음). 검증이나 reload가 실패하면
# 디스크의 upstream.conf가 이미 새 색상으로 바뀐 뒤라, 복원하지 않으면
# "실제로 서빙 중인 색상"과 "파일에 적힌 색상"이 어긋난 채로 남게 됨.
if ! docker exec bob_nginx nginx -t || ! docker exec bob_nginx nginx -s reload; then
    mv -f "$BACKUP_FILE" "$ACTIVE_FILE"
    echo "✗ nginx 검증 또는 reload 실패 - 이전 설정 복원" >&2
    exit 1
fi
rm -f "$BACKUP_FILE"

echo "✓ Traffic switched to bob_app_$COLOR"
