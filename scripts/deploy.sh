#!/bin/bash

# Blue-Green 배포 스크립트
# Usage: ./deploy.sh [blue|green] [commit_sha]

set -euo pipefail

COLOR="${1:-}"
COMMIT_SHA="${2:-}"
# Jenkinsfile의 DEPLOY_DIR과 값이 같아야 함 - 두 곳에 따로 하드코딩하는 대신
# 환경변수로 덮어쓸 수 있게 해 단일 설정 지점을 둠
PROJECT_DIR="${DEPLOY_PROJECT_DIR:-/home/deploy/bob_project}"

if [ "$COLOR" != "blue" ] && [ "$COLOR" != "green" ]; then
    echo "Usage: $0 [blue|green] [commit_sha]"
    exit 1
fi

echo "===== Deploying $COLOR ====="
cd "$PROJECT_DIR"

if [ -n "$COMMIT_SHA" ]; then
    git fetch origin main
    git checkout "$COMMIT_SHA"
else
    git pull origin main
fi

# nginx/active/upstream.conf는 git에 커밋되지 않음 (switch_traffic.sh가 배포 서버에서
# 직접 덮어쓰는 런타임 상태라서 git pull과 충돌하지 않도록 .gitignore 처리됨).
# 최초 1회(또는 디렉터리가 비어있는 경우) 기본값(blue)으로 부트스트랩함.
if [ ! -f "nginx/active/upstream.conf" ]; then
    echo "Bootstrapping nginx/active/upstream.conf from default (blue)..."
    cp nginx/active/upstream.conf.default nginx/active/upstream.conf
fi

# 공유 의존성(mysql/redis)과 nginx가 아직 없다면 함께 올림. --no-deps로
# 애플리케이션 컨테이너만 기동/재생성해, 운영 중인 공유 인프라가 의도치
# 않게 재생성되는 것을 막음.
echo "Ensuring shared infrastructure (mysql/redis/nginx) is up..."
docker compose -f docker-compose.blue-green.yml up -d mysql redis nginx

# 이미지 빌드 → DB 마이그레이션 → 컨테이너 시작 순서로 분리함. blue/green이 DB를
# 공유하므로, 새 컬러가 트래픽을 받기 전에 (이미 서빙 중인 반대 컬러가 아직
# 구버전 스키마를 쓰는 동안) 마이그레이션이 적용되어 있어야 함.
echo "Building bob_app_$COLOR image..."
docker compose -f docker-compose.blue-green.yml build "bob_app_$COLOR"

echo "Running DB migrations..."
docker compose -f docker-compose.blue-green.yml run --rm --no-deps "bob_app_$COLOR" alembic upgrade head

echo "Starting bob_app_$COLOR..."
docker compose -f docker-compose.blue-green.yml up -d --no-deps "bob_app_$COLOR"

# Health check waiting
echo "Waiting for container to be ready....."
if ./scripts/health_check.sh "$COLOR"; then
    echo "===== DEPLOYMENT of $COLOR completed successfully ====="
else
    echo "===== DEPLOYMENT of $COLOR failed ====="
    exit 1
fi
