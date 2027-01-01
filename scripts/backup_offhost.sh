#!/bin/bash
# MySQL 오프호스트 백업. 설정과 복구 절차는 backup_offhost.md 참고.
set -euo pipefail
umask 077
export LC_ALL=C TZ=UTC
cd "$(dirname "$0")/.."

fail() {
    echo "Off-host backup failed: $*" >&2
    exit 1
}

: "${RCLONE_REMOTE:?Set RCLONE_REMOTE}" "${BACKUP_AGE_PUBLIC_KEY:?Set BACKUP_AGE_PUBLIC_KEY}"
[[ $RCLONE_REMOTE =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*: ]] || fail "expected remote:path"
remote=${RCLONE_REMOTE%/}
[[ $remote == *: ]] && fail "use a dedicated backup directory"
mkdir -p backups
exec 9>backups/.offhost.lock
flock -n 9 || fail "cannot acquire lock (another backup running?)"

work=$(mktemp -d backups/offhost.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
stamp=$(date -u +%Y%m%dT%H%M%SZ)
name="bob_mysql_${stamp}_${work##*.}.sql.gz.age"
file="$work/$name"

# 컨테이너 내부에서만 DB 비밀번호를 읽음. 빈 덤프도 압축 전에 거부함.
docker compose -f docker-compose.yml exec -T mysql sh -c '
    export MYSQL_PWD="$MYSQL_PASSWORD"
    exec mysqldump --single-transaction --quick --no-tablespaces \
        --set-gtid-purged=OFF --hex-blob --user="$MYSQL_USER" "${MYSQL_DATABASE:-bob_movie_db}"
' > "$work/dump" || fail "mysqldump failed"
[[ -s $work/dump ]] || fail "empty dump"
gzip -c "$work/dump" | age -r "$BACKUP_AGE_PUBLIC_KEY" -o "$file" ||
    fail "gzip or age encryption failed"
rm "$work/dump"
[[ -s $file ]] || fail "empty ciphertext"

# 원격 해시 지원 여부와 무관하게 전체 바이트를 대조함. 검증 전 파일은 보존 대상에서 분리함.
rclone copy "$file" "$remote/incoming" || fail "upload failed"
verify() {
    rclone cat "$1" | cmp - "$file" || fail "download or byte comparison failed: $1"
}
verify "$remote/incoming/$name"
rclone moveto "$remote/incoming/$name" "$remote/$name" || fail "cannot publish snapshot"
verify "$remote/$name"
rm "$file"

# 전일치만 보관: 최신 KEEP_COUNT개(오늘 것 포함)만 남기고 나머지는 전부 삭제함.
# 이전의 7일+4주 단계별 보존 대신, 디스크 비용을 줄이려고 의도적으로 단순화함 -
# 복구 가능 시점이 최근 며칠로 좁아지는 트레이드오프를 감수하고 선택한 것.
readonly KEEP_COUNT=2
rclone lsf --files-only --max-depth 1 "$remote" | sort -r > "$work/list" ||
    fail "cannot list snapshots"
grep -Fxq "$name" "$work/list" || fail "verified snapshot missing from listing"
remove=()
seen=0
while IFS= read -r item; do
    [[ $item =~ ^bob_mysql_[0-9]{8}T[0-9]{6}Z_[A-Za-z0-9]{8}\.sql\.gz\.age$ ]] || continue
    (( seen += 1 ))
    (( seen > KEEP_COUNT )) && remove+=("$item")
done < "$work/list"

for item in "${remove[@]}"; do
    echo "Retention: deleting $item (older than the most recent $KEEP_COUNT snapshots)"
    rclone deletefile "$remote/$item" || fail "cannot delete $item"
done
if [[ -n ${BACKUP_HEARTBEAT_URL:-} ]]; then
    curl -fsS --max-time 30 -o /dev/null -- "$BACKUP_HEARTBEAT_URL" || fail "heartbeat failed"
fi
echo "Verified off-host backup: $name"
