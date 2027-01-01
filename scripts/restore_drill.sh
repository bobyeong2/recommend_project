#!/bin/bash

# Run weekly. Once alerting exists, failures should page the service owner.
# Usage: bash scripts/restore_drill.sh [downloaded.sql] (see backup_offhost.md)

set -euo pipefail
umask 077
cd "$(dirname "$0")/.."

fail() {
    echo "Restore drill failed: $*" >&2
    exit 1
}

target=""
partial=""
cleanup() {
    if [ -n "$target" ]; then
        docker rm -fv "$target" >/dev/null || fail "could not remove $target and its volume"
    fi
    if [ -n "$partial" ]; then
        rm -f "$partial"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Resolve credentials inside the running Compose service (bob_mysql).
source_db() {
    docker compose -f docker-compose.yml exec -T mysql sh -c '
        export MYSQL_PWD="$MYSQL_PASSWORD"
        exec "$@" --user="$MYSQL_USER" "${MYSQL_DATABASE:-bob_movie_db}"
    ' sh "$@"
}

restored_db() {
    docker exec -i "$target" sh -c '
        export MYSQL_PWD="$MYSQL_ROOT_PASSWORD"
        exec mysql --protocol=TCP -h127.0.0.1 -uroot -BN "$@" drill
    ' sh "$@"
}

counts='SELECT (SELECT COUNT(*) FROM users), (SELECT COUNT(*) FROM movies),
               (SELECT COUNT(*) FROM user_ratings)'
case $# in
    1)
        snapshot=$1
        [[ -f $snapshot && -s $snapshot ]] || fail "missing or empty snapshot"
        echo "Offline drill: skipping live count comparison"
        ;;
    0)
        before=$(source_db mysql -BN -e "$counts") || fail "cannot read source counts"
        read -r -a expected <<< "$before"

        mkdir -p backups
        partial=$(mktemp "backups/mysql_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
        snapshot="$partial.sql"
        echo "Dumping source to $snapshot..."
        start=$SECONDS
        source_db mysqldump --single-transaction --quick --no-tablespaces \
            --set-gtid-purged=OFF --hex-blob > "$partial" || fail "mysqldump failed"
        [ -s "$partial" ] || fail "empty dump"
        mv "$partial" "$snapshot"
        partial=""
        echo "Dump completed in $((SECONDS - start))s"

        ;;
    *) fail "usage: $0 [downloaded.sql]" ;;
esac

# No Compose network, published ports or shared data volume. TCP readiness
# skips the socket-only temporary server used during MySQL initialization.
password=$(openssl rand -hex 24)
target=$(MYSQL_ROOT_PASSWORD="$password" docker create --network none \
    -e MYSQL_ROOT_PASSWORD -e MYSQL_DATABASE=drill mysql:8.0 \
    --character-set-server=utf8mb4 --collation-server=utf8mb4_unicode_ci)
docker start "$target" >/dev/null
echo "Waiting for disposable MySQL..."
attempt=0
until restored_db -e 'SELECT 1' </dev/null >/dev/null 2>&1; do
    attempt=$((attempt + 1))
    [ "$attempt" -lt 60 ] || fail "disposable MySQL did not become ready in 120s"
    sleep 2
done

start=$SECONDS
restored_db < "$snapshot" || fail "import of $snapshot failed"
echo "Restore completed in $((SECONDS - start))s"

after=$(restored_db -e "$counts") || fail "cannot read restored counts"
read -r -a actual <<< "$after"
tables=(users movies user_ratings)
for i in "${!tables[@]}"; do
    dst=${actual[i]}
    echo "${tables[i]}: restored=$dst"
    (( dst > 0 )) || fail "${tables[i]} is empty"
    if (( $# )); then continue; fi
    src=${expected[i]}
    echo "${tables[i]}: source=$src"
    # Allow 5% drift for writes between the count and the snapshot.
    (( dst * 100 >= src * 95 && dst * 100 <= src * 105 )) ||
        fail "${tables[i]} counts differ by more than 5%"
done

check_fk() {
    local orphan
    orphan=$(restored_db -e "SELECT EXISTS(
        SELECT 1 FROM $1 c LEFT JOIN $3 p ON p.id = c.$2
        WHERE p.id IS NULL)") || fail "cannot check $1.$2"
    [ "$orphan" = 0 ] || fail "orphaned $1.$2 referencing $3"
}

check_fk user_ratings user_id users
check_fk not_interesteds user_id users
check_fk training_ratings training_user_id training_users
for table in user_ratings not_interesteds training_ratings movie_external_ids movie_reviews; do
    check_fk "$table" movie_id movies
done

joined=$(restored_db -e 'SELECT 1 FROM users u
    JOIN user_ratings r ON r.user_id = u.id
    JOIN movies m ON m.id = r.movie_id LIMIT 1') || fail "smoke query failed"
[ "$joined" = 1 ] || fail "no user with a rated movie"
echo "Restore checks passed. Snapshot retained at $snapshot"
