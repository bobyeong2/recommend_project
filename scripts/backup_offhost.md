# MySQL 오프호스트 백업 (#122)

목표는 RPO 24시간, RTO 12시간이다. UTC 00시와 12시에 전체 덤프를 저장한다.
시점 복구는 지원하지 않는다. 실제 복구 시간에는 새 VM 준비와 다운로드도 포함한다.

## 설치

1. UTC 기준으로 cron이 실행되는 Linux 서버에서 Bash 4.4 이상, GNU coreutils,
   flock, gzip, cmp, curl, age, rclone과 Docker Compose를 준비한다.
   실행 계정에서 프로젝트 루트의 `docker compose -f docker-compose.yml ps mysql`로
   운영 MySQL이 보이는지 확인한다. backups에 평문 SQL과 암호문을 위한 공간이 필요하다.
2. 별도 복구 장비에서 `age-keygen -o identity.txt`로 키를 만들고 개인키와 원격
   계정 복구 수단을 VM 밖에 안전하게 보관한다. 키 교체 후에도 이전 백업의 키를 유지한다.
3. cron 실행 계정으로 `rclone config`를 실행한다. VM과 독립된 저장소에 이 DB만
   사용하는 전용 경로를 지정한다. 목록 조회, 읽기, 쓰기, 이동 및 삭제 권한이 필요하다.
   가능하면 저장소 자체 버전 관리도 켠다.
4. `~/.config/bob-backup.env`를 권한 600으로 만들고 .env.example의 백업 변수
   세 개만 Bash 문법으로 작성한다. 값은 작은따옴표로 감싼다. RCLONE_REMOTE는
   `myremote:bob-backups/` 형식이고 BACKUP_AGE_PUBLIC_KEY에는 공개키만 넣는다.
   BACKUP_HEARTBEAT_URL은 비워도 된다. 스크립트는 내보낸 환경변수를 사용한다.
5. 프로젝트 루트에서 아래 명령을 실행하고 아래 복구 훈련까지 통과한 뒤
   backup_offhost.cron.example의 경로를 맞춰 사용자 crontab에 설치한다.

```bash
(set -ea; source "$HOME/.config/bob-backup.env"; bash scripts/backup_offhost.sh)
```

성공 신호 간격은 12시간에 실행 여유 시간을 더해 감시한다. 누락 시
`~/backup_offhost.log`를 확인하고 원인을 해결한 뒤 위 명령으로 즉시 재시도한다.
신호 전송 자체가 실패해도 이미 저장된 백업은 남는다. 로그 순환도 설정한다.

## 검증과 자동 삭제

incoming에서 한 번, 최종 경로에서 한 번 전체 암호문을 다시 읽어 비교하므로
다운로드 비용을 확인한다. 실패한 incoming 잔여물은 수동 점검한다.
첫 실행부터 최종 경로 바로 아래의 `bob_mysql_YYYYMMDDTHHMMSSZ_XXXXXXXX.sql.gz.age`
(X는 영숫자)만 정리한다. **전일치만 보관**하는 정책으로, 최신순으로 정렬해
가장 최근 `KEEP_COUNT`(기본 2)개만 남기고 나머지는 로그에 이름을 기록한 뒤
개별 삭제한다 - 스토리지 비용을 줄이기 위한 의도적인 단순화이며, 그만큼
복구 가능 시점이 최근 며칠로 좁아지는 트레이드오프를 감수한 것이다(날짜/요일별
단계적 보존은 적용하지 않음). 저장 공간 여유가 있고 더 긴 복구 시점이
필요해지면 `KEEP_COUNT`를 늘리거나 날짜 기반 보존으로 되돌릴 수 있다.
수동 보관본은 다른 경로에 둔다.

## 매주 원격 사본으로 복구 훈련

복구 장비에 이 저장소와 Docker, mysql:8.0 이미지, OpenSSL, age, gzip,
rclone을 준비한다. 별도로 읽기 가능한 원격을 설정하고 RCLONE_REMOTE와
AGE_IDENTITY(개인키 파일 경로)를 지정한다. 저장소 루트의 Bash에서 실행한다.

```bash
(
    set -euo pipefail
    umask 077
    remote=${RCLONE_REMOTE%/}
    rclone lsf --files-only "$remote"
    read -rp '검증할 파일명: ' name
    [[ $name =~ ^bob_mysql_[0-9]{8}T[0-9]{6}Z_[A-Za-z0-9]{8}\.sql\.gz\.age$ ]]
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    rclone copyto "$remote/$name" "$tmp/dump.age"
    age -d -i "$AGE_IDENTITY" "$tmp/dump.age" | gzip -dc > "$tmp/dump.sql"
    bash scripts/restore_drill.sh "$tmp/dump.sql"
)
```

파일 입력 모드는 운영 DB와의 실시간 건수 비교를 생략한다. 격리된 MySQL에서
주요 테이블이 비어 있지 않은지, 외래키와 조인 조회가 정상인지 확인한다.
성공 메시지와 소요 시간을 기록한다. 종료 시 임시 파일과 테스트 컨테이너가 제거된다.
인자 없이 실행하면 기존 운영 DB 덤프 및 건수 비교 방식이 유지된다.
