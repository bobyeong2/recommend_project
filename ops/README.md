# One-shot MySQL backup

## docker run example

Run from the deployed repo root with the stack running and its populated
`.env` present. Compose validates required variables even for `exec`.
The script reads database credentials inside MySQL. Keep the repo writable
for the lock and temporary plaintext dump under `backups/`. Use only trusted
checkouts and images because the Docker socket grants control of the host daemon.

Check the project before running. These commands work in Bash and PowerShell.

```sh
docker inspect -f '{{json .Config.Labels}}' bob_mysql
docker build -t bob-backup:local -f ops/backup.Dockerfile ops
```

The examples assume the `com.docker.compose.project` label is `recommend_project`. If different, use the
printed value in both commands below. The socket connects to the running
daemon. With the repo mounted at `/repo`, Compose could infer project `repo`
from the directory. Setting `COMPOSE_PROJECT_NAME` explicitly lets
`docker compose -f docker-compose.yml exec -T mysql` find the existing
project's MySQL service regardless of the mount name.

In Bash on Linux, replace the recipient with your age public key. Keep the
private key offline. Export `BACKUP_HEARTBEAT_URL` first if using a heartbeat.

```bash
mkdir -p "$HOME/bob-backup/snapshots"
printf '[archive]\ntype = local\n' > "$HOME/bob-backup/rclone.conf"
export BACKUP_AGE_PUBLIC_KEY='age1_REPLACE_WITH_PUBLIC_KEY'

docker run --rm \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v "$PWD:/repo" -w /repo \
  -v "$HOME/bob-backup/snapshots:/destination" \
  -v "$HOME/bob-backup/rclone.conf:/etc/rclone.conf:ro" \
  -e COMPOSE_PROJECT_NAME=recommend_project \
  -e RCLONE_CONFIG=/etc/rclone.conf \
  -e RCLONE_REMOTE=archive:/destination/mysql \
  -e BACKUP_AGE_PUBLIC_KEY -e BACKUP_HEARTBEAT_URL \
  bob-backup:local
```

Look for `Verified off-host backup` and a `.sql.gz.age` file in
`snapshots/mysql/`. Use a dedicated directory because retention keeps only
the newest two matching snapshots. This local test shares the host's failure
risk. For cloud storage, configure `[archive]` with the provider's remote type
and credentials in rclone.conf, set the appropriate remote path (for example
`archive:my-bucket/mysql`) and omit the destination mount. Allow config writes
if the provider refreshes tokens. The script and image stay unchanged.

## Windows Task Scheduler example

Use Docker Desktop in Linux container mode with the same running stack.
Run the build and project check above from the deployed repo root in PowerShell.
Run the following there once, replacing the public key. It creates a local
config and a task script under `C:\BobBackup` and records the checkout path.
The task refreshes an LF-only copy of the shell script for Windows checkouts
with CRLF endings. Keep the original checkout in place.

```powershell
New-Item -ItemType Directory -Force C:\BobBackup\snapshots | Out-Null
Set-Content C:\BobBackup\rclone.conf -Encoding ascii -Value '[archive]', 'type = local'
Set-Content C:\BobBackup\repo.txt -Encoding UTF8 -Value (Get-Location).Path
@'
$ErrorActionPreference = 'Stop'
$repo = Get-Content C:\BobBackup\repo.txt
$source = [IO.File]::ReadAllText("$repo\scripts\backup_offhost.sh")
[IO.File]::WriteAllText('C:\BobBackup\backup.sh', $source.Replace("`r`n", "`n"))
$env:BACKUP_AGE_PUBLIC_KEY = 'age1_REPLACE_WITH_PUBLIC_KEY'
# Optional: $env:BACKUP_HEARTBEAT_URL = 'https://your-heartbeat-endpoint'
docker run --rm `
  -v /var/run/docker.sock:/var/run/docker.sock `
  -v "${repo}:/repo" -w /repo `
  -v C:\BobBackup\backup.sh:/repo/scripts/backup_offhost.sh:ro `
  -v C:\BobBackup\snapshots:/destination `
  -v C:\BobBackup\rclone.conf:/etc/rclone.conf:ro `
  -e COMPOSE_PROJECT_NAME=recommend_project `
  -e RCLONE_CONFIG=/etc/rclone.conf `
  -e RCLONE_REMOTE=archive:/destination/mysql `
  -e BACKUP_AGE_PUBLIC_KEY -e BACKUP_HEARTBEAT_URL `
  bob-backup:local
exit $LASTEXITCODE
'@ | Set-Content C:\BobBackup\run.ps1 -Encoding UTF8
powershell.exe -NoProfile -File C:\BobBackup\run.ps1
```

After verifying the manual run, register the task under the Docker Desktop
user. Task Scheduler uses local time. On a Korea Standard Time host (UTC+9,
no daylight saving), 09:00 and 21:00 match 00:00 and 12:00 UTC. On a UTC
host use `/ST 00:00`. The user must be logged in and Docker Desktop running
at both times. Ensure local PowerShell policy permits the task script.

```powershell
schtasks /create /TN BobMySQLBackup /SC HOURLY /MO 12 /ST 09:00 /IT /TR "powershell.exe -NoProfile -File C:\BobBackup\run.ps1"
```
