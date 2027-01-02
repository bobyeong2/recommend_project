FROM debian:12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        age ca-certificates curl diffutils gzip rclone util-linux \
    && install -d -m 0755 /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod 0644 /etc/apt/keyrings/docker.asc \
    && printf '%s\n' \
        'Types: deb' \
        'URIs: https://download.docker.com/linux/debian' \
        'Suites: bookworm' \
        'Components: stable' \
        "Architectures: $(dpkg --print-architecture)" \
        'Signed-By: /etc/apt/keyrings/docker.asc' > /etc/apt/sources.list.d/docker.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends docker-ce-cli docker-compose-plugin \
    && docker compose version \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /repo
ENTRYPOINT ["bash", "scripts/backup_offhost.sh"]
