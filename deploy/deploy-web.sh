#!/usr/bin/env bash
# Publish the video page (web/index.html) + the videos it links (logs/*.mp4) on the shared EC2
# host: Caddy file_server at https://cave.16-76-185-174.sslip.io (HTTPS via sslip.io).
set -euo pipefail
HOST=ec2-user@16.76.185.174
KEY=~/.ssh/kakabot-exchange.pem
cd "$(dirname "$0")/.."
# the videos the page links to must all exist locally
vids=$(grep -o 'videos/[A-Za-z0-9_.-]*\.mp4' web/index.html | sort -u | sed 's#videos/##')
for v in $vids; do [ -f "logs/$v" ] || { echo "missing logs/$v"; exit 1; }; done
rm -rf /tmp/cave-web && mkdir -p /tmp/cave-web/videos
cp web/index.html /tmp/cave-web/
for v in $vids; do cp "logs/$v" /tmp/cave-web/videos/; done
tar -czf /tmp/cave-web.tgz -C /tmp/cave-web . -C "$PWD/deploy" cave.caddy
scp -i "$KEY" -q /tmp/cave-web.tgz "$HOST":/tmp/
ssh -i "$KEY" "$HOST" '
  rm -rf /tmp/cave-web && mkdir /tmp/cave-web && tar -xzf /tmp/cave-web.tgz -C /tmp/cave-web &&
  sudo install -m 644 /tmp/cave-web/cave.caddy /etc/caddy/sites/cave.caddy && rm /tmp/cave-web/cave.caddy &&
  sudo rm -rf /srv/cave && sudo cp -r /tmp/cave-web /srv/cave &&
  sudo find /srv/cave -type d -exec chmod 755 {} + && sudo find /srv/cave -type f -exec chmod 644 {} + &&
  sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null &&
  sudo systemctl reload caddy && rm -rf /tmp/cave-web /tmp/cave-web.tgz && echo deployed'
echo "https://cave.16-76-185-174.sslip.io"
