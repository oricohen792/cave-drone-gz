#!/usr/bin/env bash
# Publish the video page (web/index.html) + the videos it links (logs/*.mp4) on the shared EC2
# host: Caddy file_server at https://cave.16-76-185-174.sslip.io (HTTPS via sslip.io).
set -euo pipefail
HOST=ec2-user@16.76.185.174
KEY=~/.ssh/kakabot-exchange.pem
cd "$(dirname "$0")/.."
# the videos the page links to must all exist locally
vids=$(grep -oh 'videos/[A-Za-z0-9_.-]*\.mp4' web/*.html | sort -u | sed 's#videos/##')
for v in $vids; do [ -f "logs/$v" ] || { echo "missing logs/$v"; exit 1; }; done
rm -rf /tmp/cave-web && mkdir -p /tmp/cave-web/videos
cp web/*.html /tmp/cave-web/
for v in $vids; do cp "logs/$v" /tmp/cave-web/videos/; done
# every other recording the simulation made (logs/*.mp4) goes up too, listed in videos/list.json
# (videos.html shows them under "all recordings", newest first)
for f in logs/*.mp4; do [ -f "$f" ] && cp -n "$f" /tmp/cave-web/videos/; done
PYTHON=$(for c in python python3; do "$c" -c 1 >/dev/null 2>&1 && { echo "$c"; break; }; done)
D=$(cygpath -w /tmp/cave-web/videos 2>/dev/null || echo /tmp/cave-web/videos) "$PYTHON" - <<'PY'
import json, os, time
d = os.environ["D"]
items = []
for n in os.listdir(d):
    if n.endswith(".mp4"):
        src = os.path.join("logs", n)
        t = os.path.getmtime(src) if os.path.exists(src) else os.path.getmtime(os.path.join(d, n))
        items.append({"file": n, "mtime": int(t), "mb": round(os.path.getsize(os.path.join(d, n)) / 1e6, 1),
                      "date": time.strftime("%d.%m.%Y %H:%M", time.localtime(t))})
items.sort(key=lambda i: -i["mtime"])
json.dump(items, open(os.path.join(d, "list.json"), "w"), ensure_ascii=False, indent=1)
print(len(items), "videos")
PY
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
