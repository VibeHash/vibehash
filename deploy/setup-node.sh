#!/usr/bin/env bash
# Set up a public Vibe Hash node on a fresh Ubuntu 24.04 server. Run it as root (or with sudo once root can't log in):
#
#   sudo bash setup-node.sh --domain node.vibehash.org [--fund vibe1...=10000] [--email you@example.com]
#
# It installs Vibe Hash from PyPI, makes the node's wallet and the network's genesis, gets a Let's Encrypt
# certificate, and runs the node as a service that serves HTTPS on port 443 and restarts itself after a crash or
# reboot. The genesis makes this node the network's first validator, with bootstrap stake (it votes, but can
# never be spent), and lets workers start with nothing and earn their stake. --fund gives one wallet VIBE to pay
# for the first training jobs, since nobody else starts with any.
#
# Running it again upgrades Vibe Hash and restarts the node; the wallet, genesis and chain are kept.
#
# It needs the other files in this folder beside it (backup.sh, healthcheck.sh, alert.sh and the vibehash-*.service and
# .timer units), so copy the whole deploy/ folder over (scp -r deploy root@SERVER:) and run deploy/setup-node.sh. They
# set up a daily backup, a five-minute health check and an alert for either failing (README, "Backups, alerts and Tor");
# the backup's remote and the alert's webhook are for you to fill in in /etc/vibehash/env afterwards.
# --enable-tor also gives the node a Tor hidden service (an .onion address), so Tor users can reach it without going
# through Cloudflare's exit-node blocks.
#
# A second network on the same server (a staging testnet beside the main one, say) is a named node with its own
# port, folders and service, sharing the server's Vibe Hash install:
#
#   sudo bash setup-node.sh --name staging --domain staging.example.org --port 8443 --chain-id example-staging-1 \
#     --stake vibe1...=10 --fund vibe1...=10000
#
# A network meant to carry value starts from a genesis made on purpose (docs/OPERATIONS.md, "Launch a mainnet"):
#
#   sudo bash setup-node.sh --domain node.example.org --chain-id example-1 \
#     --starter-job starter-mlp.json --starter-job starter-ft.json --dataset starter-ft.npz
#
# --starter-job SPEC.json (any number) puts a job in the genesis that nobody owns, paying miners new coins in rounds no
# paid job wants (`vibehash job template` writes one); it only counts when the genesis is made, as --fund does.
# --dataset FILE.npz (any number) adds a dataset to the node's store, as a starter job trained on an uploaded dataset
# needs before its first round; the store keeps it, so later runs needn't repeat it. A new genesis is then held against
# what a network meant to carry value needs (`vibehash genesis check`), and what it finds is printed.
#
# --name NAME keeps it in /var/lib/vibehash-NAME and /etc/vibehash-NAME, run by the service vibehash-node-NAME.
# --stake gives a wallet stake from the start (a fine-tune's work is checked only by staked workers, so newcomers can
# earn theirs only once someone is staked). It, like --fund, only counts when the genesis is made, the first time.
# Upgrading one node upgrades the shared install, so restart the others too (systemctl restart 'vibehash-node*') to
# run the same release.
# The domain's A record must already point at this server (or at Cloudflare's proxy, in front of it). Getting the certificate accepts Let's Encrypt's terms
# (https://letsencrypt.org/repository/). The email is optional: certificates renew by themselves, and Let's Encrypt
# only uses it for account notices.
#
# A second server for a network that already runs (a standby, or a validator to be) follows it instead of starting a
# new one: --follow fetches the network's genesis from one of its nodes and keeps that node as a peer to sync from.
#
#   sudo bash setup-node.sh --domain node2.example.org --follow https://node.example.org --genesis-hash <hex>
#
# The genesis is checked against what the seed itself says (/status) and, with --genesis-hash, against the hash you
# read from a node you already trust (its /status genesis_hash, or `vibehash admin`), so a seed that isn't the
# network's can't hand this server another chain. --fund, --stake, --economics and --chain-id only shape a new
# genesis, so they don't go with --follow. The server starts as a follower; it becomes a validator only by staking
# and joining (`vibehash validator join`), which the last lines say how to do.
#
# --model-access owner lets only a job's owner and the validators download its finished weights from this node (a
# signed request; starter jobs and jobs whose spec says "public" stay open). The default, public, lets anyone. It is
# this node's policy, not a chain rule: every node serves the weights it holds, so the weights stay closed only where
# every node of the network runs owner. Workers still get the training data and the checkpoints they train and check.
# The choice is kept in NODE_MODEL_ACCESS in /etc/vibehash/env, so running this again without the flag keeps it.
#
# --trust-proxy-dns skips the check that the domain points at this server: for a domain behind a proxy whose answers
# the check can't recognise (Cloudflare with "Always Use HTTPS" and more), when you know the record is right.
#
# Behind Cloudflare's proxy, two more options let only Cloudflare in (docs/book/nodes/public-node.md, "Cloudflare in
# front"). --cloudflare-only lets only Cloudflare's address ranges reach ports 80, 443 and --port (cloudflare-only.sh,
# refreshed weekly by vibehash-cloudflare.timer), so nobody who finds the server's address can skip Cloudflare. It is
# the server's firewall, so it covers every node on it, and it is kept: a later run without the flag stays
# Cloudflare-only while /etc/vibehash-cloudflare exists (cloudflare-only.sh --off undoes it). It refuses a domain that
# points straight at this server, whose visitors it would all turn away.
# --origin-pull-ca FILE gives the node the CA of Cloudflare's authenticated origin pulls (`vibehash tls origin-pull`
# makes it), so it takes connections from the open internet only with the client certificate Cloudflare holds: that
# shuts out a stranger's Cloudflare account pointed at this server too, which the firewall can't tell apart. Turn
# zone-level authenticated origin pulls on in Cloudflare first, or the node turns every visitor away. The CA is kept in
# /etc/vibehash/tls/origin-pull-ca.pem (/etc/vibehash-NAME/tls for a named node), so later runs keep it; delete it and
# run this again to stop.
#
# The node's service restarts it after a crash, but not after it halted on a block it couldn't save (exit status 42:
# a full disk, or a second node on its folder): starting again would only halt again every few seconds. Read the log
# (journalctl -u vibehash-node), fix the cause, and start it with systemctl.
set -euo pipefail

DOMAIN="" EMAIL="" FUND="" CHAIN_ID="vibehash-public-1" ECONOMICS="mainnet" NAME="" PORT=443 TOR="" STAKES=() TRUST_DNS=""
FOLLOW="" GENESIS_HASH="" SHAPES="" MODEL_ACCESS="" STARTERS=() DATASETS=()  # SHAPES: an option that only shapes a new genesis was given
CF_ONLY="" ORIGIN_CA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift 2 ;;
    --email) EMAIL="$2"; shift 2 ;;
    --fund) FUND="$2"; SHAPES=1; shift 2 ;;
    --chain-id) CHAIN_ID="$2"; SHAPES=1; shift 2 ;;
    --economics) ECONOMICS="$2"; SHAPES=1; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --enable-tor) TOR=1; shift ;;
    --stake) STAKES+=("$2"); SHAPES=1; shift 2 ;;
    --trust-proxy-dns) TRUST_DNS=1; shift ;;
    --follow) FOLLOW="${2%/}"; shift 2 ;;
    --genesis-hash) GENESIS_HASH="$2"; shift 2 ;;
    --model-access) MODEL_ACCESS="$2"; shift 2 ;;
    --starter-job) STARTERS+=("$2"); SHAPES=1; shift 2 ;;
    --dataset) DATASETS+=("$2"); shift 2 ;;
    --cloudflare-only) CF_ONLY=1; shift ;;
    --origin-pull-ca) ORIGIN_CA="$2"; shift 2 ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
done
if [ -z "$DOMAIN" ]; then
  echo "usage: bash setup-node.sh --domain node.example.org [--fund vibe1...=VIBE] [--email you@example.org]"
  echo "       [--name NAME --port PORT --chain-id ID] [--stake vibe1...=VIBE] [--enable-tor] [--trust-proxy-dns]"
  echo "       [--follow https://a-node-of-the-network --genesis-hash HEX] [--model-access public|owner]"
  echo "       [--starter-job SPEC.json] [--dataset FILE.npz] [--cloudflare-only] [--origin-pull-ca CA.pem]"
  exit 1
fi
[[ -z "$MODEL_ACCESS" || "$MODEL_ACCESS" =~ ^(public|owner)$ ]] || { echo "--model-access takes public or owner"; exit 1; }
[[ -z "$NAME" || "$NAME" =~ ^[a-z0-9][a-z0-9-]{0,30}$ ]] || { echo "--name takes lowercase letters, digits and dashes"; exit 1; }
[[ "$PORT" =~ ^[0-9]+$ ]] && [ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || { echo "--port takes a port number"; exit 1; }
if [ -n "$FOLLOW" ]; then
  [[ "$FOLLOW" =~ ^https?://[A-Za-z0-9.-]+(:[0-9]+)?$ ]] || { echo "--follow takes a node's address, such as https://node.example.org"; exit 1; }
  [ -z "$SHAPES" ] || { echo "--fund, --stake, --economics, --chain-id and --starter-job make a new network: not with --follow"; exit 1; }
  [ -z "$GENESIS_HASH" ] || [[ "$GENESIS_HASH" =~ ^[0-9a-f]{64}$ ]] || { echo "--genesis-hash takes 64 hex digits"; exit 1; }
elif [ -n "$GENESIS_HASH" ]; then
  echo "--genesis-hash goes with --follow"; exit 1
elif [ -n "$NAME" ] && [ "$CHAIN_ID" = "vibehash-public-1" ]; then
  echo "a named node runs its own network: give it its own --chain-id (vibehash-public-1 is the main node's)"; exit 1
fi
for f in "${STARTERS[@]}" "${DATASETS[@]}"; do
  [ -f "$f" ] || { echo "$f isn't a file"; exit 1; }
  [[ "$(basename "$f")" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "$f: name it with letters, digits, dots, dashes and underscores only"; exit 1; }
done
if [ -n "$ORIGIN_CA" ]; then
  [ -f "$ORIGIN_CA" ] && grep -q -- '-----BEGIN CERTIFICATE-----' "$ORIGIN_CA" \
    || { echo "--origin-pull-ca takes the CA certificate \`vibehash tls origin-pull\` wrote (origin-pull-ca.pem)"; exit 1; }
  ! grep -q 'PRIVATE KEY' "$ORIGIN_CA" || { echo "$ORIGIN_CA holds a private key: give the node the CA certificate alone"; exit 1; }
fi
[ "$(id -u)" = 0 ] || { echo "run it as root"; exit 1; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SHARED=(backup.sh healthcheck.sh alert.sh cloudflare-only.sh)
UNITS=(vibehash-backup.service vibehash-backup.timer vibehash-backup.path vibehash-health.service vibehash-health.timer vibehash-alert@.service)
CF_UNITS=(vibehash-cloudflare.service vibehash-cloudflare.timer)  # the server's, not one node's: installed once, unnamed
for f in "${SHARED[@]}" "${UNITS[@]}" "${CF_UNITS[@]}"; do
  [ -f "$HERE/$f" ] || { echo "$HERE/$f is missing: copy the whole deploy/ folder to the server (scp -r deploy root@SERVER:)"; exit 1; }
done

SUFFIX=${NAME:+-$NAME}  # "" for the main node, whose folders and service keep their names
DATA=/var/lib/vibehash$SUFFIX ETC=/etc/vibehash$SUFFIX VENV=/opt/vibehash SERVICE=vibehash-node$SUFFIX
VH="$VENV/bin/vibehash" WALLET="$DATA/node-wallet.json" GENESIS="$DATA/genesis.json"
if [ "$PORT" = 443 ]; then URL="https://$DOMAIN"; else URL="https://$DOMAIN:$PORT"; fi
CF_DIR=/etc/vibehash-cloudflare ORIGIN_KEPT=$ETC/tls/origin-pull-ca.pem
say() { printf '\n== %s\n' "$*"; }
if [ -z "$CF_ONLY" ] && [ -d "$CF_DIR" ]; then
  CF_ONLY=1; echo "This server lets only Cloudflare reach its web ports ($CF_DIR): keeping that (cloudflare-only.sh --off undoes it)."
fi
as_node() { (cd "$DATA" && sudo -u vibehash --preserve-env=VIBEHASH_PASSWORD,VIBEHASH_HOME,HF_HOME "$@"); }

say "Checking $DOMAIN points at this server"
POINTS_AT=$(getent ahostsv4 "$DOMAIN" | awk 'NR == 1 { print $1 }' || true)
BEHIND_CF=""
if [ -n "$TRUST_DNS" ]; then
  echo "--trust-proxy-dns: not checking ($DOMAIN resolves to ${POINTS_AT:-nothing}). Its record must point at this server."
elif ! hostname -I | tr ' ' '\n' | grep -qxF "${POINTS_AT:-none}"; then
  # Behind Cloudflare's proxy the name resolves to Cloudflare, which answers /cdn-cgi/trace itself. That's fine: it
  # passes port 80 through for the certificate, and HTTPS on 443 or 8443 on to this server. With "Always Use HTTPS"
  # on, plain http only gets a redirect, so https is asked too.
  if { curl -fsS -m 10 "http://$DOMAIN/cdn-cgi/trace" 2>/dev/null || curl -fsS -m 10 "https://$DOMAIN/cdn-cgi/trace" 2>/dev/null; } \
       | grep -q '^fl='; then
    echo "$DOMAIN is behind Cloudflare's proxy ($POINTS_AT): going on. Its record must point at this server."
    BEHIND_CF=1
  else
    echo "$DOMAIN points at ${POINTS_AT:-nothing}, not this server ($(hostname -I | awk '{ print $1 }'))."
    echo "Add an A record for it at your DNS provider, wait a few minutes, and run this again (or, behind a proxy"
    echo "whose record you know is right, add --trust-proxy-dns)."
    exit 1
  fi
fi
if [ -n "$CF_ONLY" ] && [ -z "$BEHIND_CF" ] && [ -z "$TRUST_DNS" ]; then
  echo "Cloudflare-only: $DOMAIN points straight at this server, not at Cloudflare's proxy, so its visitors would all be"
  echo "turned away. Turn the proxy on for its record (the orange cloud), or open the ports again: cloudflare-only.sh --off"
  exit 1
fi

say "Installing packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q python3-venv certbot ufw sqlite3 rclone qrencode
[ -z "$TOR" ] || apt-get install -y -q tor

say "Installing Vibe Hash"
id vibehash >/dev/null 2>&1 || useradd --system --home-dir /var/lib/vibehash --create-home --shell /usr/sbin/nologin vibehash
[ "$DATA" = /var/lib/vibehash ] || install -d -m 750 -o vibehash -g vibehash "$DATA"
[ -x "$VENV/bin/pip" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q --upgrade --no-cache-dir vibehash
"$VENV/bin/pip" show vibehash | grep '^Version'
if [ -n "$ORIGIN_CA" ] || [ -f "$ORIGIN_KEPT" ]; then  # before the firewall and the service change: the node must know it
  "$VH" node --help | grep -q -- --tls-client-ca || { echo "this Vibe Hash release has no --tls-client-ca yet, so the node"\
" can't check Cloudflare's certificate: stopping with the node, its service and the firewall as they were"; exit 1; }
fi

# The wallet's password, made once and readable only by root and the node.
install -d -m 750 -g vibehash "$ETC"
if [ ! -f "$ETC/env" ]; then
  (umask 077; printf 'VIBEHASH_PASSWORD=%s\nVIBEHASH_HOME=%s\n' "$(head -c 33 /dev/urandom | base64 | tr -d '+/=')" "$DATA" > "$ETC/env")
  chgrp vibehash "$ETC/env"
  chmod 640 "$ETC/env"
fi
# Where the backup sends the chain and the blobs, and where the alerts go: empty until you fill them in. Only keys the
# file lacks are added, so running this again keeps what you set (append, so the file keeps its mode and owner).
add_env() { grep -q "^$1=" "$ETC/env" || printf '# %s\n%s=\n' "$2" "$1" >> "$ETC/env"; }
add_env BACKUP_RCLONE_REMOTE "an rclone remote path the daily backup sends the chain and the blobs to, such as spaces:vibehash-backups/public-1 (made with: rclone config --config $ETC/rclone.conf)"
add_env ALERT_WEBHOOK "a Discord, Slack or ntfy webhook URL that is told when a backup or the health check fails"
set -a; . "$ETC/env"; set +a
# Who may download a job's finished weights. Kept in the env file, so an upgrade that doesn't repeat --model-access
# keeps the choice instead of quietly opening the weights again. Replacing a line goes through sed, which writes a
# new file, so the mode and group are set again after it.
if [ -n "$MODEL_ACCESS" ] && [ "$MODEL_ACCESS" != "${NODE_MODEL_ACCESS:-}" ]; then
  if grep -q '^NODE_MODEL_ACCESS=' "$ETC/env"; then
    sed -i "s/^NODE_MODEL_ACCESS=.*/NODE_MODEL_ACCESS=$MODEL_ACCESS/" "$ETC/env"
    chgrp vibehash "$ETC/env"; chmod 640 "$ETC/env"
  else
    printf '# who may download a job'"'"'s finished weights from this node: public or owner (setup-node.sh --model-access)\nNODE_MODEL_ACCESS=%s\n' "$MODEL_ACCESS" >> "$ETC/env"
  fi
fi
MODEL_ACCESS=${MODEL_ACCESS:-${NODE_MODEL_ACCESS:-public}}
[[ "$MODEL_ACCESS" =~ ^(public|owner)$ ]] || { echo "NODE_MODEL_ACCESS in $ETC/env is public or owner, not $MODEL_ACCESS"; exit 1; }
# The admin routes (VIBEHASH_ADMIN_TOKEN, if you put one in $ETC/env) are on a node that listens beyond this computer, and
# `vibehash node` then refuses to start without an authenticator key. So a token with no key gets one here, kept in the
# same file and so handed to the node the way the token is (EnvironmentFile). Only when it's absent: running this again
# keeps the key every admin already has in their app.
MFA_NEW=
if [ -n "${VIBEHASH_ADMIN_TOKEN:-}" ] && [ -z "${VIBEHASH_ADMIN_MFA:-}" ]; then
  VIBEHASH_ADMIN_MFA=$("$VENV/bin/python" -c "from vibehash import nodeadmin; print(nodeadmin.new_mfa_key())")
  printf '# the authenticator key for the admin routes (add it to an authenticator app: see the notes at the end)\nVIBEHASH_ADMIN_MFA=%s\n' "$VIBEHASH_ADMIN_MFA" >> "$ETC/env"
  MFA_NEW=1
fi

if [ ! -f "$WALLET" ]; then
  say "Creating the node's wallet. Write down its recovery words: they're shown only now"
  as_node "$VH" wallet create --out "$WALLET"
fi
ADDRESS=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['address'])" "$WALLET")

if [ -n "$FOLLOW" ] && [ ! -f "$GENESIS" ]; then
  say "Fetching the network's genesis from $FOLLOW"
  as_node curl -fsS -m 30 "$FOLLOW/genesis" -o "$GENESIS.part" || { echo "$FOLLOW didn't give its genesis"; exit 1; }
  GOT=$("$VENV/bin/python" -c 'import json, sys; from vibehash.ledger import Chain; print(Chain.from_genesis(json.load(open(sys.argv[1]))).genesis_hash)' "$GENESIS.part") \
    || { rm -f "$GENESIS.part"; echo "what $FOLLOW gave isn't a genesis"; exit 1; }
  SAYS=$(curl -fsS -m 30 "$FOLLOW/status" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("genesis_hash", ""))' || true)
  if [ "$GOT" != "$SAYS" ]; then
    rm -f "$GENESIS.part"; echo "$FOLLOW's genesis ($GOT) isn't the one its own status names (${SAYS:-none})"; exit 1
  fi
  if [ -n "$GENESIS_HASH" ] && [ "$GOT" != "$GENESIS_HASH" ]; then
    rm -f "$GENESIS.part"; echo "$FOLLOW runs another network: genesis $GOT, not the $GENESIS_HASH you gave"; exit 1
  fi
  [ -n "$GENESIS_HASH" ] || echo "Genesis $GOT: compare it with a node you trust (its /status genesis_hash); --genesis-hash checks it for you."
  mv "$GENESIS.part" "$GENESIS"
elif [ ! -f "$GENESIS" ]; then
  say "Creating the network's genesis"
  args=(genesis create --chain-id "$CHAIN_ID" --economics "$ECONOMICS" --out "$GENESIS"
        --bootstrap "$ADDRESS=10" --validator "$ADDRESS=$URL")
  [ -n "$FUND" ] && args+=(--alloc "$FUND")
  for s in "${STAKES[@]}"; do args+=(--stake "$s"); done
  install -d -m 750 -o vibehash -g vibehash "$DATA/starter-jobs"
  for f in "${STARTERS[@]}"; do
    install -m 640 -o vibehash -g vibehash "$f" "$DATA/starter-jobs/$(basename "$f")"
    args+=(--starter-job "$DATA/starter-jobs/$(basename "$f")")
  done
  as_node "$VH" "${args[@]}"
  say "Holding the genesis against what a network meant to carry value needs"
  as_node "$VH" genesis check "$GENESIS" || echo "(a test network fails some of these on purpose)"
elif [ ${#STARTERS[@]} -gt 0 ]; then
  echo "--starter-job only counts when the genesis is made, and $GENESIS already exists: it's left as it is"
fi

NODE_ARGS=""
[ -z "$FOLLOW" ] || NODE_ARGS="--peer $FOLLOW"  # where it syncs from (the validators it finds on chain as well)
if [ ${#DATASETS[@]} -gt 0 ]; then  # the node copies each into its store at start, and keeps it there for good
  install -d -m 750 -o vibehash -g vibehash "$DATA/datasets-in"
  for f in "${DATASETS[@]}"; do
    install -m 640 -o vibehash -g vibehash "$f" "$DATA/datasets-in/$(basename "$f")"
    NODE_ARGS="$NODE_ARGS --dataset $DATA/datasets-in/$(basename "$f")"
  done
fi

say "Opening the firewall for HTTP (certificate renewals) and HTTPS"
# SSH is opened to everyone only the first time, while the firewall is still off, so this run can't lock you out.
# Once it's on, its SSH rules are left as they are: an upgrade mustn't undo a narrower rule made afterwards (SSH
# allowed only from your own addresses, or only over Tailscale; README, "Lock down the server").
firewall=$(ufw status || true)  # read in full first: with pipefail, grep -q quitting early could fail ufw's write
if ! grep -q '^Status: active' <<<"$firewall"; then
  ufw allow OpenSSH >/dev/null
fi
if [ -n "$CF_ONLY" ]; then
  bash "$HERE/cloudflare-only.sh" "$PORT"  # ports 80 and 443, this node's and earlier ones': Cloudflare's ranges only
else
  ufw allow 80/tcp >/dev/null
  ufw allow 443/tcp >/dev/null
  [ "$PORT" = 443 ] || ufw allow "$PORT/tcp" >/dev/null
fi
ufw --force enable >/dev/null

say "Getting an HTTPS certificate for $DOMAIN"
# The node reads its own copy of the certificate; renewals (certbot's timer) refresh it and restart the node.
install -d -m 755 /etc/letsencrypt/renewal-hooks/deploy
HOOK=/etc/letsencrypt/renewal-hooks/deploy/$SERVICE.sh
cat > "$HOOK" <<EOF
#!/bin/sh
# certbot runs every deploy hook after any renewal: act only on this node's domain (RENEWED_DOMAINS is unset when
# this script runs it by hand, below).
case " \${RENEWED_DOMAINS:-$DOMAIN} " in *" $DOMAIN "*) ;; *) exit 0 ;; esac
install -d -m 750 -g vibehash $ETC/tls
install -m 640 -g vibehash /etc/letsencrypt/live/$DOMAIN/fullchain.pem $ETC/tls/cert.pem
install -m 640 -g vibehash /etc/letsencrypt/live/$DOMAIN/privkey.pem $ETC/tls/key.pem
systemctl try-restart $SERVICE 2>/dev/null || true  # (on the first install the service doesn't exist yet)
EOF
chmod 755 "$HOOK"
if [ -n "$EMAIL" ]; then contact=(-m "$EMAIL"); else contact=(--register-unsafely-without-email); fi
certbot certonly --standalone --non-interactive --agree-tos "${contact[@]}" -d "$DOMAIN" --keep-until-expiring
sh "$HOOK"
# The CA of Cloudflare's authenticated origin pulls, kept beside the certificate so later runs keep using it.
[ -z "$ORIGIN_CA" ] || install -m 644 -g vibehash "$ORIGIN_CA" "$ORIGIN_KEPT"
CLIENT_CA_ARGS=""
[ ! -f "$ORIGIN_KEPT" ] || CLIENT_CA_ARGS="--tls-client-ca $ORIGIN_KEPT"

# A Tor hidden service: Tor sends the .onion address's port 443 as it is (TCP) to the node's own HTTPS port, so TLS still
# ends at the node. The node has no plain-HTTP port to point Tor at. Its certificate is for $DOMAIN, not the .onion name,
# so a client on the .onion address trusts it by fingerprint (`vibehash setup --tls-fingerprint`), as the node prints.
ONION_ARGS=""
if [ -n "$TOR" ]; then
  say "Giving the node a Tor hidden service"
  TORDIR=/var/lib/tor/vibehash$SUFFIX
  if ! grep -qxF "HiddenServiceDir $TORDIR/" /etc/tor/torrc; then
    printf '\n# Vibe Hash node %s\nHiddenServiceDir %s/\nHiddenServicePort 443 127.0.0.1:%s\n' "$URL" "$TORDIR" "$PORT" >> /etc/tor/torrc
    systemctl restart tor
  fi
  systemctl enable tor >/dev/null 2>&1 || true
  for _ in $(seq 1 60); do [ -s "$TORDIR/hostname" ] && break; sleep 1; done
  [ -s "$TORDIR/hostname" ] || { echo "Tor didn't make $TORDIR/hostname: see journalctl -u tor"; exit 1; }
  ONION=$(tr -d '[:space:]' < "$TORDIR/hostname")
  ONION_ARGS="--onion $ONION"
fi

say "Running the node as a service"
cat > "/etc/systemd/system/$SERVICE.service" <<EOF
[Unit]
Description=Vibe Hash node ($URL)
After=network-online.target
Wants=network-online.target

[Service]
User=vibehash
Group=vibehash
EnvironmentFile=$ETC/env
WorkingDirectory=$DATA
ExecStart=$VH node --genesis $GENESIS --wallet $WALLET --data-dir $DATA/data --host 0.0.0.0 --port $PORT --announce $URL --tls-cert $ETC/tls/cert.pem --tls-key $ETC/tls/key.pem --model-access $MODEL_ACCESS $NODE_ARGS $ONION_ARGS $CLIENT_CA_ARGS
Restart=always
RestartSec=5
RestartPreventExitStatus=42
AmbientCapabilities=CAP_NET_BIND_SERVICE
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths=$DATA

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable "$SERVICE" >/dev/null
systemctl restart "$SERVICE"

say "Setting up backups, a health check and alerts"
# The scripts are shared by every node on the server; each node has its own units, filled in for its folders and URL
# (vibehash-backup-NAME.timer and so on for a named node). They run as the node's user (see vibehash-backup.service),
# which is why the node unit needs no new ReadWritePaths: it already has all of $DATA, the backup stage included.
install -d -m 755 /usr/local/lib/vibehash
install -d -m 750 -o vibehash -g vibehash "$DATA/backup"  # (the backup stage; the node writes backup requests here)
for f in "${SHARED[@]}"; do install -m 755 "$HERE/$f" /usr/local/lib/vibehash/; done
ALERT=vibehash-alert$SUFFIX@ NAMEARG=${NAME:+--name $NAME}
for f in "${UNITS[@]}"; do
  stem=${f%%[@.]*}  # vibehash-backup.timer -> vibehash-backup-staging.timer, vibehash-alert@.service -> vibehash-alert-staging@.service
  installed=$stem$SUFFIX${f#"$stem"}
  sed -e "s|@URL@|$URL|g; s|@ETC@|$ETC|g; s|@DATA@|$DATA|g; s|@ALERT@|$ALERT|g; s|@SUFFIX@|$SUFFIX|g; s|@NAMEARG@|$NAMEARG|g" \
    "$HERE/$f" > "/etc/systemd/system/$installed"
done
if [ -n "$CF_ONLY" ]; then  # the weekly refresh of Cloudflare's ranges, alerting through this node's webhook
  for f in "${CF_UNITS[@]}"; do sed -e "s|@ALERT@|$ALERT|g" "$HERE/$f" > "/etc/systemd/system/$f"; done
fi
systemctl daemon-reload
systemctl enable --now "vibehash-backup$SUFFIX.timer" "vibehash-backup$SUFFIX.path" "vibehash-health$SUFFIX.timer" >/dev/null
[ -z "$CF_ONLY" ] || systemctl enable --now vibehash-cloudflare.timer >/dev/null

say "Checking it answers"
for _ in $(seq 1 30); do
  curl -fsS "$URL/status" >/dev/null 2>&1 && break
  sleep 1
done
if status=$(curl -fsS "$URL/status" 2>/dev/null); then
  echo "$status" | python3 -c "import json, sys; s = json.load(sys.stdin); print(f\"network {s['chain_id']}, block {s['height']}, model access {s.get('model_access', 'public')}\")"
  if [ -n "$FOLLOW" ]; then
    printf '\nDone. The node address is %s, following %s\n  wallet   %s\n  logs:    journalctl -u %s -f\n' "$URL" "$FOLLOW" "$ADDRESS" "$SERVICE"
    printf 'To make it a validator once it has caught up: send its wallet at least 100 VIBE and a little for fees, then\n'
    printf '  sudo -u vibehash --preserve-env=VIBEHASH_PASSWORD,VIBEHASH_HOME %s stake --amount 100 --wallet %s --node %s\n' "$VH" "$WALLET" "$URL"
    printf '  sudo -u vibehash --preserve-env=VIBEHASH_PASSWORD,VIBEHASH_HOME %s validator join --url %s --wallet %s --node %s\n' "$VH" "$URL" "$WALLET" "$URL"
    printf '(with %s'"'"'s variables loaded: set -a; . %s; set +a). Never run this wallet on two servers at once.\n' "$ETC/env" "$ETC/env"
  else
    printf '\nDone. The node address is %s\n  validator %s\n  logs:     journalctl -u %s -f\n' "$URL" "$ADDRESS" "$SERVICE"
  fi
  if [ -n "$TOR" ]; then
    printf '  onion:    %s (port 443; trust its certificate by fingerprint, below)\n' "$ONION"
    # (`vibehash setup --tls-fingerprint` takes it with or without the colons; a renewed certificate has a new one)
    printf '  cert:     %s\n' "$(openssl x509 -in "$ETC/tls/cert.pem" -noout -fingerprint -sha256 2>/dev/null || echo 'unreadable: openssl x509 failed')"
  fi
  printf '\nStill to do:\n'
  printf '  - Turn on weekly snapshots for this droplet in the DigitalOcean control panel.\n'
  printf '  - Without BACKUP_RCLONE_REMOTE the blobs are not backed up at all. Make a remote with\n'
  printf '      rclone config --config %s/rclone.conf   (then: chgrp vibehash %s/rclone.conf; chmod 640 it)\n' "$ETC" "$ETC"
  printf '    and put BACKUP_RCLONE_REMOTE=remote:bucket/path in %s/env.\n' "$ETC"
  printf '  - Put a Discord, Slack or ntfy webhook URL in ALERT_WEBHOOK= in %s/env to hear when a backup fails or the node stalls.\n' "$ETC"
  printf '  - Try it: systemctl start vibehash-backup%s.service; journalctl -u vibehash-backup%s -n 20\n' "$SUFFIX" "$SUFFIX"
  [ -z "$CF_ONLY" ] || printf '  - Only Cloudflare can reach this server'"'"'s web ports (/usr/local/lib/vibehash/cloudflare-only.sh --off opens them).\n'
  [ -n "$CLIENT_CA_ARGS" ] || [ -z "$BEHIND_CF" ] || printf '  - Behind Cloudflare: `vibehash tls origin-pull`, then --origin-pull-ca, lets in only your zone'"'"'s connections.\n'
  if [ -n "$MFA_NEW" ]; then
    MFA_URI=$("$VENV/bin/python" -c "import sys; from vibehash import nodeadmin; print(nodeadmin.otpauth_uri(sys.argv[1], sys.argv[2]))" "$VIBEHASH_ADMIN_MFA" "$DOMAIN")
    printf '  - Add the admin routes'"'"' authenticator key to an authenticator app (shown only now; it is also in %s/env):\n      %s\n' "$ETC" "$MFA_URI"
    ! command -v qrencode >/dev/null 2>&1 || qrencode -t ANSIUTF8 "$MFA_URI"
  fi
else
  echo "The node didn't answer. Its log says:"
  [ -z "$CLIENT_CA_ARGS" ] || echo "(it takes the open internet only with Cloudflare's client certificate: is zone-level Authenticated Origin Pulls on?)"
  journalctl -u "$SERVICE" -n 30 --no-pager
  exit 1
fi
