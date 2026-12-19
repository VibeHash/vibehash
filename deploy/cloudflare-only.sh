#!/usr/bin/env bash
# Let only Cloudflare's proxy reach this server's web ports, for nodes whose domains Cloudflare proxies. Run as root:
#
#   cloudflare-only.sh [PORT...]   ports 80 and 443, the PORTs and those of earlier runs: Cloudflare's addresses only
#   cloudflare-only.sh --off       open them to everyone again, and stop the weekly refresh
#
# setup-node.sh --cloudflare-only runs it, and vibehash-cloudflare.timer runs it again every week, since Cloudflare
# adds an address range now and then (https://www.cloudflare.com/ips/). Without it, anyone who finds the server's
# address skips Cloudflare: its DDoS protection, its WAF rules, its blocks. With it, they can't connect at all.
#
# This is a firewall, so it proves only that a connection came from Cloudflare's network, not through your zone: a
# stranger's Cloudflare account can still be pointed at the address. The node's --tls-client-ca (authenticated origin
# pulls, setup-node.sh --origin-pull-ca) closes that.
#
# A fetch that fails, or a list too short or not made of address ranges, changes nothing: a bad answer must never
# shut Cloudflare out. New rules go in before old ones come out, for the same reason. SSH is left alone, and so is
# loopback, where Tor's hidden service connects. A tailnet (the tailscale0 interface) keeps reaching the ports too:
# behind Cloudflare, that's where a node's admins come from (nodeadmin.py), and it isn't the open internet.
#
# It keeps the ports, and the rules it added, in $VIBEHASH_CLOUDFLARE_DIR (default /etc/vibehash-cloudflare), so a
# later run replaces exactly its own rules, and a server whose folder exists stays Cloudflare-only when setup-node.sh
# upgrades it.
set -euo pipefail

DIR=${VIBEHASH_CLOUDFLARE_DIR:-/etc/vibehash-cloudflare}
TAG=vibehash-cloudflare
MIN_V4=10 MIN_V6=4  # Cloudflare publishes 15 and 7 (2026); far fewer means the fetch went wrong

[ "$(id -u)" = 0 ] || { echo "run it as root"; exit 1; }

kept_ports() { [ -f "$DIR/ports" ] && cat "$DIR/ports" || true; }
kept_rules() { [ -f "$DIR/rules" ] && cat "$DIR/rules" || true; }
kept_tailnet() { [ -f "$DIR/tailnet" ] && cat "$DIR/tailnet" || true; }

if [ "${1:-}" = --off ]; then
  [ $# = 1 ] || { echo "--off takes nothing else"; exit 1; }
  ports=$(printf '80\n443\n%s\n' "$(kept_ports)" | grep -E '^[0-9]+$' | sort -un)
  for p in $ports; do ufw allow "$p/tcp" >/dev/null; done  # open first, so nobody is shut out in between
  kept_rules | while read -r cidr portlist; do
    [ -n "$cidr" ] || continue
    ufw delete allow proto tcp from "$cidr" to any port "$portlist" >/dev/null || true
  done
  old=$(kept_tailnet)
  [ -z "$old" ] || ufw delete allow in on tailscale0 to any port "$old" proto tcp >/dev/null || true
  systemctl disable --now vibehash-cloudflare.timer >/dev/null 2>&1 || true
  rm -rf "$DIR"
  echo "ports $(echo $ports | tr ' ' ,) are open to everyone again; the weekly refresh is off"
  exit 0
fi

for p in "$@"; do
  [[ "$p" =~ ^[0-9]+$ ]] && [ "$p" -ge 1 ] && [ "$p" -le 65535 ] || { echo "$p isn't a port number"; exit 1; }
done
ports=$(printf '80\n443\n%s\n%s\n' "$(kept_ports)" "$(printf '%s\n' "$@")" | grep -E '^[0-9]+$' | sort -un)
portlist=$(echo $ports | tr ' ' ,)

fetch() { curl -fsS --max-time 30 --proto '=https' "$1"; }
v4=$(fetch https://www.cloudflare.com/ips-v4) || { echo "couldn't fetch Cloudflare's IPv4 ranges: nothing changed"; exit 1; }
v6=$(fetch https://www.cloudflare.com/ips-v6) || { echo "couldn't fetch Cloudflare's IPv6 ranges: nothing changed"; exit 1; }
v4=$(printf '%s\n' "$v4" | tr -d '\r' | sed '/^[[:space:]]*$/d')
v6=$(printf '%s\n' "$v6" | tr -d '\r' | sed '/^[[:space:]]*$/d')
bad4=$(printf '%s\n' "$v4" | grep -Evx '([0-9]{1,3}\.){3}[0-9]{1,3}/([0-9]|[12][0-9]|3[0-2])' || true)
bad6=$(printf '%s\n' "$v6" | grep -Evx '[0-9a-fA-F:]+:[0-9a-fA-F:]*/([0-9]|[1-9][0-9]|1[01][0-9]|12[0-8])' || true)
if [ -n "$bad4$bad6" ]; then
  echo "Cloudflare's list has lines that aren't address ranges (${bad4:-}${bad4:+ }${bad6:-}): nothing changed"; exit 1
fi
n4=$(printf '%s\n' "$v4" | grep -c / || true) n6=$(printf '%s\n' "$v6" | grep -c / || true)
if [ "$n4" -lt $MIN_V4 ] || [ "$n6" -lt $MIN_V6 ]; then
  echo "Cloudflare's list has $n4 IPv4 and $n6 IPv6 ranges, fewer than the $MIN_V4 and $MIN_V6 expected: nothing changed"; exit 1
fi

new=$(printf '%s\n%s\n' "$v4" "$v6" | sed "s|\$| $portlist|")
for cidr in $(printf '%s\n%s\n' "$v4" "$v6"); do
  ufw allow proto tcp from "$cidr" to any port "$portlist" comment "$TAG" >/dev/null
done
# Out go this script's rules that the new list doesn't have (a range Cloudflare dropped, or an older set of ports), and
# the rules that let anyone reach these ports (setup-node.sh's, or an earlier --off's).
kept_rules | while read -r cidr old; do
  [ -n "$cidr" ] || continue
  grep -qxF "$cidr $old" <<<"$new" || ufw delete allow proto tcp from "$cidr" to any port "$old" >/dev/null || true
done
old=$(kept_tailnet) tailnet=""
if ip link show tailscale0 >/dev/null 2>&1; then
  tailnet=$portlist
  ufw allow in on tailscale0 to any port "$portlist" proto tcp comment "$TAG" >/dev/null
fi
[ -z "$old" ] || [ "$old" = "$tailnet" ] || ufw delete allow in on tailscale0 to any port "$old" proto tcp >/dev/null || true
for p in $ports; do ufw delete allow "$p/tcp" >/dev/null 2>&1 || true; done

install -d -m 755 "$DIR"
printf '%s\n' $ports > "$DIR/ports.new" && mv "$DIR/ports.new" "$DIR/ports"
printf '%s\n' "$new" > "$DIR/rules.new" && mv "$DIR/rules.new" "$DIR/rules"
if [ -n "$tailnet" ]; then echo "$tailnet" > "$DIR/tailnet"; else rm -f "$DIR/tailnet"; fi
echo "ports $portlist: only Cloudflare's $n4 IPv4 and $n6 IPv6 ranges may connect${tailnet:+, and the tailnet}"
