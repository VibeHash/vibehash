# A public node

`deploy/setup-node.sh` turns a fresh Ubuntu 24.04 server into a network's public node, serving HTTPS on its own domain. This page covers running it, a second network on the same server, locking the server down, upgrading and Cloudflare.

## What the script does

In one run, as root, it:

1. Checks the domain points at this server (or at Cloudflare's proxy).
2. Installs `python3-venv`, `certbot` and `ufw`, then Vibe Hash from PyPI into `/opt/vibehash`, run by a system user `vibehash`.
3. Writes a random wallet password to `/etc/vibehash/env` and creates the node's wallet, `/var/lib/vibehash/node-wallet.json`, showing its recovery words **once**.
4. Writes the genesis, `/var/lib/vibehash/genesis.json`: this node as the first validator with 10 VIBE of bootstrap stake, the mainnet issuance schedule, and workers earning their stake in.
5. Opens the firewall for SSH (first run only), HTTP (for certificate renewals) and HTTPS.
6. Gets a Let's Encrypt certificate, with a renewal hook that copies it for the node and restarts it.
7. Runs the node as the systemd service `vibehash-node`, which restarts after a crash or reboot, then checks it answers on `/status`.

## Run it

First point the domain's **A** record at the server's IPv4 address. The node listens on IPv4 only, so give it no AAAA record. Then copy the script over and run it:

```bash
scp deploy/setup-node.sh root@SERVER-IP:
```
```bash
ssh root@SERVER-IP bash setup-node.sh --domain node.example.org --fund YOUR-WALLET-ADDRESS=10000
```

| Flag | Meaning |
|---|---|
| `--domain NAME` | Required. The node's domain |
| `--fund ADDR=VIBE` | Give one wallet VIBE to pay for the first training jobs, since with earn-in nobody else starts with any |
| `--email ADDR` | Optional. Let's Encrypt uses it only for account notices |
| `--chain-id ID` | The network's name (default `vibehash-public-1`) |
| `--economics mainnet\|testnet` | Issuance schedule (default `mainnet`) |
| `--name`, `--port`, `--es`, `--stake` | A second network on the same server (below) |

`--fund`, `--es` and `--stake` count only the first time, when the genesis is made. Getting the certificate accepts Let's Encrypt's terms.

{% hint style="danger" %}
Write down the recovery words the script prints. They are shown only once, and they are the validator's wallet.
{% endhint %}

When it finishes it prints the node's address and validator address. Follow the log with:

```bash
journalctl -u vibehash-node -f
```

The node's files are in `/var/lib/vibehash`, and its wallet password is in `/etc/vibehash/env`. Include both in backups.

To turn on the [admin app](admin-app.md)'s routes, add `VIBEHASH_ADMIN_TOKEN=...` and `VIBEHASH_ADMIN_MFA=...` lines to `/etc/vibehash/env` (made with `vibehash admin --new-token` and `--new-mfa`) and run `systemctl restart vibehash-node`. Running the script again keeps them.

## A second network on the same server

One server can run another network's node beside the first, such as a staging testnet. Give it a name, its own domain (an A record to the same server), a port other than 443 and its own chain id:

```bash
ssh -t YOU@SERVER sudo bash setup-node.sh --name staging --domain staging.example.org --port 8443 --chain-id my-staging-1 --stake YOUR-GPU-WALLET=10 --fund YOUR-WALLET-ADDRESS=10000
```

- `--name staging` keeps it apart: `/var/lib/vibehash-staging`, `/etc/vibehash-staging`, the service `vibehash-node-staging` and its own certificate. The first node is left as it is.
- A named node must have its own `--chain-id`; the script refuses the default.
- `--stake ADDR=VIBE` starts a wallet staked: a fine-tune's work is checked only by staked workers, so someone must be staked before newcomers can earn theirs.

Both nodes share the server's Vibe Hash install, so after upgrading one, restart the others too:

```bash
sudo systemctl restart 'vibehash-node*'
```

## Lock down the server

Anyone with a shell on the server has the validator's wallet, so close SSH to everyone but you right after the first run. Keep your session open throughout; your host's web console gets you back in if a step goes wrong.

1. Make a user of your own with sudo and your SSH key:
   ```bash
   adduser YOU && usermod -aG sudo YOU && rsync --archive --chown=YOU:YOU ~/.ssh /home/YOU
   ```
   Check `ssh YOU@SERVER` and `sudo -v` work from a second terminal before going on.
2. Turn off root login and passwords. The file is named `00-` because sshd keeps the first value it reads, and Ubuntu's cloud images may ship `50-cloud-init.conf` with `PasswordAuthentication yes`:
   ```bash
   printf 'PermitRootLogin no\nPasswordAuthentication no\nKbdInteractiveAuthentication no\n' | sudo tee /etc/ssh/sshd_config.d/00-hardening.conf
   sudo sshd -t && sudo systemctl reload ssh
   ```
3. Allow SSH only over [Tailscale](https://tailscale.com), so port 22 isn't open to the internet (or `ufw allow from YOUR-IP to any port 22` instead, if your address doesn't change):
   ```bash
   curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up
   sudo ufw allow in on tailscale0 to any port 22 && sudo ufw delete allow OpenSSH
   ```

From then on `SERVER` is the server's Tailscale name. The script opens SSH only while the firewall is still off, so later runs don't reopen port 22.

## Upgrading

Running the script again upgrades Vibe Hash from PyPI and restarts the node. The wallet, genesis and chain are kept. Upgrade as your own user:

```bash
scp deploy/setup-node.sh YOU@SERVER:
```
```bash
ssh -t YOU@SERVER sudo bash setup-node.sh --domain node.example.org
```

See [Operating a node](operations.md) for upgrading a network with several validators safely.

## Cloudflare in front

The domain may point at Cloudflare's proxy instead of straight at the server. The script notices (Cloudflare answers `/cdn-cgi/trace` for the domain) and carries on. The record must still lead to this server: Cloudflare passes port 80 through for the certificate, and HTTPS on 443 or 8443 on to the node.

Behind the proxy, connections come from Cloudflare's addresses, so the node's per-client rate limits count those rather than your users'.

### Let only Cloudflare in

With the proxy on, anyone who learns the server's address can still connect straight to it and skip Cloudflare: its DDoS protection, its rules, its blocks. Three steps close that. Each works on its own; take them in order.

**1. Cloudflare's dashboard**, in your domain's zone:

- SSL/TLS → Overview: **Full (strict)**. The node has a real certificate, so Cloudflare can check it.
- Security → WAF → Custom rules: block other accounts' Workers, which otherwise reach your hostnames from Cloudflare's own addresses. Expression `(not cf.worker.upstream_zone in {"" "example.org"})` with your zone's name, action Block.

**2. The firewall.** `--cloudflare-only` lets only Cloudflare's published address ranges reach ports 80, 443 and the node's `--port`:

```bash
sudo bash setup-node.sh --domain node.example.org --cloudflare-only
```

- A tailnet still reaches the ports (admins of a node behind Cloudflare come that way), and loopback, where Tor's hidden service connects, isn't touched. Neither is SSH.
- A weekly timer, `vibehash-cloudflare.timer`, fetches Cloudflare's ranges again. A fetch that fails, or a list that looks wrong, changes nothing and sends an alert.
- It's the server's firewall, so it covers every node on the server, and later runs keep it. `sudo /usr/local/lib/vibehash/cloudflare-only.sh --off` opens the ports to everyone again.
- The script refuses a domain that points straight at the server, because every visitor would be turned away.

**3. Your zone's certificate.** A firewall can only tell that a connection came from Cloudflare's network, and anyone can point their own Cloudflare account at your server's address. With authenticated origin pulls, Cloudflare presents a client certificate only your zone holds, and the node (`--tls-client-ca`) takes connections from the open internet only with it. Connections from the server itself (Tor) and from private networks (a tailnet) need none.

1. Make the certificates, on any computer with Vibe Hash. The CA's own key is never written, so nobody can make another certificate it would accept:
   ```bash
   vibehash tls origin-pull --dir origin-pull
   ```
2. In Cloudflare first: SSL/TLS → Origin Server → Authenticated Origin Pulls. Upload `origin-pull-client.pem` and `origin-pull-client-key.pem` as the zone-level certificate, and turn zone-level on. A server that doesn't ask for a client certificate never gets one, so other origins in the zone carry on as before.
3. Then the node: copy `origin-pull-ca.pem` to the server and run the script with `--origin-pull-ca origin-pull-ca.pem`. The CA is kept in `/etc/vibehash/tls/`, so later runs keep it. The script checks that the installed release has `--tls-client-ca` before it changes anything.
4. Keep the client key in your password manager and delete the file.

Take them in that order. A node that asks before Cloudflare sends the certificate turns every visitor away, and its log says so: `turned away ... that sent no client certificate`.

The certificates last 730 days by default, and Cloudflare can send a notification 30 and 14 days before they expire. Before then, make a new set and give the node both CAs in one file (`cat old.pem new.pem`). Upload the new certificate to Cloudflare, then give the node the new CA alone.

To stop, delete `/etc/vibehash/tls/origin-pull-ca.pem` and run the script again, then turn zone-level off in Cloudflare.
