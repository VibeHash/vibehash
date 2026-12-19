"""deploy/cloudflare-only.sh and setup-node.sh's --cloudflare-only and --origin-pull-ca: the server's web ports open to
Cloudflare's address ranges only, and the node checking Cloudflare's client certificate.

The script runs for real, in bash, with ufw, curl, systemctl and id stood in by small scripts that log what they were
asked. The address ranges are documentation ones (RFC 5737, RFC 3849), as real addresses have no place in the repo."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "deploy" / "cloudflare-only.sh"
SETUP = ROOT / "deploy" / "setup-node.sh"
V4 = [f"192.0.2.{16 * i}/28" for i in range(12)]
V6 = [f"2001:db8:{i + 1:x}::/48" for i in range(5)]

STUBS = {
    "ufw": 'echo "ufw $*" >> "$STUBS/calls"\n',
    "systemctl": 'echo "systemctl $*" >> "$STUBS/calls"\n',
    "id": '[ "$1" = -u ] && echo 0\n',
    "ip": '[ -n "${TAILSCALE:-}" ] && [ "$*" = "link show tailscale0" ]\n',  # a tailnet interface, when asked for one
    "curl": 'url="${@: -1}"\n[ -z "${CURL_FAILS:-}" ] || exit 22\n'
            'case "$url" in *ips-v4) cat "$STUBS/v4" ;; *ips-v6) cat "$STUBS/v6" ;; *) exit 6 ;; esac\n',
}


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class CloudflareOnlyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stubs, self.state = Path(tmp.name) / "bin", Path(tmp.name) / "state"
        self.stubs.mkdir()
        for name, body in STUBS.items():
            path = self.stubs / name
            path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8", newline="\n")
            path.chmod(0o755)
        self.ranges(V4, V6)

    def ranges(self, v4, v6):
        (self.stubs / "v4").write_text("\n".join(v4) + "\n", encoding="utf-8", newline="\n")
        (self.stubs / "v6").write_text("\n".join(v6) + "\n", encoding="utf-8", newline="\n")

    def run_script(self, *args, **env):
        """Runs it; returns (exit status, output, the commands the stubs were given)."""
        calls = self.stubs / "calls"
        calls.unlink(missing_ok=True)
        environ = {**os.environ, "PATH": f"{self.stubs}{os.pathsep}{os.environ['PATH']}",
                   "STUBS": self.stubs.as_posix(), "VIBEHASH_CLOUDFLARE_DIR": self.state.as_posix(), **env}
        out = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60, env=environ)
        made = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
        return out.returncode, out.stdout + out.stderr, made

    def test_only_cloudflares_ranges_reach_the_ports(self):
        code, out, calls = self.run_script("8443")
        self.assertEqual(code, 0, out)
        allows = [c for c in calls if c.startswith("ufw allow proto tcp from")]
        self.assertEqual(allows, [f"ufw allow proto tcp from {r} to any port 80,443,8443 comment vibehash-cloudflare"
                                  for r in V4 + V6])
        opens = [c for c in calls if c.startswith("ufw delete allow") and c.endswith("/tcp")]
        self.assertEqual(opens, ["ufw delete allow 80/tcp", "ufw delete allow 443/tcp", "ufw delete allow 8443/tcp"])
        self.assertLess(calls.index(allows[-1]), calls.index(opens[0]))  # Cloudflare is let in before anyone is shut out
        self.assertEqual((self.state / "ports").read_text().split(), ["80", "443", "8443"])
        self.assertEqual(len((self.state / "rules").read_text().splitlines()), len(V4 + V6))
        self.assertIn("only Cloudflare's 12 IPv4 and 5 IPv6 ranges", out)

    def test_a_later_run_keeps_the_ports_and_replaces_only_its_own_rules(self):
        self.assertEqual(self.run_script("8443")[0], 0)
        dropped = V4[-1]
        self.ranges(V4[:-1], V6)  # Cloudflare stopped using one range
        code, out, calls = self.run_script()  # the weekly refresh: no ports given, the kept ones still count
        self.assertEqual(code, 0, out)
        self.assertIn(f"ufw allow proto tcp from {V4[0]} to any port 80,443,8443 comment vibehash-cloudflare", calls)
        removed = [c for c in calls if c.startswith("ufw delete allow proto tcp")]
        self.assertEqual(removed, [f"ufw delete allow proto tcp from {dropped} to any port 80,443,8443"])

    def test_a_bad_answer_changes_nothing(self):
        cases = [({"CURL_FAILS": "1"}, None, "couldn't fetch"),
                 ({}, (V4[:3], V6), "fewer than"),
                 ({}, (["<html>Just a moment...</html>"] + V4, V6), "aren't address ranges"),
                 ({}, (V4, ["2001:db8::/48; rm -rf /"] + V6), "aren't address ranges")]
        for env, answer, says in cases:
            if answer:
                self.ranges(*answer)
            code, out, calls = self.run_script("8443", **env)
            self.assertEqual(code, 1, says)
            self.assertIn(says, out)
            self.assertIn("nothing changed", out)
            self.assertEqual(calls, [], says)
            self.assertFalse(self.state.exists(), says)

    def test_off_opens_the_ports_first_then_removes_its_rules(self):
        self.assertEqual(self.run_script("8443")[0], 0)
        code, out, calls = self.run_script("--off")
        self.assertEqual(code, 0, out)
        self.assertEqual(calls[:3], ["ufw allow 80/tcp", "ufw allow 443/tcp", "ufw allow 8443/tcp"])
        self.assertEqual([c for c in calls if c.startswith("ufw delete")],
                         [f"ufw delete allow proto tcp from {r} to any port 80,443,8443" for r in V4 + V6])
        self.assertIn("systemctl disable --now vibehash-cloudflare.timer", calls)
        self.assertFalse(self.state.exists())

    def test_a_tailnet_keeps_reaching_the_ports(self):
        """Behind Cloudflare a node's admins come over the tailnet (nodeadmin.py): it isn't the open internet."""
        code, out, calls = self.run_script("8443", TAILSCALE="1")
        self.assertEqual(code, 0, out)
        rule = "ufw allow in on tailscale0 to any port 80,443,8443 proto tcp comment vibehash-cloudflare"
        self.assertIn(rule, calls)
        self.assertLess(calls.index(rule), calls.index("ufw delete allow 80/tcp"))
        self.assertIn("and the tailnet", out)
        self.assertEqual((self.state / "tailnet").read_text().strip(), "80,443,8443")
        code, out, calls = self.run_script("--off", TAILSCALE="1")
        self.assertEqual(code, 0, out)
        self.assertIn("ufw delete allow in on tailscale0 to any port 80,443,8443 proto tcp", calls)

    def test_refuses_what_isnt_a_port(self):
        for bad in ("99999", "0", "443;reboot"):
            code, out, calls = self.run_script(bad)
            self.assertEqual(code, 1, bad)
            self.assertIn("isn't a port number", out)
            self.assertEqual(calls, [])


class SetupNodeTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_origin_pull_ca_takes_a_certificate_and_never_a_key(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with_key = Path(tmp.name) / "both.pem"
        block = "-----{} {}-----\n"  # put together here, so the secret scan sees no key block in the source
        with_key.write_text(block.format("BEGIN", "CERTIFICATE") + "AA==\n" + block.format("END", "CERTIFICATE")
                            + block.format("BEGIN", "PRIVATE KEY") + "AA==\n" + block.format("END", "PRIVATE KEY"))
        for path, says in ((Path(tmp.name) / "missing.pem", "origin-pull-ca.pem"), (with_key, "holds a private key")):
            out = subprocess.run(["bash", str(SETUP), "--domain", "node2.example.org", "--origin-pull-ca", str(path)],
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 1)
            self.assertIn(says, out.stdout + out.stderr)

    def test_the_service_and_the_refresh_use_what_setup_installs(self):
        setup = SETUP.read_text(encoding="utf-8")
        self.assertIn("$NODE_ARGS $ONION_ARGS $CLIENT_CA_ARGS", setup)  # the node gets the CA it keeps
        self.assertIn("SHARED=(backup.sh healthcheck.sh alert.sh cloudflare-only.sh)", setup)  # installed for the timer
        self.assertIn('bash "$HERE/cloudflare-only.sh" "$PORT"', setup)
        service = (ROOT / "deploy" / "vibehash-cloudflare.service").read_text(encoding="utf-8")
        self.assertIn("ExecStart=/usr/local/lib/vibehash/cloudflare-only.sh\n", service)
        self.assertIn("OnFailure=@ALERT@%n.service", service)
        self.assertIn("OnCalendar=weekly", (ROOT / "deploy" / "vibehash-cloudflare.timer").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
