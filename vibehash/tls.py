"""HTTPS for nodes: server contexts, self-signed testnet certificates, and certificate pinning for clients.

A node serves HTTPS itself with `vibehash node --tls-cert FILE --tls-key FILE`.
For a testnet, `vibehash tls cert` makes a self-signed certificate and prints
its SHA-256 fingerprint. Workers pin it with `setup --tls-fingerprint`, which
saves it next to the node's address (settings.py): from then on every command
accepts that exact certificate from that node and nothing else, with no
certificate authority involved. `--tls-ca FILE` instead trusts a private CA,
or the self-signed certificate itself, with the usual hostname checks. With
neither, an https node is checked against the system's CAs like any website.

A node behind Cloudflare's proxy can also take connections from the open
internet only from Cloudflare: `vibehash tls origin-pull` makes a private CA and
a client certificate it signed, the client certificate goes to Cloudflare
(authenticated origin pulls, zone-level), and the node checks it with
`--tls-client-ca`. Anyone who finds the server's address, or points their own
Cloudflare account at it, has no such certificate.

Self-signed certificates need the `cryptography` package; without it, `tls
cert` prints the equivalent openssl command.
"""
from __future__ import annotations

import datetime
import hashlib
import http.client
import ipaddress
import os
import re
import shlex
import ssl
import urllib.request
from pathlib import Path


class TLSError(ValueError):
    pass


def server_context(cert: str | Path, key: str | Path, client_ca: str | Path | None = None) -> ssl.SSLContext:
    """A node's HTTPS context. With `client_ca` it also asks every client for a certificate, and a client that sends
    one must have it signed by a CA in that file, or the handshake fails. That is Cloudflare's authenticated origin
    pulls with your own certificate (`vibehash tls origin-pull`): Cloudflare presents it on every connection it makes
    to the node, and nobody else has it. A client that sends none still finishes the handshake, because Tor's hidden
    service and a tailnet reach the node without Cloudflare; GuardedServer then turns it away when it comes from the
    open internet (ratelimit.from_open_internet)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        ctx.load_cert_chain(str(cert), str(key))
    except (OSError, ssl.SSLError) as e:
        raise TLSError(f"can't load the TLS certificate {cert} and key {key}: {e}") from e
    if client_ca:
        try:
            ctx.load_verify_locations(cafile=str(client_ca))
        except (OSError, ssl.SSLError) as e:
            raise TLSError(f"can't load the client certificate CA {client_ca}: {e}") from e
        ctx.verify_mode = ssl.CERT_OPTIONAL
    return ctx


def asks_for_client_cert(ctx: ssl.SSLContext | None) -> bool:
    """Whether a server context asks clients for a certificate (server_context with `client_ca`)."""
    return ctx is not None and ctx.verify_mode != ssl.CERT_NONE


def fingerprint(der: bytes) -> str:
    return hashlib.sha256(der).hexdigest()


def cert_fingerprint(path: str | Path) -> str:
    """SHA-256 of a PEM certificate's DER bytes: what `openssl x509 -fingerprint -sha256` prints, without colons.
    For a chain (a CA's fullchain.pem: the site's certificate, then its issuers), the first one: the site's."""
    try:
        first = re.search(r"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", Path(path).read_text(), re.S)
        if first is None:
            raise ValueError("no certificate in it")
        return fingerprint(ssl.PEM_cert_to_DER_cert(first.group(0)))
    except ValueError as e:
        raise TLSError(f"{path} isn't a PEM certificate") from e


def normalize_fingerprint(text: str) -> str:
    """Accepts plain hex or openssl's 'SHA256 Fingerprint=AB:CD:...'."""
    fp = re.sub(r"[\s:]", "", text.split("=")[-1]).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", fp):
        raise TLSError("a certificate fingerprint is 64 hex digits (SHA-256), optionally separated by colons")
    return fp


def default_hosts() -> list[str]:
    import socket

    hosts = ["localhost", "127.0.0.1", socket.gethostname()]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # picks the LAN interface; sends nothing
            hosts.append(s.getsockname()[0])
    except OSError:
        pass
    return list(dict.fromkeys(hosts))


def openssl_command(cert: str | Path, key: str | Path, hosts: list[str], days: int = 365) -> str:
    san = ",".join(f"IP:{h}" if _is_ip(h) else f"DNS:{h}" for h in hosts)
    return " ".join(["openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes", f"-days {days}",
                     f"-keyout {shlex.quote(str(key))} -out {shlex.quote(str(cert))}", "-subj /CN=vibehash-node",
                     f"-addext subjectAltName={san}", "-addext keyUsage=critical,digitalSignature,keyCertSign",
                     "-addext extendedKeyUsage=serverAuth"])


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def can_make_certs() -> bool:
    try:
        from cryptography import x509  # noqa: F401
    except ImportError:
        return False
    return True


def make_self_signed(cert: str | Path, key: str | Path, hosts: list[str], days: int = 365) -> str:
    """Write a self-signed ECDSA P-256 certificate for `hosts` and its unencrypted key. Returns the fingerprint.
    It is its own CA (so it also works as a --tls-ca file) and has the extensions strict verifiers require."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    except ImportError as e:
        raise TLSError("making a certificate needs the `cryptography` package") from e
    cert, key = Path(cert), Path(key)
    for p in (cert, key):
        if p.exists():
            raise TLSError(f"{p} already exists; refusing to overwrite it")
    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vibehash node")])
    now = datetime.datetime.now(datetime.timezone.utc)
    alt = [x509.IPAddress(ipaddress.ip_address(h)) if _is_ip(h) else x509.DNSName(h) for h in hosts]
    built = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(private.public_key())
             .serial_number(x509.random_serial_number())
             .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=days))
             .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
             .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=False, content_commitment=False,
                                          key_encipherment=False, data_encipherment=False, key_agreement=False,
                                          encipher_only=False, decipher_only=False), critical=True)
             .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
             .add_extension(x509.SubjectAlternativeName(alt), critical=False)
             .add_extension(x509.SubjectKeyIdentifier.from_public_key(private.public_key()), critical=False)
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(private.public_key()), critical=False)
             .sign(private, hashes.SHA256()))
    key.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    cert.parent.mkdir(parents=True, exist_ok=True)
    cert.write_bytes(built.public_bytes(serialization.Encoding.PEM))
    return fingerprint(built.public_bytes(serialization.Encoding.DER))


ORIGIN_PULL_FILES = ("origin-pull-ca.pem", "origin-pull-client.pem", "origin-pull-client-key.pem")


def make_origin_pull(folder: str | Path, days: int = 730, bits: int = 4096) -> datetime.datetime:
    """Write the certificates for Cloudflare's authenticated origin pulls into `folder` (ORIGIN_PULL_FILES): a CA for
    the node (--tls-client-ca), and a client certificate the CA signed, with its key, for Cloudflare. Returns when the
    client certificate expires. RSA, as in Cloudflare's own example. The CA's key is never written: it signs this one
    certificate and is dropped, so nobody can make another the node would take, and a new set is made the same way
    when this one nears its end."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    except ImportError as e:
        raise TLSError("making the origin-pull certificates needs the `cryptography` package") from e
    folder = Path(folder)
    paths = [folder / name for name in ORIGIN_PULL_FILES]
    for p in paths:
        if p.exists():
            raise TLSError(f"{p} already exists; refusing to overwrite it")
    now = datetime.datetime.now(datetime.timezone.utc)
    start, end = now - datetime.timedelta(days=1), now + datetime.timedelta(days=days)
    ca_key, client_key = rsa.generate_private_key(65537, bits), rsa.generate_private_key(65537, bits)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vibehash origin pull CA")])
    usage = dict(content_commitment=False, data_encipherment=False, key_agreement=False, encipher_only=False,
                 decipher_only=False)
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=False, key_encipherment=False, key_cert_sign=True, crl_sign=True,
                                       **usage), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    client = (x509.CertificateBuilder()
              .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vibehash origin pull")]))
              .issuer_name(ca_name).public_key(client_key.public_key())
              .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
              .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
              .add_extension(x509.KeyUsage(digital_signature=True, key_encipherment=True, key_cert_sign=False,
                                           crl_sign=False, **usage), critical=True)
              .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
              .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
              .sign(ca_key, hashes.SHA256()))
    folder.mkdir(parents=True, exist_ok=True)
    ca_path, client_path, key_path = paths
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(client_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.NoEncryption()))
    client_path.write_bytes(client.public_bytes(serialization.Encoding.PEM))
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    return end


# --- clients ----------------------------------------------------------------------------------------

class _PinnedConnection(http.client.HTTPSConnection):
    """Checks the server's certificate against the pinned fingerprint before a byte of the request is sent."""
    pin = ""

    def connect(self):
        super().connect()
        got = fingerprint(self.sock.getpeercert(binary_form=True) or b"")
        if got != self.pin:
            self.close()
            raise ssl.SSLCertVerificationError(1, f"the node's certificate isn't the pinned one (it has sha256 {got}, "
                                                  f"expected {self.pin}); refusing to talk to it")


class _PinnedHandler(urllib.request.HTTPSHandler):
    def __init__(self, context: ssl.SSLContext, pin: str):
        super().__init__(context=context)
        self._ctx, self._pin = context, pin

    def https_open(self, req):
        return self.do_open(self._connection, req)

    def _connection(self, host, **kw):
        conn = _PinnedConnection(host, context=self._ctx, **kw)
        conn.pin = self._pin
        return conn


def _context(ca_file: str | None, pin: str | None) -> ssl.SSLContext:
    if ca_file:
        try:
            ctx = ssl.create_default_context(cafile=str(ca_file))
        except (OSError, ssl.SSLError) as e:
            raise TLSError(f"can't load the CA file {ca_file}: {e}") from e
    else:
        ctx = ssl.create_default_context()
    if pin and not ca_file:
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # (the pin is the trust)
    return ctx


def opener(ca_file: str | None = None, pin: str | None = None) -> urllib.request.OpenerDirector:
    """An opener for https URLs that trusts `ca_file` (with hostname checks) and/or exactly the certificate with
    SHA-256 fingerprint `pin`. A pin alone needs no CA: the fingerprint is the trust."""
    ctx = _context(ca_file, pin)
    if not pin:
        return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    return urllib.request.build_opener(_PinnedHandler(ctx, normalize_fingerprint(pin)))


def transport_ok(url: str) -> bool:
    """Whether `url` is safe to talk to over the open internet: https, or a Tor onion address, which needs no TLS (a v3
    onion address is the service's public key, so the circuit to it is authenticated and encrypted end to end)."""
    from . import proxy

    return url.lower().startswith("https://") or proxy.is_onion(url)


def opener_for(url: str, ca_file: str | None = None, pin: str | None = None,
               proxy: str | None = None) -> urllib.request.OpenerDirector | None:
    """What NodeClient opens `url` with: None (plain urllib) for http and for https checked against the system's
    CAs; otherwise an opener for the given trust, or the one saved for this node by `setup`. With `proxy`
    (socks5h://host:port, proxy.py) always an opener, and the one place a proxy enters one: the node's name goes to the
    proxy to resolve, and an https node's CA or pin is checked inside the tunnel."""
    secure = url.lower().startswith("https://")
    if secure and ca_file is None and pin is None:
        from . import settings

        ca_file, pin = settings.tls_trust(url)
    if proxy:
        from . import proxy as proxies

        if not secure:  # http: an onion needs no TLS (transport_ok); anything else was the caller's choice
            return urllib.request.build_opener(proxies.handler(proxy))
        pin = normalize_fingerprint(pin) if pin else None
        return urllib.request.build_opener(proxies.handler(proxy, _context(ca_file, pin), pin))
    if not secure:
        return None
    return opener(ca_file, pin) if ca_file or pin else None
