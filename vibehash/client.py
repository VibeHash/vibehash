"""HTTP client for a Vibe Hash node: a thin API wrapper plus the worker loop.

Model weights and datasets move as chunked, resumable, content-addressed
binary transfers (blobs.py), never inside JSON, so there's no request-size
ceiling on how big a model or dataset can be.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request
from collections import deque
from concurrent import futures
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__, advice, finetune, hardware, receipts, settings, termui, tls
from . import proxy as proxy_mod
from .blobs import CHUNK, MAX_DATASET, BlobStore, file_sha256
from .compute import get_backend
from .crypto import KeyPair, checksummed, parse_address
from .ledger import VERSION as BLOCK_VERSION
from .ledger import Block, Tx, canonical
from .model import params_hash
from .tasks import _JOB_ID, MAX_CHECKPOINT_BYTES, InvalidJob, TrainingJob, load_dataset
from .wire import WireError, blob_openings_in, blob_openings_out, commitment_out, seal, unit_in
from .worker import HardwareProfile, Worker

log = logging.getLogger("vibehash.worker")
_UNBUILT = object()
RETRIES = 4
BUSY_RETRIES = 6  # for 429 (rate limited) and 503 (busy): the node turned the request away unprocessed
PARALLEL_REQUESTS = 4  # in flight at once for a round's reveals or a unit's uploads: plenty, and gentle on a small node
# A dispute's state tensors in flight at once (tasks.MOVE_PARALLEL times moves by it): a state is a blob a tensor, 336
# for Qwen3-0.6B's adapters, and one at a time to a distant node took a defender past its move (round 7280).
TRACE_REQUESTS = 8
DISPUTE_THREADS = 4  # games whose moves are worked out at once (re-runs take turns on the GPU; uploads overlap)
# The most of a reply we read, so a node can't feed us gigabytes: the biggest JSON a node sends is a round record or
# a batch of blocks, each at most a proposal's size (node.MAX_PROPOSAL), and binary replies are one chunk.
MAX_REPLY = 128 * 2**20
MAX_ERROR = 2**16  # of an error reply
# Over Tor (proxy.py) a transfer of more than this goes direct under tor mode control-only, and is refused under strict: a
# checkpoint through Tor's few hundred kB/s misses the round's deadline, and JSON never gets near this size.
BLOB_DIRECT_BYTES = 50 * 1024 * 1024
MAX_JOBS = 64  # jobs with budget left that open_jobs lists: a node could name thousands
SCORE_HISTORY = 8  # a worker's last rounds of fine-tunes, by whether it was given a score task in each
SCORE_AHEAD = 0.5  # the share of them it must have scored in to score the next round's start ahead (_scores_ahead)
OPEN_EVERY = 30.0  # seconds between a worker mining one job asking whether that job still has budget left
# Sent with every request, so a node can tell a worker too old for it to upgrade (MIN_CLIENT below). Nodes from before
# it ignore it, as they ignored urllib's own.
USER_AGENT = f"vibehash/{__version__}"
# The oldest release whose workers a node takes by default (`vibehash node --min-client`, /status `min_client`): a
# register whose User-Agent names an older one is refused, naming the upgrade (node.Node.check_client). 0.5.17: the
# first release that follows block version 4 (ledger.ACCOUNTABILITY_VERSION), which a node of this release makes, and
# the first that names itself. Releases before it send urllib's own User-Agent (`Python-urllib/3.x`) and can't follow
# such a chain, so a register from one is told to upgrade too; requests with no User-Agent are taken as before: a
# nudge, not security.
MIN_CLIENT = "0.5.17"
OLD_CLIENT = re.compile(r"^Python-urllib/")  # what a worker from before 0.5.17 says it is
_SHOWN = re.compile(r"[0-9A-Za-z.+-]{1,32}")  # a version a node names, fit for a terminal: anything else isn't shown
_NUDGED: set[tuple[str, str]] = set()  # (node, advice) said once a process already


def parse_version(v) -> tuple[int, ...]:
    """'0.5.15' -> (0, 5, 15), for comparing releases; the numbers before anything else ('0.5.16rc1' -> (0, 5, 16)).
    () for anything without a leading number ('unknown', None), which compares with nothing."""
    out = []
    for part in str(v if v is not None else "").strip().split("."):
        m = re.match(r"\d+", part)
        if not m:
            break
        out.append(int(m.group()))
        if m.end() != len(part):
            break
    return tuple(out)


def stamp(req: urllib.request.Request) -> urllib.request.Request:
    """Name this release in a request to a node (USER_AGENT), unless it names a client already."""
    if not req.has_header("User-agent"):  # (urllib keeps header names capitalize()d)
        req.add_header("User-Agent", USER_AGENT)
    return req


def agent_version(user_agent: str | None) -> tuple[int, ...]:
    """The release a request's User-Agent names (`vibehash/0.5.16`), or () for any other client: a node treats those
    as it always did."""
    m = re.search(r"(?:^|\s)vibehash/(\S+)", user_agent or "")
    return parse_version(m.group(1)) if m else ()


def too_old(status, mine: str = __version__, block_version: int = BLOCK_VERSION) -> str | None:
    """advice.newer_rules if this copy of Vibe Hash can't follow the node whose /status this is: its chain's tip is a
    block version newer than this code knows (ledger.VERSION), or it names a `min_client` newer than this release.
    None otherwise, and for a node from before these fields (it says neither)."""
    if not isinstance(status, dict):
        return None
    tip, need = status.get("tip_version"), status.get("min_client")
    newer_blocks = isinstance(tip, int) and not isinstance(tip, bool) and tip > block_version
    have, want = parse_version(mine), parse_version(need) if isinstance(need, str) else ()
    newer_client = bool(have and want and have < want)
    if not (newer_blocks or newer_client):
        return None
    node = status.get("version")
    return advice.newer_rules(node if isinstance(node, str) and _SHOWN.fullmatch(node) else None, mine,
                              tip if newer_blocks else None, block_version,
                              need if newer_client and _SHOWN.fullmatch(need) else None)


class NodeError(Exception):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status  # HTTP status, or None if the node couldn't be reached

    @property
    def retryable(self) -> bool:
        """Connection trouble, a server fault, or the node asking us to slow down (429). Any other 4xx is the node
        saying no: retrying won't help."""
        return self.status is None or self.status >= 500 or self.status == 429


class NodeClient:
    def __init__(self, url: str, timeout: float = 120, *, ca_file: str | None = None, fingerprint: str | None = None,
                 proxy: str | None = None, tor_mode: str | None = None):
        """For an https node, `fingerprint` pins its certificate (SHA-256) and `ca_file` names a CA to verify it with.
        Without either, the trust `setup` saved for this address applies, else the system's CAs (tls.py).
        `proxy` (socks5h://host:port) sends every request through it; `tor_mode` (control-only or strict, proxy.py) says
        what happens to a large transfer. Both default to the process's (proxy.activate, set by the command line). A
        .onion node can only be reached through Tor, so it uses the local Tor proxy even when none was asked for."""
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._status: dict | None = None
        active_proxy, active_mode = proxy_mod.active()
        self.proxy = proxy or (None if proxy_mod.is_local(self.url) else active_proxy)  # (Tor can't reach this computer)
        self.tor_mode = tor_mode or active_mode
        if not self.proxy and proxy_mod.is_onion(self.url):
            self.proxy = proxy_mod.resolve(SimpleNamespace(tor=True))
        if self.proxy and not self.tor_mode:
            self.tor_mode = "control-only"
        self._ca_file, self._fingerprint = ca_file, fingerprint
        self._opener = tls.opener_for(self.url, ca_file, fingerprint, self.proxy)
        self._direct = _UNBUILT  # the opener for a large transfer under control-only; built when first needed

    def _direct_opener(self):
        """The opener for a transfer that goes around the proxy: the same TLS trust, no proxy. Built once."""
        if self._direct is _UNBUILT:
            self._direct = tls.opener_for(self.url, self._ca_file, self._fingerprint)
        return self._direct

    def _plane(self, nbytes: int, verb: str) -> str:
        """Which plane carries a transfer of `nbytes`: "proxy", or "direct" (control-only, over BLOB_DIRECT_BYTES, said
        once in the log). Under strict, a large one is refused. A .onion node is only ever reached through the proxy."""
        if not self.proxy or nbytes <= BLOB_DIRECT_BYTES:
            return "proxy"
        if self.tor_mode == "strict":
            raise NodeError("this transfer is too large for strict Tor mode; use --tor-mode control-only")
        if proxy_mod.is_onion(self.url):
            return "proxy"
        log.warning("%s %d MB directly, not through Tor: large transfers over Tor miss round deadlines", verb, nbytes // 2**20)
        return "direct"

    def _req(self, method: str, path: str, data: bytes | None = None, headers: dict | None = None, limit: int | None = None,
             plane: str = "proxy") -> bytes:
        """The reply's body, if it's at most `limit` bytes (default MAX_REPLY; NodeError if it's more)."""
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers or {})
        stamp(req)
        limit = MAX_REPLY if limit is None else limit
        try:
            with (self._open(req, plane) if plane != "proxy" else self._open(req)) as resp:  # (tests wrap _open(req))
                body = resp.read(limit + 1)
                if len(body) > limit:
                    raise NodeError(f"{method} {path}: the node's reply is larger than {limit:,} bytes", resp.status)
                return body
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read(MAX_ERROR)).get("error", str(e))
            except Exception:
                msg = str(e)
            raise NodeError(f"{method} {path}: {msg}", e.code) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise NodeError(f"can't reach node at {self.url}: {getattr(e, 'reason', e)}") from None

    def _open(self, req, plane: str = "proxy"):
        """urlopen, waiting and trying again while the node says it's busy: a 429 (rate limited) or 503 (at its
        connection limit) means it turned the request away before doing anything, so resending is safe."""
        stamp(req)  # (selftest builds its own requests and opens them here)
        opener = self._direct_opener() if plane == "direct" else self._opener
        for attempt in range(BUSY_RETRIES + 1):
            try:
                return (opener.open if opener else urllib.request.urlopen)(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503) or attempt == BUSY_RETRIES:
                    raise
                wait = _backoff(e.headers.get("Retry-After"), attempt)
                e.close()
                log.debug("%s %s: node busy (%d); retrying in %.1f s", req.get_method(), req.full_url, e.code, wait)
                time.sleep(wait)

    def get(self, path: str):
        return _json(self._req("GET", path), f"GET {path}")

    def post(self, path: str, body: dict):
        return _json(self._req("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"}), f"POST {path}")

    def status(self) -> dict:
        """/status. If this copy of Vibe Hash is too old for the node (too_old), it says so once a process, as a
        warning, and carries on: `worker` refuses to start instead (cli._mine), as it couldn't follow the chain."""
        self._status = self.get("/status")
        problem = too_old(self._status)
        if problem and (self.url, problem) not in _NUDGED:
            _NUDGED.add((self.url, problem))
            log.warning("%s", problem)
        return self._status

    @property
    def chain_id(self) -> str:
        return (self._status or self.status())["chain_id"]

    def account(self, addr: str) -> dict:
        return self.get(f"/account/{addr}")

    def open_jobs(self) -> list[str]:
        """The ids of the jobs with budget left, from /network, sorted (the node's own order moves the training job
        first every round). Only ids tasks.py allows: a node could send anything, and these go on people's terminals."""
        net = self.get("/network")
        jobs = net.get("jobs") if isinstance(net, dict) else None
        ids = {j["id"] for j in jobs if isinstance(j, dict) and j.get("status") != "finished"
               and isinstance(j.get("id"), str) and _JOB_ID.fullmatch(j["id"])} if isinstance(jobs, list) else set()
        return sorted(ids)[:MAX_JOBS]

    def min_fee(self) -> int:
        """The smallest fee the node relays (0 for nodes from before fees, which would reject a fee they can't read)."""
        return int((self._status or self.status()).get("min_fee", 0))

    def send_tx(self, keys: KeyPair, kind: str, recipient: str, amount: int, memo: str = "", fee: int | None = None) -> str:
        """`fee` defaults to the node's minimum, so a transaction always clears it. A transfer's recipient goes through
        crypto.parse_address first, before anything is asked or signed: a checksummed address is sent as the ledger
        holds it, and a mistyped one raises AddressError, so no node (one from before the relay policy included) can be
        handed coins for an address nobody holds."""
        if kind == "transfer":
            recipient = parse_address(recipient)
        nonce = self.account(keys.address)["nonce"]
        tx = Tx.signed(keys, kind, recipient, amount, nonce, memo, self.chain_id, self.min_fee() if fee is None else fee)
        return self.post("/tx", tx.to_dict())["txid"]

    def signed(self, keys: KeyPair, kind: str, body: dict):
        return self.post(f"/{kind}", seal(keys, kind, body, self.chain_id))

    # --- binary transfers -----------------------------------------------------------

    def _auth(self, keys: KeyPair, kind: str, blob_id: str, total: int) -> dict:
        ts = int(time.time())
        sig = keys.sign(canonical([self.chain_id, kind, blob_id, total, ts]))
        return {"X-VibeHash-Pubkey": keys.public.hex(), "X-VibeHash-Sig": sig.hex(), "X-VibeHash-Ts": str(ts),
                "X-Total": str(total), "Content-Type": "application/octet-stream"}

    def upload(self, keys: KeyPair, kind: str, path: Path, blob_id: str) -> None:
        """Send a file in chunks, resuming from whatever the node already has. kind: 'blob' or 'dataset'."""
        total = path.stat().st_size
        plane = self._plane(total, "sending")
        for attempt in range(RETRIES):
            try:
                st = self.get(f"/{kind}/{blob_id}/status?from={keys.address}")  # resume our own upload, not another's
                if st["complete"]:
                    return
                offset = st["received"]
                with open(path, "rb") as f:
                    while offset < total:
                        f.seek(offset)  # (from where the node says it got to)
                        chunk = f.read(CHUNK)
                        # Signed for each chunk: the node checks every chunk's timestamp against its clock (within
                        # MAX_CLOCK_SKEW_S), so one signature for the whole file ended any upload of over two minutes
                        # (a dataset, or a checkpoint on a slow link) with a 400 that isn't tried again.
                        auth = self._auth(keys, kind, blob_id, total)
                        res = json.loads(self._req("PUT", f"/{kind}/{blob_id}", chunk, {**auth, "X-Offset": str(offset)}, plane=plane))
                        offset = res["received"]
                return
            except NodeError as e:
                if not e.retryable or attempt == RETRIES - 1:
                    raise
                time.sleep(1 + attempt)

    def put_blob(self, keys: KeyPair, raw: bytes, blob_id: str) -> None:
        """A blob of at most a chunk in one request, without asking first how much of it the node has (upload's way, a
        round trip more each, which a dispute's hundreds of small tensors can't spare): a node that holds it already
        takes it as done. NodeError if it isn't taken (a node holding part of it wants the rest from where it got to)."""
        self._req("PUT", f"/blob/{blob_id}", raw, self._auth(keys, "blob", blob_id, len(raw)) | {"X-Offset": "0"})

    def get_blob(self, blob_id: str) -> bytes | None:
        """A blob of less than a chunk in one request, checked against its id (download asks for its size first, a
        round trip more), or None when it's more than that: then download it."""
        raw = self._req("GET", f"/blob/{blob_id}?offset=0", limit=CHUNK)
        return raw if len(raw) < CHUNK and hashlib.sha256(raw).hexdigest() == blob_id else None

    def download(self, kind: str, blob_id: str, store: BlobStore, size: int | None = None, check=None) -> Path:
        """Fetch a file in chunks into `store`, resuming a partial copy. The store checks the hash, and `check` (if
        given) what's in it, before keeping it. The node's word for the size isn't enough (one that lied could fill
        the disk): it must be `size` if the caller knows it (a checkpoint's is its job's), and at most what a node
        would store otherwise."""
        limit = MAX_DATASET if kind == "dataset" else MAX_CHECKPOINT_BYTES
        plane = None  # (decided once, when the size is known)
        for attempt in range(RETRIES):
            try:
                if store.has(blob_id):
                    return store.path(blob_id)
                st = self.get(f"/{kind}/{blob_id}/status")
                if not st["complete"]:
                    raise NodeError(f"node doesn't have {kind} {blob_id[:12]}…")
                total, offset = st["size"], store.received(blob_id)
                if type(total) is not int or not 0 < total <= limit or size not in (None, total):  # (asking again won't help)
                    raise NodeError(f"the node says {kind} {blob_id[:12]}… is {total!r} bytes, which it can't be", 200)
                plane = plane or self._plane(total, "fetching")
                while offset < total:
                    chunk = self._req("GET", f"/{kind}/{blob_id}?offset={offset}", limit=min(CHUNK, total - offset), plane=plane)
                    if not chunk:
                        raise NodeError("download ended early")
                    offset = store.write_chunk(blob_id, offset, chunk, total, check=check)
                return store.path(blob_id)
            except NodeError as e:
                if not e.retryable or attempt == RETRIES - 1:
                    raise
                time.sleep(1 + attempt)
        raise NodeError("download failed")

    def download_model(self, job_id: str, job: TrainingJob | None = None, untrained: bool = True,
                       keys: KeyPair | None = None) -> tuple[dict, bytes]:
        """A job's latest trained weights, checked against the hash the node reports. Returns (job info, raw bytes).
        Their size is the job's: `job`'s, if the caller has it, else that of the spec the node reports. Nodes don't
        serve an untrained job's weights, since they follow from its spec: they're built here instead (or, with
        `untrained=False`, NodeError). Nodes from before 0.5.2 serve them, and they download as usual.
        `keys`: sign each chunk's request as these (the job's owner, or a validator), for a node set to serve a job's
        model to its owner alone (node --model-access owner); anyone else gets a 403 there."""
        for _ in range(RETRIES):
            info = self.get(f"/job/{job_id}")
            try:
                job = job or TrainingJob.from_spec_json(json.dumps(info["spec"]), str(info["owner"]), 0)
                want, size = info["model"], job.checkpoint_bytes
                if want.get("sha256") is None:
                    if not untrained:
                        raise NodeError(f"job {job_id} hasn't been trained yet")
                    return info, np.asarray(job.spec.init_params(job.init_seed), dtype=job.wire_dtype).tobytes()
                if want["bytes"] != size:
                    raise NodeError(f"the node says job {job_id}'s model is {want['bytes']!r} bytes; its spec makes it {size}")
            except (InvalidJob, KeyError, TypeError, AttributeError) as e:
                raise NodeError(f"the node's description of job {job_id} is malformed: {e}") from None
            plane = self._plane(size, "fetching")
            data = bytearray()
            while len(data) < size:
                # (signed afresh for each chunk, as an upload's are: the node checks the timestamp against its clock;
                # Content-Type and X-Total are an upload's alone)
                auth = {k: v for k, v in self._auth(keys, "model", job_id, 0).items() if k.startswith("X-VibeHash-")} if keys else None
                chunk = self._req("GET", f"/job/{job_id}/model?offset={len(data)}", headers=auth, limit=min(CHUNK, size - len(data)),
                                  plane=plane)
                if not chunk:
                    raise NodeError("the model download ended early")
                data += chunk
            if hashlib.sha256(data).hexdigest() == want["sha256"]:
                return info, bytes(data)
            # a round finished mid-download and the model moved on: fetch the new one
        raise NodeError("the model kept changing during the download; try again")

    def upload_dataset(self, keys: KeyPair, path: str | Path) -> str:
        path = Path(path)
        load_dataset(path)  # catch a bad file here rather than after uploading gigabytes
        sha = file_sha256(path)
        self.upload(keys, "dataset", path, sha)
        return sha


def _json(raw: bytes, what: str):
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as e:  # (nested thousands deep)
        raise NodeError(f"{what}: the node's reply isn't JSON: {type(e).__name__}") from None


def _backoff(retry_after: str | None, attempt: int) -> float:
    """Exponential from 0.25 s, at least what the node asked for, at most 30 s, with jitter so clients that were
    turned away together don't all come back together."""
    try:
        asked = float(retry_after or 0)
    except ValueError:
        asked = 0.0
    return min(30.0, max(asked, 0.25 * 2**attempt)) * random.uniform(1.0, 1.25)


def default_cache_dir() -> Path:
    return settings.home() / "cache"


@dataclass
class WorkerStats:
    """What a worker is doing right now, for a live display. The worker loop writes it; a UI only reads."""
    round: int | None = None
    phase: str = "idle"
    phase_ends: float = 0.0
    progress: tuple[int, int] | None = None  # /status's [in, of] of what the phase waits for (termui.parse_progress)
    height: int = 0
    job: TrainingJob | None = None
    skipped: TrainingJob | None = None  # the round's job, when this worker can't take it (`activity` says why)
    flops_per_sec: float = 0.0
    activity: str = "connecting to the node"
    busy: bool = False  # training or checking right now
    assigned: int = 0  # this round
    trained: int = 0
    committed: int = 0
    checked: int = 0
    rounds: int = 0  # this session
    units: int = 0
    checks: int = 0
    training_flops: int = 0

    def new_round(self, rnd: int) -> None:
        if rnd != self.round:
            self.round, self.assigned, self.trained, self.committed, self.checked = rnd, 0, 0, 0, 0


class _NoLog:
    """Where a worker that keeps no round log (records.RoundLog) notes its rounds: nowhere."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def job_ids(jobs) -> frozenset[str] | None:
    """A choice of jobs as a set of ids, or None for every job (auto). Takes None, "auto", one id, "a,b" as
    `worker --job` spells several, or any iterable of ids. An empty choice is auto: a worker set to mine nothing would
    sit every round out without saying why."""
    if jobs is None:
        return None
    if isinstance(jobs, str):
        jobs = jobs.split(",")
    ids = frozenset(j.strip() for j in jobs if isinstance(j, str) and j.strip())
    return None if not ids or "auto" in ids else ids


class JobChoice:
    """Which jobs a worker mines: None for every job it can do (auto), else a set of job ids, the only jobs whose
    rounds it registers in. The dashboard's selector and the app's saved choice set it from their own threads while
    the worker loop reads it, and the workers one dashboard shows share one, so a single selector moves them all."""

    def __init__(self, jobs=None):
        self._lock = threading.Lock()
        self.ids = job_ids(jobs)

    @property
    def job_id(self) -> str | None:
        """The one job chosen, or None: on auto, or with several chosen (the terminal's selector shows one at a time)."""
        ids = self.ids
        return next(iter(ids)) if ids is not None and len(ids) == 1 else None

    def allows(self, job_id: str | None) -> bool:
        ids = self.ids
        return ids is None or job_id in ids

    def describe(self) -> str:
        ids = self.ids
        return "every job" if ids is None else ", ".join(sorted(ids))

    def set(self, jobs) -> bool:
        """Whether that changed it."""
        new = job_ids(jobs)
        with self._lock:
            changed, self.ids = self.ids != new, new
            return changed

    def drop(self, job_id: str) -> bool:
        """Take `job_id` out of the choice if it's still in it (someone may have picked others since), back to auto when
        it was the last: whether it was in it."""
        with self._lock:
            if self.ids is None or job_id not in self.ids:
                return False
            rest = self.ids - {job_id}
            self.ids = rest or None
            return True


class WorkerClient:
    """Polls the node and plays its part in each phase. One instance per wallet.

    On a chain with validators, each round runs at its leader (whichever validator's turn it is to propose), so the
    worker asks its own node who that is and does the round there. `node` is the leader; `home` is its own node."""

    def __init__(self, node_url: str, keys: KeyPair, memory_mb: int | None = None, flops_override: float | None = None,
                 poll_s: float = 0.5, behavior: str = "honest", verifier_behavior: str = "honest", device: str = "auto",
                 cache_dir: str | Path | None = None, job=None):
        """`job`: mine only those jobs' rounds, one id or several (job_ids; None: every job it can do); `choose` changes
        it as it runs."""
        self.home = self.node = NodeClient(node_url)
        self.choice = JobChoice(job)
        self._open_asked = 0.0  # when it last asked whether the chosen job still has budget left (_sits_out)
        self.backend = get_backend(device, log)
        self.hardware_class = hardware.hardware_class(self.backend)  # registered each round, counted at /network
        self.memory_override = memory_mb
        self.flops_override = flops_override
        self.poll_s = poll_s
        cache = Path(cache_dir) if cache_dir else default_cache_dir() / keys.address
        self.blobs = BlobStore(cache / "blobs")  # checkpoints: this round only
        self.datasets = BlobStore(cache / "datasets")  # kept between rounds
        self.blobs.prune()
        self.worker = Worker("me", keys, HardwareProfile("local", 0, 0), behavior, verifier_behavior,
                             fp_noise=0, backend=self.backend, blobs=self.blobs)
        self.jobs: dict[str, TrainingJob] = {}
        self.speed: dict[str, float] = {}
        self.cannot: dict[str, str] = {}  # jobs this worker can't run, and why
        self.done: dict[tuple[int, str], bool] = {}
        self.units: dict[int, list] = {}
        self.start_blob: dict[int, str] = {}
        self.uploaded: dict[int, set[str]] = {}  # checkpoints the node confirmed it has, by round
        self.attempt_of: dict[int, str | None] = {}  # the attempt at each round those confirmations were for
        self.moved: set[tuple] = set()  # (round, dispute, move number) the node took our move for
        self.unsent: dict[tuple, dict] = {}  # moves worked out whose sending failed: sent again, not worked out again
        self.party: dict = {}  # this round's tracer.Party, for its disputes
        # Disputes come first. A round's checks run beside the loop (`checking`), so it sees the dispute phase open
        # and starts its moves at once, each game's in a thread of its own (`moving`), while a check finishes the
        # segment it's on and stops. Round 7280 on the public network: a defender still checking when its dispute
        # opened, then fetching and sending states a tensor at a time, made its first move a minute late and lost its
        # stake. A round's units and checkpoints are kept until its disputes are over (_tidy): a split at a unit sends
        # the checkpoints the node has had since compute, and the states a game starts from are the defender's own.
        self.checking: threading.Thread | None = None
        self.moving: set[tuple] = set()  # (round, dispute, move number) of moves being worked out
        self._pool = None  # those threads (concurrent.futures), made when first needed
        self._moves_lock = threading.Lock()
        self.seen: tuple = (None, None)  # (round, phase) as the last poll found them, which a check stops by
        self.untidy: set[int] = set()  # rounds whose checkpoints and downloads are still kept
        self.genesis_hash: str | None = None
        self.stats = WorkerStats()
        self.receipt_file = cache / "receipts.jsonl"  # every receipt, kept as evidence (see receipts.py)
        self.unaudited: list[dict] = []  # receipts for rounds not yet sealed
        self._receipts_lock = threading.Lock()  # reveals are sent from several threads at once
        self.censored: list[str] = []  # what the audit found: rounds the node sealed without our messages
        # The hash of each round's secret as /status showed it when the round opened, by (round, attempt). The record
        # reveals the secret when the round is sealed; a leader that swapped it (and so picked the beacon after seeing
        # the commitments) would have to change the commitment in the record too, and this is where that shows.
        self.secret_commits: dict[tuple[int, str], str] = {}
        self._told: dict[str, str] = {}  # the waiting message last explained for each job
        self._last_said = ("", 0.0)  # the last problem logged, and when (_say)
        # What it did each round, a line once the round is sealed: a records.RoundLog when the command keeps one
        # (`worker`, `testnet`), which sets it. `_sealed` keeps the blocks the receipts' audit fetched, for it.
        self.record = _NoLog()
        self._sealed: dict[int, tuple[dict, dict | None]] = {}
        # A fine-tune's score task, worked out ahead (_prescore): by round, its future (a round's start is the chain's,
        # whichever attempt at it runs). Whether this worker was given one, a round each, decides whether it does.
        self.prescores: dict[int, Future] = {}
        self.scored: deque[bool] = deque(maxlen=SCORE_HISTORY)
        self._scorer = None  # the thread that scores ahead, made when first needed

    @property
    def keys(self) -> KeyPair:
        return self.worker.keys

    def _signed(self, kind: str, body: dict, entry: dict | None = None) -> dict:
        """Send a signed message, and keep the node's receipt for it once it checks out. `entry` is the message as
        the round record holds it, when that isn't the envelope itself."""
        env = seal(self.keys, kind, body, self.node.chain_id)
        res = self.node.post(f"/{kind}", env)
        receipt = res.get("receipt")
        if receipt is not None:  # older nodes don't give receipts
            vouches = (receipts.valid(receipt, self.node.chain_id) and receipt["kind"] == kind and receipt["round"] == body["round"]
                       and receipt["digest"] == receipts.entry_digest(entry if entry is not None else env))
            if not vouches:
                log.warning("the node's receipt for our %s doesn't match what we sent, so it proves nothing", kind)
            else:
                with self._receipts_lock:
                    self.unaudited.append(receipt)
                    with open(self.receipt_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(receipt) + "\n")
        return res

    def audit_receipts(self, height: int) -> None:
        """Check every sealed round we have receipts for: the node must have recorded what it signed for."""
        due = sorted({r["round"] for r in self.unaudited if r["round"] <= height})
        for rnd in due:
            mine = [r for r in self.unaudited if r["round"] == rnd]
            self.unaudited = [r for r in self.unaudited if r["round"] != rnd]
            try:
                raw = self.node.get(f"/blocks?from={rnd}&to={rnd}")[0]
                block = Block.from_dict(raw)
            except (NodeError, IndexError):
                continue
            try:
                record = self.node.get(f"/round/{rnd}/record")
            except NodeError:
                record = None
            if not isinstance(self.record, _NoLog):  # the round log reads the same block, and two facts of the record
                self._sealed[rnd] = (raw, {"attempt": record.get("attempt")}
                                     if isinstance(record, dict) else None)
            seen = self.secret_commits.pop((rnd, record.get("attempt")), None) if isinstance(record, dict) else None
            if seen and record.get("beacon_commit") != seen:
                detail = (f"round {rnd}: the leader's round secret isn't the one it committed to when the round "
                          "opened, so it could have picked the beacon")
                self.censored.append(detail)
                log.error("censored: %s", detail)
            for r in mine:
                status, detail = receipts.audit(r, block, record)
                if status == "censored":
                    self.censored.append(detail)
                    log.error("censored: %s (evidence in %s)", detail, self.receipt_file)
                elif status not in ("recorded", "pending"):
                    log.warning("%s", detail)

    def _seal_rounds(self, height: int) -> None:
        """Write the round log's line for each round the chain has sealed: its block (the one the receipts' audit
        fetched, else asked for here, from our own node) and our account, asked once for them all."""
        due = self.record.due(height) or []
        for old in [r for r in self._sealed if r < height - 100]:  # rounds the log never asked about
            del self._sealed[old]
        account = None
        for rnd in due:
            raw, extra = self._sealed.pop(rnd, (None, None))
            if raw is None:
                try:
                    raw = self.home.get(f"/blocks?from={rnd}&to={rnd}")[0]
                except (NodeError, IndexError, KeyError, TypeError) as e:
                    self.record.missed_block(rnd, str(e))
                    continue
            if account is None:
                try:
                    account = self.home.account(self.keys.address)
                except NodeError:
                    account = {}
            self.record.sealed(rnd, raw, extra, account)

    def runs_on_gpu(self, job: TrainingJob) -> bool:
        return self.backend.name != "cpu" and job.spec.precision == "float32"

    def can_run(self, job: TrainingJob) -> str | None:
        """Why this worker can't take the job's units, or None if it can."""
        if job.finetune and not finetune.available():
            return f"job {job.job_id} fine-tunes {job.spec.repo}, which needs PyTorch: `vibehash install-gpu`"
        return None

    def memory_for(self, job: TrainingJob) -> int:
        """GPU memory for jobs the GPU runs, system RAM otherwise (float64 jobs always run on the CPU)."""
        if self.memory_override:
            return self.memory_override
        if self.runs_on_gpu(job):
            return self.backend.memory_mb() or hardware.total_memory_mb()
        return hardware.total_memory_mb()

    def job(self, job_id: str) -> TrainingJob:
        if job_id not in self.jobs:
            info = self.node.get(f"/job/{job_id}")
            job = TrainingJob.from_spec_json(json.dumps(info["spec"]), info["owner"], 0)
            why = self.can_run(job)
            if why:
                self.jobs[job_id] = job
                self.cannot[job_id] = why
                log.warning("skipping it: %s", why)
                return job
            if job.data_source["kind"] in ("npz", "tokens"):
                sha = job.data_source["sha256"]
                self.datasets.prune_partial(keep={sha})  # other datasets' downloads that never finished
                path = self.node.download("dataset", sha, self.datasets)  # hash-checked on arrival
                job.attach_data(load_dataset(path), sha)
            if job.finetune:  # the base model, fetched once and kept on the GPU (finetune.runtime)
                log.info("job %s fine-tunes %s: loading it on %s", job_id, job.spec.repo, finetune.device_of(self.backend))
                self._load_base(job)
            self.jobs[job_id] = job
            self.speed[job_id] = self.flops_override or hardware.benchmark(job, 0.5, self.backend)
            where = self.backend.describe() if self.runs_on_gpu(job) else "CPU"
            log.info("job %s (%s, %d weights): %.2f GFLOP/s on %s, %d MB", job_id, job.spec.precision, job.spec.n_params,
                     self.speed[job_id] / 1e9, where, self.memory_for(job))
        return self.jobs[job_id]

    def _load_base(self, job: TrainingJob) -> None:
        """Load a fine-tune's base model on this worker's device, first letting go of other jobs' models there if
        they leave too little memory for this one's (_make_room)."""
        device = finetune.device_of(self.backend)
        self._make_room(job, device)
        self.stats.activity = f"fetching {job.spec.repo} to fine-tune it"

        def fetching(done: int, total: int, what: str) -> None:
            self.stats.activity = f"{what}: {done / 1e9:.2f} / {total / 1e9:.2f} GB"
        finetune.runtime(job.spec, job.data, device, progress=fetching)

    def _make_room(self, job: TrainingJob, device: str) -> None:
        """Drop the other base models loaded on `device` when the memory they leave is less than `job` needs. A worker
        mining every job used to keep each one's model on the GPU for good: Qwen3-0.6B's left a 12 GB card too little
        for a Qwen3-4B job (11.3 GB), whose every unit then ran out of memory. Models that fit side by side stay, so
        alternating rounds of two small jobs don't load a model each round; a dropped one loads again when its job
        next has a round."""
        have = finetune.loaded(device)
        if not have or have == {job.spec.manifest}:
            return
        free = self._free_mb(device)
        if free is None or free >= job.memory_mb:
            return
        log.info("job %s needs %d MB of %s's memory and %d MB is free: letting go of the other jobs' models there",
                 job.job_id, job.memory_mb, device, free)
        finetune.unload(device)
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _free_mb(device: str) -> int | None:
        """MB a model could still take on a GPU `device`: free, plus what PyTorch holds but isn't using. None for the
        CPU, whose models stay (system memory is the operating system's to page)."""
        if not device.startswith("cuda"):
            return None
        import torch
        free, _ = torch.cuda.mem_get_info(device)
        return (free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)) // 2**20

    def _upload(self, rnd: int, job: TrainingJob, arrays) -> dict[int, str]:
        """Upload checkpoints the node doesn't have yet. Returns {id(array): blob id}."""
        ids, todo = {}, []
        sent = self.uploaded.setdefault(rnd, set())
        for arr in arrays:
            if id(arr) not in ids:
                bid = self.blobs.put_array(arr, job.wire_dtype)  # already on disk for spilled checkpoints; this names it
                # The node made the start blob itself, and what went up this round needn't be asked about again: each
                # question is a round trip, and a reveal's six or so add up past the reveal phase on a distant link.
                if bid != self.start_blob.get(rnd) and bid not in sent and bid not in todo:
                    todo.append(bid)
                ids[id(arr)] = bid
        if todo:  # together: one after another, a unit's nine or so cost a CPU worker its last unit's commit deadline
            with ThreadPoolExecutor(min(PARALLEL_REQUESTS, len(todo))) as pool:
                for bid in pool.map(lambda b: (self.node.upload(self.keys, "blob", self.blobs.path(b), b), b)[1], todo):
                    sent.add(bid)
        return ids

    def _send_unit(self, rnd: int, job: TrainingJob, arrays, c) -> tuple[float, bool]:
        """A trained unit's checkpoints up, then its commitment: (seconds the upload took, whether it's committed). Runs
        in the background beside the next unit's training, so it only sends; the round's records stay with the caller."""
        t = time.perf_counter()
        uploaded = self._try(self._upload, rnd, job, arrays) is not None
        took = time.perf_counter() - t
        if not uploaded:
            return took, False
        return took, bool(self._try(self._signed, "commit", {"round": rnd, "commitment": commitment_out(c)},
                                    commitment_out(c)))

    def _send_reveal(self, rnd: int, job: TrainingJob, rv) -> dict | None:
        """Checkpoints went up during compute, so this is one small message (plus any upload that failed)."""
        ids = self._upload(rnd, job, [rv.final_params, *(a for a, _ in rv.openings.values())])
        body = {"unit_id": rv.unit_id, "worker": rv.worker, "merkle_root": rv.merkle_root.hex(), "salt": rv.salt.hex(),
                "final": ids[id(rv.final_params)],
                "openings": blob_openings_out({i: (ids[id(a)], pr) for i, (a, pr) in rv.openings.items()})}
        # A reveal lost on the way forfeits the round, so a dropped connection is worth another try. Sending it twice is
        # harmless: if the first got through and only its reply was lost, the node says so.
        for attempt in range(RETRIES):
            try:
                return self._signed("reveal", {"round": rnd, "reveal": body}, entry=body)
            except NodeError as e:
                if "already revealed" in str(e):
                    return None
                if not e.retryable or attempt == RETRIES - 1:
                    raise
                time.sleep(0.2 * (attempt + 1))

    def _follow_leader(self) -> dict:
        """Status from wherever this round runs: our own node, or the validator leading the round."""
        s = self.home.status()
        lead = (s.get("leader") or self.home.url).rstrip("/")
        if lead != self.node.url:
            self.node = self.home if lead == self.home.url else NodeClient(lead)
            log.debug("round leader is now %s", lead)
        if self.node is not self.home:
            s = self.node.status()
        return s

    def choose(self, jobs) -> bool:
        """Mine only these jobs' rounds from now on (one id, several, job_ids' forms), or every job it can do (None).
        Any thread may call it. A round it already registered in is finished either way, so a change takes effect at
        the next round and the units it has in hand still count. Whether that changed the choice."""
        return self.choice.set(jobs)

    def _sits_out(self, rnd: int, s: dict) -> bool:
        """Whether this round belongs to a job other than the ones chosen, and isn't one it registered in: it then
        doesn't register, and says why in its activity line. A chosen job no longer listed with budget left (spent or
        cancelled), asked about at most every OPEN_EVERY seconds, leaves the choice with one log line; when it was the
        last one, the worker is back on auto."""
        mine = self.choice.ids
        if mine is None or s.get("job_id") in mine or (rnd, s.get("attempt"), "register") in self.done:
            return False
        if time.monotonic() - self._open_asked > OPEN_EVERY:
            self._open_asked = time.monotonic()
            try:
                listed = set(self.home.open_jobs())
                gone = sorted(j for j in mine if j not in listed)
            except NodeError:
                gone = []  # can't tell (a node from before /network, say): keep the choice
            for job_id in gone:
                if self.choice.drop(job_id):
                    log.info("job %s has no budget left any more: mining %s", job_id,
                             "every job (auto)" if self.choice.ids is None else self.choice.describe() + " only")
            if self.choice.ids is None:
                return False
        self.stats.new_round(rnd)
        self.stats.activity = f"sitting out {s.get('job_id')}'s round: mining {self.choice.describe()} only"
        return True

    def step(self) -> None:
        s = self._follow_leader()
        if self.genesis_hash is None:
            self.genesis_hash = s["genesis_hash"]
        elif s["genesis_hash"] != self.genesis_hash:
            raise NodeError("node switched networks (genesis changed); refusing to continue")
        if self.unaudited and min(r["round"] for r in self.unaudited) <= s["height"]:
            self.audit_receipts(s["height"])
        if not isinstance(self.record, _NoLog):
            self._seal_rounds(s["height"])
        rnd, phase = s["round"], s["phase"]
        st = self.stats
        st.phase, st.phase_ends, st.height = phase, s["phase_ends"], s["height"]
        st.progress = termui.parse_progress(s.get("progress"))
        self.seen = (rnd, phase)
        if rnd is None or phase in ("register", "compute"):
            # An earlier round's checks, stopping at their next segment, are waited for before this round's work: but
            # not before registering for it (the phase is 3 s, and a check can take a minute: workers missed
            # every other round's registration), unless registering first loads a job (a model on the GPU they use).
            # _tidy leaves the files alone while they run.
            if (self.checking is not None and self.checking.is_alive()
                    and (phase != "register" or s.get("job_id") not in self.jobs)):
                self.checking.join()
            if phase != "compute":  # (before this round has files of its own: pruning empties the folder)
                self._tidy(rnd)
        if rnd is None:
            st.activity = "waiting for someone to post a training job"
        key = (rnd, s.get("attempt"), phase)  # a round run again (by the next leader, say) is a new attempt to join
        if rnd is not None and self.attempt_of.get(rnd, s.get("attempt")) != s.get("attempt"):
            # Another leader, or the same node after a restart, has none of what went up for the abandoned attempt:
            # without this the reveal names checkpoints the node doesn't have, and the units count as withheld.
            self.uploaded.pop(rnd, None)
        if rnd is not None:
            self.attempt_of[rnd] = s.get("attempt")
            for old in [k for k in self.attempt_of if k < rnd - 100]:
                del self.attempt_of[old]
            # What it did in each phase, and the dispute moves the node took, were kept for good: a worker that ran for a
            # month at 38 s rounds held some 340,000 of them in memory.
            for old in [k for k in self.done if k[0] < rnd - 100]:
                del self.done[old]
            with self._moves_lock:
                self.moved = {k for k in self.moved if k[0] >= rnd - 100}
        if rnd is not None and s.get("beacon_commit"):
            self.secret_commits.setdefault((rnd, s.get("attempt")), s["beacon_commit"])
            for old in [k for k in self.secret_commits if k[0] < rnd - 100]:  # rounds we never sent anything in
                del self.secret_commits[old]
        if rnd is None or key in self.done or self._sits_out(rnd, s):
            return
        if st.round != rnd:
            st.activity = "joining at the next round"
        st.new_round(rnd)
        job = self.job(s["job_id"])
        if job.job_id in self.cannot:
            st.activity = self.cannot[job.job_id]
            st.skipped = job
            self.done[key] = True
            return
        st.job, st.skipped, st.flops_per_sec = job, None, self.speed[job.job_id]
        k = self.keys

        if phase == "register":
            body = {"round": rnd, "flops_per_sec": self.speed[job.job_id], "memory_mb": self.memory_for(job)}
            if self.hardware_class is not None:
                body["hardware"] = self.hardware_class
            while True:
                try:
                    self._signed("register", body)
                    break
                except NodeError as e:
                    # A node from before the census doesn't take the field (node.BODIES): leave it out, and register
                    # that way from now on.
                    if "hardware" not in body or e.status != 400 or "register message has only" not in str(e):
                        raise
                    log.info("the node is older and doesn't take a hardware class; registering without one")
                    self.hardware_class = None
                    del body["hardware"]
            st.rounds += 1
            st.activity = "registered; waiting for work"
            log.info("round %d: registered", rnd)
            if job.finetune and job.spec.manifest not in finetune.loaded(finetune.device_of(self.backend)):
                self._load_base(job)  # dropped for another job's model (_make_room): loaded before its units, not in them
                st.activity = "registered; waiting for work"
            self.record.begin(rnd, attempt=s.get("attempt"), chain_id=s.get("chain_id", ""), job_id=job.job_id,
                              kind="finetune" if job.finetune else "mlp",
                              speed=self.speed[job.job_id], leader=self.node.url)
            if self.choice.ids is not None:
                self.record.note(rnd, mining=self.choice.describe())
        elif phase == "compute":
            given = self.node.signed(k, "assignment", {"round": rnd})
            units = [unit_in(u) for u in given["units"]]
            st.assigned = len(units)
            self.record.note(rnd, assigned=len(units))
            committed = []
            if not units:
                why = (s.get("waiting") or {}).get(job.job_id)
                st.activity = why or ("no units for us this round" if st.rounds else "joining at the next round")
                if why:
                    self.record.note(rnd, note=str(why)[:300])
                if why and self._told.get(job.job_id) != why:  # once a job, what the wait means for this worker
                    self._told[job.job_id] = why
                    log.info("%s", self._waiting(job, why, s))
            if units:
                self.untidy.add(rnd)
                p = self.node.get("/round/params")
                self.node.download("blob", p["blob"], self.blobs, size=job.checkpoint_bytes)
                start = self.blobs.load(p["blob"], job.wire_dtype, job.spec.n_params)
                if params_hash(start) != units[0].start_hash:
                    raise NodeError("node served weights that don't match the unit's start hash")
                self.start_blob[rnd] = p["blob"]
                st.busy = True
                try:
                    # Upload before committing: the reveal phase then only carries a small message, and uploads count
                    # toward the compute deadline, so a link too slow to deliver in time gets less work next round. Safe
                    # to send early: blob ids are content hashes nobody else can guess, and the commitment already binds
                    # the result before the beacon exists. Each unit goes up while the next one trains (an upload used
                    # to leave the GPU idle for 3-4 s of a 25-28 s unit on the public node, 2026-11-02); one at a time,
                    # in the order trained, and a unit is committed only once its own checkpoints are up.
                    with ThreadPoolExecutor(1, thread_name_prefix="upload") as sender:
                        sending = []
                        for i, u in enumerate(units, 1):
                            st.activity = f"training unit {i} of {len(units)}"
                            t0 = time.perf_counter()
                            c = self.worker.compute(u, job, start)
                            st.trained += 1
                            self.record.add(rnd, trained=1, train_s=time.perf_counter() - t0)
                            work = self.worker._work[u.unit_id]
                            sending.append((u, sender.submit(self._send_unit, rnd, job,
                                                             [*work.checkpoints[1:], work.final], c)))
                        st.activity = f"uploading the last of {len(units)} units"
                        for u, sent in sending:
                            upload_s, done = sent.result()
                            self.record.add(rnd, upload_s=upload_s)
                            if done:
                                committed.append(u)
                                st.committed += 1
                                st.units += 1
                                st.training_flops += u.flops
                                self.record.add(rnd, committed=1)
                                self.record.append(rnd, "_unit_flops", u.flops)
                finally:
                    st.busy = False
                    for u in units:  # one never committed is never revealed: its checkpoints aren't kept for _tidy
                        if u not in committed:
                            self.worker.forget(u.unit_id)
                st.activity = f"committed {len(committed)} units; waiting for the reveal"
                log.info("round %d: computed %d units, committed %d", rnd, len(units), len(committed))
            self.units[rnd] = committed  # only committed units get revealed
            if job.finetune and self._scores_ahead():
                self._prescore(rnd, job)
        elif phase == "reveal" and s["beacon"]:
            beacon = bytes.fromhex(s["beacon"])
            if self.units.get(rnd):
                st.activity = "revealing the checkpoints the beacon picked"
            reveals = [rv for u in self.units.get(rnd, []) if (rv := self.worker.reveal(u, job, beacon, s["challenge_segments"]))]
            # All at once: a unit not revealed in time forfeits the whole round, and one at a time, a worker far from the
            # node with many units spends the phase waiting on round trips.
            with ThreadPoolExecutor(max(1, min(PARALLEL_REQUESTS, len(reveals)))) as pool:
                for rv, res in zip(reveals, pool.map(lambda rv: self._try(self._send_reveal, rnd, job, rv), reveals)):
                    if res is not None:
                        self.record.add(rnd, revealed=1)
                    if res and not res["ok"]:
                        log.warning("round %d: unit %s rejected: %s", rnd, rv.unit_id, res["verdict"])
                        self.record.append(rnd, "rejected", {"unit": rv.unit_id, "why": str(res["verdict"])[:300]})
        elif phase == "dispute":  # a fine-tune's disputes: a move in each that waits on us, every poll until it ends
            self._disputes(rnd, job)
            return
        elif phase == "verify":
            absent = self.worker.verifier_behavior == "absent"  # tests only: a checker that never answers
            tasks = [] if absent else self.node.signed(k, "tasks", {"round": rnd})["tasks"]
            if job.finetune and not absent:
                self.scored.append(any(t.get("kind") == "score" for t in tasks))
            self.untidy.add(rnd)
            st.activity = "round done; waiting for the block"
            if tasks:  # beside the loop, which goes on to the round's disputes as soon as they open
                self.checking = threading.Thread(target=self._check, args=(rnd, job, tasks), daemon=True, name="checks")
                self.checking.start()
            else:
                self.record.add(rnd, checks_given=0)
        else:
            return
        self.done[key] = True

    def _check(self, rnd: int, job: TrainingJob, tasks: list[dict]) -> None:
        """The verify phase's checks, in a thread of their own (`checking`)."""
        t0, before = time.perf_counter(), self.stats.checks
        try:
            self._answer(rnd, job, tasks)
        except NodeError as e:
            self._say(logging.WARNING, advice.explain(e, self.home.url) or str(e))
        except Exception:  # noqa: BLE001 - as the loop does (run): one bad check mustn't stop the worker
            log.exception("checking round %d's tasks failed", rnd)
        finally:
            self.record.add(rnd, checks_given=len(tasks), check_s=time.perf_counter() - t0)
        log.info("round %d: verified %d of %d tasks", rnd, self.stats.checks - before, len(tasks))

    def _verify_over(self, rnd: int) -> bool:
        """Whether round `rnd`'s verify phase has ended, as the loop last saw (or by the clock): the node refuses
        verdicts then, and a fine-tune's disputes may be waiting on this worker's move."""
        st = self.stats
        return self.seen != (rnd, "verify") or bool(st.phase_ends and time.time() > st.phase_ends)

    def _answer(self, rnd: int, job: TrainingJob, tasks: list[dict]) -> None:
        """Do this phase's tasks and send a verdict for each: replay segments, or score a fine-tune's starting model
        on its held-back data. Stops once the verify phase is over, between tasks and between a check's segments."""
        st = self.stats
        st.busy = bool(tasks)
        # A worker far from the node spent the phase on round trips, a checkpoint and then a verdict at a time: a pod
        # 150 ms away checked 2 of 9 fruit-demo tasks in its 10 s on test night. Every check's checkpoints now come
        # down together, in the order the tasks are checked, and each task starts as soon as its own are in (not once
        # every task's are: on a slow link that was the whole download before the first replay); each verdict goes
        # while the next task is checked; the checking itself stays in turn.
        fetcher, fetching = self._prefetch(job, [t for t in tasks if t.get("kind", "check") == "check"])
        sender = ThreadPoolExecutor(PARALLEL_REQUESTS)
        try:
            for i, t in enumerate(tasks, 1):
                if self._verify_over(rnd):
                    log.warning("round %d: the verify phase ended with %d tasks left unchecked", rnd, len(tasks) - i + 1)
                    break
                kind = t.get("kind", "check")
                body = {"round": rnd, "task_id": t["task_id"], "ok": True, "bad_segment": None}
                if kind == "score":
                    st.activity = "scoring the round's starting model on the held-back data"
                    body["score"] = list(self._start_score(rnd, job))
                else:
                    st.activity = f"checking other workers' results ({i} of {len(tasks)})"
                    openings = {}
                    for j, (bid, proof) in blob_openings_in(t["openings"], job.n_segments).items():
                        if bid in fetching:  # (one writer at a time to a blob's partial file)
                            futures.wait([fetching[bid]])
                        self.node.download("blob", bid, self.blobs, size=job.checkpoint_bytes)
                        openings[j] = (self.blobs.load(bid, job.wire_dtype, job.spec.n_params), proof)
                    got = self.worker.verify(job, unit_in(t["unit"]), openings, t["segments"],
                                             stop=lambda: self._verify_over(rnd))
                    if got is None:  # stopped part way: the phase is over
                        log.warning("round %d: the verify phase ended with %d tasks left unchecked", rnd, len(tasks) - i + 1)
                        break
                    ok, bad = got
                    body |= {"ok": bool(ok), "bad_segment": bad}
                sender.submit(self._verdict, rnd, kind, body)
                st.checked += 1
                st.checks += 1
        finally:
            if fetcher is not None:  # (downloads for tasks the phase ended before)
                fetcher.shutdown(wait=True, cancel_futures=True)
            sender.shutdown(wait=True)  # every verdict sent (or given up on) before the round is called done
            st.busy = False

    def _prefetch(self, job: TrainingJob, tasks: list[dict]) -> tuple[ThreadPoolExecutor | None, dict[str, Future]]:
        """Start downloading the checkpoints these check tasks open, several at once, in the tasks' order: (the pool,
        or None, and each blob's download). Each blob once (two tasks may open the same checkpoint, and two writers
        would share its partial file); a failure here is left for the task itself, which downloads what's still
        missing, and says why if it can't."""
        try:
            ids = list(dict.fromkeys(bid for t in tasks for bid, _ in blob_openings_in(t["openings"], job.n_segments).values()
                                     if not self.blobs.has(bid)))
        except (WireError, KeyError, TypeError):
            return None, {}  # a malformed task: its own turn in _answer reports it
        if len(ids) < 2:
            return None, {}
        self.stats.activity = f"fetching {len(ids)} checkpoints to check"
        pool = ThreadPoolExecutor(min(PARALLEL_REQUESTS, len(ids)), thread_name_prefix="fetch")
        return pool, {bid: pool.submit(self._try, self.node.download, "blob", bid, self.blobs, job.checkpoint_bytes)
                      for bid in ids}

    def _scores_ahead(self) -> bool:
        """Whether to score the round's start before the verify phase: when this worker was given a score task in at
        least SCORE_AHEAD of its last rounds (all of them on a network of a few staked workers, since SCORERS score
        every round), so the work is seldom wasted."""
        return len(self.scored) >= 2 and sum(self.scored) >= SCORE_AHEAD * len(self.scored)

    def _prescore(self, rnd: int, job: TrainingJob) -> None:
        """Score the round's starting model now, in a thread of its own, while the round waits on other workers'
        units and the reveals: the verify phase's score task then takes no time, and the checks start at once. On
        2026-11-10's three-worker testnet the score was a quarter of the busiest checker's verify phase, and the
        verify phase half of every round."""
        if rnd in self.prescores:
            return
        if self._scorer is None:
            self._scorer = ThreadPoolExecutor(1, thread_name_prefix="score")
        self.untidy.add(rnd)

        def score() -> tuple[float, float]:
            return tuple(self.worker.score(job, self._round_start(rnd, job)))
        self.prescores[rnd] = self._scorer.submit(score)

    def _start_score(self, rnd: int, job: TrainingJob) -> tuple[float, float]:
        """A score task's answer: the score worked out ahead for this round's start if there is one (waited for, if
        it's still going), else worked out now."""
        ahead = self.prescores.pop(rnd, None)
        if ahead is not None:
            try:
                got = ahead.result()
                self.record.add(rnd, scored_ahead=1)
                return got
            except Exception:  # noqa: BLE001 - (a download that failed, say): scored here instead, which says why
                log.debug("round %d: scoring ahead failed; scoring now", rnd, exc_info=True)
        return self.worker.score(job, self._round_start(rnd, job))

    def _verdict(self, rnd: int, kind: str, body: dict) -> None:
        """Send a task's verdict, and note it for the round log once the node has it."""
        if self._try(self._send_verdict, body) is not None:
            self.record.add(rnd, checks=1, **({"found_bad": 1} if not body["ok"] else {}))
            self.record.tally(rnd, "check_kinds", kind)

    def _send_verdict(self, body: dict):
        return self._signed("verdict", body)

    def _disputes(self, rnd: int, job: TrainingJob) -> None:
        """Make our move in each of this round's disputes that waits on us (dispute.py): as the defender, post the
        states between our training's ops, or the evidence for one op; as the challenger, name where they go wrong.
        Each game's move is worked out in a thread of its own (_move), so one game's re-run or upload doesn't hold up
        another's, and the loop keeps polling."""
        st, me = self.stats, self.keys.address
        games = [g for g in self.node.get("/round/games") if g["turn"] != "done"
                 and (g["defender"] if g["turn"] in ("split", "evidence") else g["challenger"]) == me
                 and (rnd, g["id"], g["n"]) not in self.moved and (rnd, g["id"], g["n"]) not in self.moving]
        if not games:
            if not self.moving:
                st.activity = "waiting on this round's disputes"
            return
        party = self._party(rnd, job)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(DISPUTE_THREADS, thread_name_prefix="dispute")
        for g in games:
            if g["turn"] == "pick" and self.worker.verifier_behavior == "quitter":
                continue  # tests only: a challenger that goes quiet
            key = (rnd, g["id"], g["n"])
            with self._moves_lock:  # (claimed before the thread starts, which lets go of it when it's done)
                self.moving.add(key)
            self._pool.submit(self._move, rnd, job, party, g)

    def _party(self, rnd: int, job: TrainingJob):
        """This round's tracer.Party (made once), for its disputes."""
        from .tracer import Party

        party = self.party.get(rnd)
        if party is None:
            from . import finetune
            from .worker import tamper

            cheat = tamper if self.worker.behavior == "tamper" else None
            rt = finetune.runtime(job.spec, job.data, finetune.device_of(self.backend))
            party = Party(rt, job.spec, job.data, _Remote(self), cheat)
            self.party = {rnd: party}
        return party

    def _move(self, rnd: int, job: TrainingJob, party, g: dict) -> None:
        """Work out and send our move in one game (a thread of _disputes')."""
        from .program import Program

        st, me, key = self.stats, self.keys.address, (rnd, g["id"], g["n"])
        st.busy = True
        st.activity = f"dispute {g['id'][:8]}: {g['turn']} ({'defending' if g['defender'] == me else 'challenging'})"
        try:
            with self._moves_lock:
                move = self.unsent.pop(key, None)
            if move is None:
                prog, p = Program.of(job, int(g["seed"])), party
                mine = self._own(job, p, g)
                move = (p.pick(prog, g) if g["turn"] == "pick" else {"split": p.split(prog, g, mine)}
                        if g["turn"] == "split" else {"evidence": p.remote.put(p.evidence(prog, g))})
            # Made only once the node takes it: a send that fails is tried again next time round, until the game's
            # move count passes it (taken after all, or too late).
            if self._try(self._signed, "move", {"round": rnd, "game": g["id"], "n": g["n"], "move": move}) is None:
                with self._moves_lock:
                    self.unsent = {k: v for k, v in self.unsent.items() if k[0] == rnd} | {key: move}
            else:
                self.moved.add(key)
                self.record.add(rnd, dispute_moves=1)
        except NodeError as e:
            self._say(logging.WARNING, advice.explain(e, self.home.url) or str(e))
        except Exception:  # noqa: BLE001 - as the loop does (run): one game's trouble mustn't stop the others
            log.exception("dispute %s: working out our move failed", g["id"])
        finally:
            with self._moves_lock:
                self.moving.discard(key)
                st.busy = bool(self.moving)

    def _own(self, job: TrainingJob, party, g: dict) -> list | None:
        """For a game over a unit we trained: its checkpoints, by segment boundary, after taking the game's ends as
        states of our own (tracer.Party.adopt) where they're ours, so they needn't be fetched from the node. None for
        another worker's unit."""
        work = self.worker._work.get(g["unit"]) if job is not None else None
        if work is None:
            return None
        root = g["root"]
        ends = (0, job.n_segments) if root == ["unit"] else (int(root[1]), int(root[1]) + 1)
        for i in ends:
            if g["a"] not in party.states or g["b"] not in party.states:
                party.adopt(work.checkpoints[i])
        return work.checkpoints

    def _tidy(self, rnd: int | None) -> None:
        """Forget earlier rounds' units, checkpoints and downloads, once their checks and disputes are done (a round's
        disputes come after its verify phase, and read them). Called while a round registers, before it has any."""
        done = [r for r in self.untidy if rnd is None or r < rnd]
        if (not done or (self.checking is not None and self.checking.is_alive()) or self.moving
                or any(not f.done() for f in self.prescores.values())):
            return
        for r in done:
            self.prescores.pop(r, None)
            for u in self.units.pop(r, []):
                self.worker.forget(u.unit_id)
            self.start_blob.pop(r, None)
            self.uploaded.pop(r, None)
            self.party.pop(r, None)
            self.untidy.discard(r)
        self.blobs.prune()

    def _round_start(self, rnd: int, job: TrainingJob) -> np.ndarray:
        """The weights this round started from, fetched if it trained nothing this round."""
        if rnd not in self.start_blob:
            p = self.node.get("/round/params")
            if p.get("round") != rnd:  # (asked late, by a score worked out ahead: the next round's would score wrong)
                raise NodeError(f"round {rnd} is over; the node is on round {p.get('round')}")
            self.node.download("blob", p["blob"], self.blobs, size=job.checkpoint_bytes)
            self.start_blob[rnd] = p["blob"]
        return self.blobs.load(self.start_blob[rnd], job.wire_dtype, job.spec.n_params)

    def _waiting(self, job: TrainingJob, why: str, s: dict) -> str:
        """advice.waiting for this worker: its stake, and its memory against the job's."""
        try:
            stake = self.home.account(self.keys.address)["stake"]
        except (NodeError, KeyError, TypeError):
            stake = None
        return advice.waiting(job.job_id, why, stake, s.get("min_stake", 0), self.memory_for(job), job.memory_mb,
                              earn_in=bool(s.get("earn_in")))

    def _say(self, level: int, text: str) -> None:
        """Log a problem, but the same one at most once a minute: an unreachable node is tried every few seconds."""
        if self._last_said[0] == text and time.monotonic() - self._last_said[1] < 60:
            return log.debug("%s", text)
        self._last_said = (text, time.monotonic())
        log.log(level, "%s", text)

    def _try(self, fn, *args):
        """One failed message (e.g. a phase that just closed) mustn't stop the rest being sent."""
        try:
            return fn(*args)
        except NodeError as e:
            self._say(logging.WARNING, advice.explain(e, self.home.url) or str(e))
            return None

    def run(self, stop=None) -> None:
        log.info("worker %s starting on %s (%s); registers as %s", checksummed(self.keys.address),
                 self.backend.describe(), hardware.describe(),
                 hardware.class_name(self.hardware_class) if self.hardware_class else "no class")
        while stop is None or not stop.is_set():
            try:
                self.step()
            except NodeError as e:
                self._say(logging.WARNING, advice.explain(e, self.home.url) or str(e))
                time.sleep(2)
            except Exception as e:  # one bad round (corrupt download, full disk...) mustn't stop the worker for good
                hint = advice.explain(e)  # out of GPU memory, a full disk: what to do, not a traceback
                if hint and "ran out of memory" in hint:
                    hint = advice.out_of_memory(self.backend.describe(), getattr(self.stats.job, "memory_mb", None),
                                                self.backend.memory_mb() if self.backend.name != "cpu" else None)
                if hint:
                    self._say(logging.ERROR, f"{hint} (skipping to the next phase)")
                else:
                    log.exception("unexpected error; skipping to the next phase")
                time.sleep(2)
            time.sleep(self.poll_s)


class _Remote:
    """A dispute's states and evidence, through the node's blob endpoints (tracer.Party's `remote`): a state is a blob a
    tensor, so they go up and down TRACE_REQUESTS at a time, and the small ones in one request each."""

    def __init__(self, client: WorkerClient):
        self.client = client

    def put(self, raw: bytes) -> str:
        return self.put_many([raw])[0]

    def put_many(self, raws: list[bytes]) -> list[str]:
        c = self.client

        def one(raw: bytes) -> str:
            bid = hashlib.sha256(raw).hexdigest()
            if len(raw) <= CHUNK:
                try:
                    c.node.put_blob(c.keys, raw, bid)
                    return bid
                except NodeError:  # (part of it there already, or the link dropped: upload resumes, and retries)
                    pass
            c.blobs.put_array(np.frombuffer(raw, dtype=np.uint8), "uint8")
            c.node.upload(c.keys, "blob", c.blobs.path(bid), bid)
            return bid
        return _each(one, raws)

    def get(self, bid: str) -> bytes:
        return self.get_many([bid])[0]

    def get_many(self, bids: list[str]) -> list[bytes]:
        c = self.client

        def one(bid: str) -> bytes:
            if not c.blobs.has(bid):
                try:
                    raw = c.node.get_blob(bid)
                except NodeError as e:
                    if not e.retryable:
                        raise
                    raw = None
                if raw is not None:
                    return raw
                c.node.download("blob", bid, c.blobs)
            return c.blobs.path(bid).read_bytes()
        return _each(one, bids)


def _each(fn, items: list) -> list:
    """fn of each item, TRACE_REQUESTS at a time."""
    if len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(min(TRACE_REQUESTS, len(items))) as pool:
        return list(pool.map(fn, items))
