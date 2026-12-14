"""A read-only audit of a Hugging Face model repo: what loading it could run, and whether its files are what they say.

Loading a model can run code in three ways. A pickle (.bin, .pt, .pkl and the like) imports and calls whatever its
author wrote into it. A config's auto_map makes transformers import Python files from the repo, once the user passes
trust_remote_code=True. A NumPy file with object arrays unpickles them. This module reads each of those without
running any of it: pickles are walked opcode by opcode (pickletools), configs and NumPy headers are parsed as data,
and nothing from the repo is ever imported, unpickled or executed.

It also checks what can be checked against the Hub itself. That covers the commit a name points at (a branch can move
under you), the safetensors headers, and any SHA256SUMS file against the hashes the Hub publishes. Large files are
read by byte range through hub.Hub, so a pickle inside a multi-gigabyte PyTorch zip costs a few small requests, and
the Hub token, proxy and integrity checks are the same as every other Hub read.

Findings come in three levels. `fail` means something that can run code on load, or a file that doesn't match its
published hash. `warn` means something that needs a human look: a pickle that only imports what a weights-only
loader allows, a revision that can move, or a file that couldn't be read. `info` is context for the reader.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import pickletools
import posixpath
import re
import struct
import zipfile
from dataclasses import asdict, dataclass, field

from . import hub as hubmod
from .hub import FileInfo, Hub, HubError, IntegrityError

FAIL, WARN, INFO = "fail", "warn", "info"
MAX_PICKLE = 64 * 2**20  # bytes of one pickle read: past this, the rest is reported as unchecked
FIRST_READ = 2**20  # a raw pickle's first read; more follows only if its pickles run past it
MAX_NPY_HEADER = 2**20  # numpy itself refuses headers over 10,000 bytes unless told otherwise
MAX_SUMS = 4 * 2**20
MAX_HASHED = 64 * 2**20  # a file kept in Git (not LFS) is downloaded to hash it, up to this size
READ_AHEAD = 64 * 1024  # buffer for reading a zip's directory and members by range

PICKLE_EXT = hubmod.PICKLES + (".pickle", ".joblib", ".dill")
KERAS_EXT = (".h5", ".hdf5", ".keras")
CONFIG_FILES = frozenset({"config.json", "tokenizer_config.json", "preprocessor_config.json", "processor_config.json",
                          "feature_extractor_config.json", "image_processor_config.json",
                          "video_preprocessor_config.json", "adapter_config.json"})
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SUM_LINE = re.compile(r"([0-9a-fA-F]{64})(?:[ \t]+\*?|[ \t]*\*)(.+)")
_BSD_LINE = re.compile(r"SHA256 \((.+)\) = ([0-9a-fA-F]{64})")
_HEX_ONLY = re.compile(r"[0-9a-fA-F]{64}")
# A plain .npy dtype as numpy writes it (dtype.str): byte order, kind, size, and a datetime unit. numpy reads any
# dtype string in a header, "object" and "2O" among them, so a string outside this shape is not passed.
_PLAIN_DESCR = re.compile(r"[<>|=]?(?:[biufcSUV][0-9]+|[mM]8(?:\[[0-9]*[A-Za-z]+\])?)")

# Imports a plain PyTorch checkpoint needs: tensor-rebuilding functions, storage types, dtypes and plain containers.
# The list is modelled on torch's weights-only unpickler (torch/_weights_only_unpickler.py) but is narrower, and isn't
# checked against any torch release: a name missing here fails safe, as an import this check doesn't know.
_STORAGES = ("Double", "Float", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool", "ComplexDouble",
             "ComplexFloat", "QUInt8", "QInt8", "QInt32", "QUInt4x2", "QUInt2x4")
_DTYPES = ("float64", "double", "float32", "float", "float16", "half", "bfloat16", "int64", "long", "int32", "int",
           "int16", "short", "int8", "uint8", "uint16", "uint32", "uint64", "bool", "complex32", "complex64",
           "complex128", "cfloat", "cdouble", "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
           "qint8", "quint8", "qint32", "quint4x2", "quint2x4")
_REBUILDS = ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_parameter",
             "_rebuild_parameter_with_state", "_rebuild_qtensor", "_rebuild_sparse_tensor",
             "_rebuild_meta_tensor_no_storage", "_rebuild_nested_tensor")
ALLOWED = frozenset(
    {"collections.OrderedDict", "torch._tensor._rebuild_from_type_v2", "torch.Size", "torch.device",
     "torch.Tensor", "torch.nn.parameter.Parameter", "torch.storage.UntypedStorage",
     "builtins.set", "builtins.frozenset", "builtins.bytearray", "builtins.complex", "_codecs.encode"}
    | {f"torch._utils.{f}" for f in _REBUILDS}
    | {f"torch.{s}Storage" for s in _STORAGES}
    | {f"torch.{d}" for d in _DTYPES})
# Imports that run commands or code by themselves: named apart from merely unknown ones, as the worst case.
_DANGEROUS_MODULES = frozenset({"os", "posix", "nt", "subprocess", "sys", "runpy", "importlib", "socket", "shutil",
                                "pty", "webbrowser", "code", "codeop", "ctypes", "pickle", "_pickle", "marshal",
                                "types", "operator", "functools", "commands", "platform", "multiprocessing",
                                "asyncio", "urllib", "http", "requests", "pip", "setuptools", "torch.hub"})
_DANGEROUS_BUILTINS = frozenset({"eval", "exec", "getattr", "setattr", "delattr", "__import__", "compile", "open",
                                 "globals", "locals", "vars", "input", "breakpoint", "apply", "execfile"})
# The value of the first pickle of PyTorch's legacy (pre-1.6, non-zip) format: torch.load compares the unpickled
# value, so it is recognised by value, whatever protocol or opcodes wrote it.
_TORCH_MAGIC = 0x1950A86A20F9469CFC6C
_STRING_OPS = frozenset({"STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "BINUNICODE", "SHORT_BINUNICODE",
                         "BINUNICODE8"})
_INT_OPS = frozenset({"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"})
_NPY_MAGIC = b"\x93NUMPY"
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06")  # a zip, and an empty zip: what np.load and torch.load look for
_MARK = object()


@dataclass(frozen=True)
class Finding:
    level: str  # FAIL, WARN or INFO
    path: str  # the file, `file:member` inside an archive, or "" for the repo as a whole
    what: str
    unchecked: bool = False  # the finding says something went unread, so no all-clear may cover it


def _skipped(path: str, what: str, level: str = WARN) -> Finding:
    return Finding(level, path, what, unchecked=True)


@dataclass
class Report:
    repo: str
    revision: str | None  # what was asked for: None for the default branch
    commit: str  # what that is now
    findings: list[Finding] = field(default_factory=list)

    def add(self, level: str, path: str, what: str, *, unchecked: bool = False) -> None:
        self.findings.append(Finding(level, path, what, unchecked))

    def counts(self) -> dict[str, int]:
        return {lv: sum(f.level == lv for f in self.findings) for lv in (FAIL, WARN, INFO)}

    def failed(self, strict: bool = False) -> bool:
        c = self.counts()
        return bool(c[FAIL] or (strict and c[WARN]))

    def to_json(self) -> dict:
        return {"repo": self.repo, "revision": self.revision, "commit": self.commit, "ok": not self.failed(),
                "counts": self.counts(), "findings": [asdict(f) for f in self.findings]}

    def __str__(self) -> str:
        lines = [f"{self.repo} at commit {self.commit} (asked for {self.revision or 'the default branch'})"]
        for level in (FAIL, WARN, INFO):
            for f in self.findings:
                if f.level == level:
                    lines.append(f"  {level.upper():4}  {f.path + ': ' if f.path else ''}{f.what}")
        c = self.counts()
        skipped = len({f.path for f in self.findings if f.unchecked})
        verdict = ("" if c[FAIL] else f": no failures, but {skipped} file(s) weren't checked" if skipped
                   else ": nothing found that runs code on load")
        lines.append(f"{c[FAIL]} fail, {c[WARN]} warn, {c[INFO]} info{verdict}")
        return "\n".join(lines)


# --- pickles ---------------------------------------------------------------------------

@dataclass
class PickleScan:
    imports: list[str] = field(default_factory=list)  # module.name of every import, in order
    problems: list[str] = field(default_factory=list)  # imports that can't be read without running the pickle
    broken: str | None = None  # where and why the opcode walk stopped short of a STOP
    ran_out: bool = False  # it stopped because the bytes ended: more of the file might finish it
    end: int = 0  # bytes walked


class _Broken(Exception):
    def __init__(self, why: str, ran_out: bool):
        super().__init__(why)
        self.ran_out = ran_out


def _walk(data: bytes, start: int, scan: PickleScan) -> tuple[int, object]:
    """One pickle from `start` to its STOP, recording its imports. Returns the offset after the STOP and the value
    the pickle evaluates to when that is a plain string or int (None otherwise).

    The stack is tracked symbolically, the value where a string or int was pushed and None for anything else, so the
    module and name STACK_GLOBAL takes are the ones the unpickler would take: a decoy pushed and popped, a value
    fetched from the memo or duplicated, all land where they would. An operand that isn't a known string is an
    import that can't be named without running the file, so it is reported, never skipped."""
    stack: list = []
    memo: dict = {}

    def pop():
        if not stack:
            raise ValueError("pops from an empty stack")
        return stack.pop()

    def top():
        if not stack:
            raise ValueError("reads an empty stack")
        return stack[-1]

    f = io.BytesIO(data)
    f.seek(start)
    try:
        return _walk_ops(f, stack, memo, pop, top, scan)
    except Exception as e:  # pickletools raises ValueError, struct.error, UnicodeDecodeError... on hostile bytes
        raise _Broken(str(e), f.tell() >= len(data)) from None


def _walk_ops(f: io.BytesIO, stack: list, memo: dict, pop, top, scan: PickleScan) -> tuple[int, object]:
    for op, arg, pos in pickletools.genops(f):
        name = op.name
        if name in _STRING_OPS:
            stack.append(arg if isinstance(arg, str) else None)
        elif name in _INT_OPS:
            stack.append(arg if type(arg) is int else None)  # INT also spells True and False
        elif name in ("GLOBAL", "INST"):
            scan.imports.append(str(arg).replace(" ", ".", 1))
            if name == "INST":
                while pop() is not _MARK:
                    pass
            stack.append(None)
        elif name == "STACK_GLOBAL":
            attr, module = pop(), pop()
            if isinstance(module, str) and isinstance(attr, str):
                scan.imports.append(f"{module}.{attr}")
            else:
                scan.problems.append(f"a STACK_GLOBAL at byte {pos} whose module or name isn't a plain string: an "
                                     "import that can't be read without running the pickle")
            stack.append(None)
        elif name in ("EXT1", "EXT2", "EXT4"):
            scan.problems.append(f"{name} at byte {pos}: an import through copyreg's extension registry, which "
                                 "can't be read from the file")
            stack.append(None)
        elif name == "MEMOIZE":
            memo[len(memo)] = top()
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[arg] = top()
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            if arg not in memo:
                raise ValueError(f"reads memo entry {arg}, which was never stored")
            stack.append(memo[arg])
        elif name == "DUP":
            stack.append(top())
        elif name == "STOP":
            value = pop()
            return f.tell(), (None if value is _MARK else value)
        else:
            before, after = op.stack_before, op.stack_after
            if pickletools.markobject in before:
                while pop() is not _MARK:
                    pass
                for _ in range(before.index(pickletools.markobject)):
                    pop()
            else:
                for _ in before:
                    pop()
            stack.extend(_MARK if s is pickletools.markobject else None for s in after)
    raise ValueError("ends without a STOP")


def scan_pickle(data: bytes) -> PickleScan:
    """Every import a pickle makes, read without unpickling it. A file in PyTorch's legacy format holds five pickles
    back to back (magic number, protocol, system info, the object, storage keys), and torch.load reads all five when
    the first is the magic number, so all five are walked. Anything else is one pickle: a loader stops at its STOP
    and never reads what follows."""
    scan = PickleScan()
    count = 1
    pickles = 0
    while pickles < count:
        try:
            end, value = _walk(data, scan.end, scan)
        except _Broken as e:
            scan.broken = f"stops being a readable pickle at byte {scan.end} or after ({e})"
            scan.ran_out = e.ran_out
            return scan
        if pickles == 0 and type(value) is int and value == _TORCH_MAGIC:
            count = 5
        scan.end, pickles = end, pickles + 1
    return scan


def _dangerous(name: str) -> bool:
    module, _, attr = name.rpartition(".")
    if module in ("builtins", "__builtin__"):
        return attr in _DANGEROUS_BUILTINS
    return any(module == m or module.startswith(m + ".") for m in _DANGEROUS_MODULES)


def grade_pickle(path: str, scan: PickleScan, *, capped: int | None = None, must_parse: bool = True) -> list[Finding]:
    """Findings for one scanned pickle. `capped` is the number of bytes read when the file was longer than that; a
    walk that broke off at the cap then says the rest went unchecked instead of failing. `must_parse` is False for a
    .bin, which may be some other format entirely."""
    out = []
    for name in dict.fromkeys(scan.imports):
        if _dangerous(name):
            out.append(Finding(FAIL, path, f"imports {name}, which runs commands or code when the file is loaded"))
        elif name not in ALLOWED:
            out.append(Finding(FAIL, path, f"imports {name}, which isn't among the tensor-rebuilding imports this "
                                           "check knows: a pickle loader would call whatever it is"))
    out += [Finding(FAIL, path, p) for p in scan.problems]
    tail_unread = bool(capped and scan.ran_out)
    if scan.broken and not tail_unread:
        if must_parse or out or scan.imports:
            out.append(_skipped(path, f"{scan.broken}, so the rest is unchecked; a pickle loader runs everything "
                                      "up to the break", FAIL))
        else:
            out.append(_skipped(path, "neither a zip nor a readable pickle: format not recognised, not checked"))
    if not out:
        if tail_unread:
            out.append(_skipped(path, f"a pickle; its first {_size(capped)} import only tensor-rebuilding functions "
                                      "and plain containers, and the rest was not checked"))
        else:
            out.append(Finding(WARN, path, "a pickle that imports only tensor-rebuilding functions and plain "
                                           "containers; loading it still takes a pickle loader, so prefer a "
                                           "safetensors copy"))
    return out


def _size(n: int) -> str:
    return f"{n / 2**20:.0f} MiB" if n >= 2**20 else f"{n} bytes"


# --- NumPy -----------------------------------------------------------------------------

def _has_object(descr) -> bool:
    """Whether a .npy dtype description holds Python objects anywhere, including inside a structured dtype. Anything
    not in the shapes numpy writes counts as yes: what can't be read isn't passed."""
    if isinstance(descr, str):
        return not _PLAIN_DESCR.fullmatch(descr)
    if isinstance(descr, list):
        return any(not isinstance(t, (list, tuple)) or len(t) < 2 or _has_object(t[1]) for t in descr)
    return True


def npy_findings(path: str, head: bytes) -> list[Finding]:
    """Findings for a .npy file from its first bytes: the header is a Python literal, read with ast.literal_eval
    (which builds data and calls nothing), and an object dtype means np.load(allow_pickle=True) would unpickle."""
    if len(head) < 10 or not head.startswith(_NPY_MAGIC):
        return [_skipped(path, "not a .npy file numpy can read; not checked")]
    if head[6] == 1:
        (n,), start = struct.unpack("<H", head[8:10]), 10
    elif head[6] in (2, 3) and len(head) >= 12:
        (n,), start = struct.unpack("<I", head[8:12]), 12
    else:
        return [_skipped(path, f".npy format version {head[6]} isn't one this check reads; not checked")]
    if start + n > len(head):
        return [_skipped(path, f"its header is {n} bytes, too long to check")]
    try:
        header = ast.literal_eval(head[start:start + n].decode("latin-1"))
    except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
        return [_skipped(path, "its header isn't readable; not checked")]
    if not isinstance(header, dict) or "descr" not in header:
        return [_skipped(path, "its header has no dtype; not checked")]
    if _has_object(header["descr"]):
        return [Finding(FAIL, path, f"its dtype {repr(header['descr'])[:60]} holds Python objects or isn't in a form numpy "
                                    "writes: np.load(allow_pickle=True) unpickles object arrays, which can run code")]
    return []


# --- zips by range ---------------------------------------------------------------------

class _RangeIO(io.RawIOBase):
    """A remote file as a seekable file object, each read one HTTP range: what zipfile needs to read a zip's
    directory and the members asked for, and nothing else."""

    def __init__(self, f: hubmod.RemoteFile, size: int):
        self.f, self.size, self.pos = f, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = max(0, {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence])
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), max(0, self.size - self.pos))
        if n:
            b[:n] = self.f.read(self.pos, n)
            self.pos += n
        return n


def _read_member(z: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    with z.open(info) as m:
        return m.read(limit)


def zip_findings(path: str, fp, *, max_pickle: int, npz: bool) -> list[Finding]:
    """Findings for a zip: a PyTorch checkpoint (every .pkl member scanned, and code or extra pickles flagged) or an
    .npz (the header of every member with the NPY magic, whatever its name, since NpzFile.__getitem__ parses any
    such member as an array). Only the directory and those members are read."""
    try:
        z = zipfile.ZipFile(fp)
    except (zipfile.BadZipFile, ValueError, OSError, EOFError) as e:
        return [_skipped(path, f"starts like a zip but its directory can't be read ({e})", FAIL)]
    out: list[Finding] = []
    with z:
        members = [i for i in z.infolist() if not i.is_dir()]
        if npz:
            for i in members:
                where = f"{path}:{i.filename}"
                try:
                    head = _read_member(z, i, MAX_NPY_HEADER)
                except (zipfile.BadZipFile, RuntimeError, ValueError, OSError, EOFError) as e:
                    out.append(_skipped(where, f"couldn't be read ({e}); not checked"))
                    continue
                if head.startswith(_NPY_MAGIC):
                    out += npy_findings(where, head)
            return out
        pkls = [i for i in members if i.filename.endswith(".pkl")]
        if not pkls:
            out.append(_skipped(path, "a zip with no pickle inside: not a PyTorch checkpoint, not checked"))
        if len(pkls) > 1:
            out.append(Finding(WARN, path, f"holds {len(pkls)} pickles ({', '.join(i.filename for i in pkls)}); a "
                                           "PyTorch checkpoint has one"))
        for i in members:
            if i.filename.endswith(".py"):
                out.append(Finding(WARN, f"{path}:{i.filename}", "Python code inside a weights file: torch.load "
                                                                 "doesn't run it, but it has no reason to be there"))
        for i in pkls:
            where = f"{path}:{i.filename}"
            try:
                data = _read_member(z, i, max_pickle)
            except (zipfile.BadZipFile, RuntimeError, ValueError, OSError, EOFError) as e:
                out.append(_skipped(where, f"couldn't be read ({e}), so it couldn't be checked", FAIL))
                continue
            capped = max_pickle if i.file_size > max_pickle else None
            out += grade_pickle(where, scan_pickle(data), capped=capped)
    return out


# --- the audit -------------------------------------------------------------------------

def check(ref: str, *, hub: Hub | None = None, max_pickle: int = MAX_PICKLE) -> Report:
    """Audit a model repo at the commit `ref` names now. Raises HubError or ValueError when the repo itself can't be
    read; a single file that can't be read becomes a finding instead, so one gated file doesn't hide the rest."""
    hub = hub or Hub()
    repo, rev = hubmod.parse_ref(ref, hub.endpoint)
    info = hub.model_info(repo, rev)
    commit = info.get("sha")
    if not isinstance(commit, str) or not _COMMIT.match(commit):
        raise HubError(f"the Hub didn't say which commit {ref} is at", retryable=False)
    if rev is not None and _COMMIT.match(rev.lower()) and rev.lower() != commit:
        raise IntegrityError(f"asked for commit {rev}, the Hub answered with {commit}")
    report = Report(repo, rev, commit)
    if rev is None or rev.lower() != commit:
        moved = "no revision was given" if rev is None else f"{rev!r} isn't a full commit (a branch, tag or short hash)"
        report.add(WARN, "", f"{moved}, which can move to other files later: pin {repo}@{commit}")
    listing = hub.list_files(repo, commit)
    hidden = sorted(p for p, i in listing.items() if i.hidden)
    if hidden:
        report.add(WARN, "", f"the Hub hides the sha256 of {len(hidden)} file(s) until this model's licence is "
                             "accepted, so they can't be checked against it", unchecked=True)
    _weights(report, hub, listing, max_pickle)
    _remote_code(report, hub, listing)
    _checksums(report, hub, listing)
    _card(report, info)
    return report


def _open(hub: Hub, report: Report, info: FileInfo) -> hubmod.RemoteFile:
    return hub.open(report.repo, report.commit, info.path, size=info.size, sha256=info.lfs_sha256)


def _scan_remote_pickle(f: hubmod.RemoteFile, size: int, max_pickle: int) -> tuple[PickleScan, int | None]:
    """Scan a raw pickle, fetching only as far as its pickles go. A legacy PyTorch checkpoint is a few kilobytes of
    pickles followed by gigabytes of raw tensor bytes, so the read starts at FIRST_READ and grows eightfold only while
    the walk runs out of bytes, up to max_pickle. Returns the scan and, if the cap cut it short, the bytes read."""
    data = f.read(0, min(size, FIRST_READ, max_pickle))
    while True:
        scan = scan_pickle(data)
        limit = min(size, max_pickle)
        if not scan.ran_out or len(data) >= limit:
            return scan, (len(data) if scan.ran_out and size > len(data) else None)
        more = min(len(data) * 8, limit) - len(data)
        data += f.read(len(data), more)


def _numpy(path: str, f: hubmod.RemoteFile, size: int, max_pickle: int) -> list[Finding]:
    """A .npy or .npz as np.load reads it: by its first bytes, not its name. A zip is an .npz, the NPY magic is an
    array, and anything else np.load hands to pickle.load when allow_pickle=True, so it is scanned as a pickle."""
    head = f.read(0, min(size, MAX_NPY_HEADER))
    if head.startswith(_ZIP_MAGICS):
        return zip_findings(path, io.BufferedReader(_RangeIO(f, size), READ_AHEAD), max_pickle=max_pickle, npz=True)
    if head.startswith(_NPY_MAGIC):
        return npy_findings(path, head)
    if not head:
        return [_skipped(path, "empty: np.load refuses it")]
    scan, capped = _scan_remote_pickle(f, size, max_pickle)
    return grade_pickle(path, scan, capped=capped)


def _unreadable(report: Report, path: str, e: Exception) -> None:
    """A file that couldn't be read: a mismatch with what the Hub publishes fails, anything else is a warning."""
    if isinstance(e, IntegrityError):
        report.add(FAIL, path, str(e))
    else:
        report.add(WARN, path, f"couldn't be read, so it wasn't checked ({e})", unchecked=True)


def _weights(report: Report, hub: Hub, listing: dict[str, FileInfo], max_pickle: int) -> None:
    safetensors = sorted(p for p in listing if p.endswith(".safetensors"))
    pickles = sorted(p for p in listing if p.lower().endswith(PICKLE_EXT))
    for path in safetensors:
        try:
            _open(hub, report, listing[path])
            hub.header(report.repo, report.commit, path)
        except (HubError, IntegrityError) as e:
            _unreadable(report, path, e)
    for path in pickles:
        info = listing[path]
        try:
            f = _open(hub, report, info)
            head = f.read(0, min(info.size, 512))
            if head.startswith(_ZIP_MAGICS):
                report.findings += zip_findings(path, io.BufferedReader(_RangeIO(f, info.size), READ_AHEAD),
                                                max_pickle=max_pickle, npz=False)
            elif head[257:262] == b"ustar":
                report.findings.append(_skipped(path, "a tar archive, PyTorch's oldest checkpoint format, which "
                                                      "torch.load still unpickles; its pickles aren't read here, so "
                                                      "it can't be passed", FAIL))
            else:
                scan, capped = _scan_remote_pickle(f, info.size, max_pickle)
                report.findings += grade_pickle(path, scan, capped=capped, must_parse=not path.lower().endswith(".bin"))
        except (HubError, IntegrityError) as e:
            _unreadable(report, path, e)
    for path in sorted(listing):
        low, info = path.lower(), listing[path]
        try:
            if low.endswith((".npy", ".npz")):
                report.findings += _numpy(path, _open(hub, report, info), info.size, max_pickle)
            elif low.endswith(KERAS_EXT):
                report.add(WARN, path, "a Keras/HDF5 file, which can hold Lambda layers that run code when loaded; "
                                       "not inspected", unchecked=True)
        except (HubError, IntegrityError) as e:
            _unreadable(report, path, e)
    if not safetensors:
        if pickles:
            report.add(WARN, "", "no safetensors weights: the weights come only as pickles")
        else:
            report.add(INFO, "", "no model weights as .safetensors or a pickle format")


def _code_refs(auto_map, folder: str, listing: dict[str, FileInfo]) -> list[str] | None:
    """The Python files an auto_map points at, as the user would look for them. A value is `module.Class`, or
    `org/repo--module.Class` for code kept in another repo; tokenizers give a [slow, fast] pair, either may be null."""
    if not isinstance(auto_map, dict):
        return None
    values: list[str] = []
    for v in auto_map.values():
        values += [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)]
    refs = []
    for v in dict.fromkeys(values):
        other, _, local = v.rpartition("--")
        module = local.rsplit(".", 1)[0] if "." in local else local
        file = module.replace(".", "/") + ".py"
        if other:
            refs.append(f"{file} from another repo, {other}")
        else:
            full = posixpath.join(folder, file) if folder else file
            refs.append(file if full in listing else f"{file} (not in this repo)")
    return refs


def _remote_code(report: Report, hub: Hub, listing: dict[str, FileInfo]) -> None:
    for path in sorted(p for p in listing if posixpath.basename(p) in CONFIG_FILES):
        try:
            obj = json.loads(hub.get_file(report.repo, report.commit, path, info=listing[path]))
        except (HubError, IntegrityError) as e:
            _unreadable(report, path, e)
            continue
        except (ValueError, RecursionError):
            report.add(WARN, path, "isn't valid JSON, so it wasn't checked")
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("auto_map"):
            refs = _code_refs(obj["auto_map"], posixpath.dirname(path), listing)
            report.add(FAIL, path, "its auto_map makes transformers import Python code, so loading needs "
                                   "trust_remote_code=True" + (f": {', '.join(refs)}" if refs else
                                                               " (in a shape this check can't read)"))
        if posixpath.basename(path) == "adapter_config.json":
            base, rev = obj.get("base_model_name_or_path"), obj.get("revision")
            if isinstance(base, str) and base:
                if isinstance(rev, str) and _COMMIT.match(rev.lower()):
                    report.add(INFO, path, f"an adapter for {base} at commit {rev}")
                else:
                    report.add(INFO, path, f"an adapter for {base}, not pinned to a commit (no revision), so the "
                                           "base it loads onto can change")
    code = sorted(p for p in listing if p.endswith(".py"))
    if code:
        shown = ", ".join(code[:3]) + (", ..." if len(code) > 3 else "")
        report.add(INFO, "", f"ships {len(code)} Python file(s) ({shown}); transformers imports none of them unless a "
                             "config's auto_map points at one and you pass trust_remote_code=True")


def _is_sums(path: str) -> bool:
    name = posixpath.basename(path).lower()
    return name in ("sha256sums", "sha256sums.txt") or name.endswith(".sha256")


def _parse_sums(text: str, path: str) -> tuple[list[tuple[str, str]], int]:
    """(file path in the repo, sha256) for each line of a sums file, and the count of lines that weren't one. Takes
    `sha256sum`'s text (`hex  path`) and binary (`hex *path`) lines, BSD's `SHA256 (path) = hex`, a leading `./`,
    and a bare hash in `<file>.sha256`. Paths are relative to the sums file's folder."""
    folder, entries, bad = posixpath.dirname(path), [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if m := _SUM_LINE.fullmatch(line):
            digest, name = m[1], m[2]
        elif m := _BSD_LINE.fullmatch(line):
            name, digest = m[1], m[2]
        elif _HEX_ONLY.fullmatch(line) and path.lower().endswith(".sha256"):
            digest, name = line, posixpath.basename(path)[:-len(".sha256")]
        else:
            bad += 1
            continue
        name = name.strip()
        while name.startswith("./"):
            name = name[2:]
        full = posixpath.normpath(posixpath.join(folder, name)) if folder else posixpath.normpath(name)
        if full.startswith("../") or full.startswith("/"):
            bad += 1
            continue
        entries.append((full, digest.lower()))
    return entries, bad


def _checksums(report: Report, hub: Hub, listing: dict[str, FileInfo]) -> None:
    sums_files = sorted(p for p in listing if _is_sums(p))
    covered = set(sums_files)
    for sums in sums_files:
        try:
            text = hub.get_file(report.repo, report.commit, sums, info=listing[sums], limit=MAX_SUMS)
        except (HubError, IntegrityError) as e:
            _unreadable(report, sums, e)
            continue
        entries, bad = _parse_sums(text.decode("utf-8", "replace"), sums)
        if bad:
            report.add(WARN, sums, f"{bad} line(s) aren't `sha256  path` and were skipped")
        ok = 0
        for path, digest in entries:
            covered.add(path)
            info = listing.get(path)
            if info is None:
                report.add(FAIL, path, f"listed in {sums} but not in the repo")
                continue
            if info.lfs_sha256 is not None:
                actual = info.lfs_sha256  # the Hub publishes it: weights need not be downloaded
            elif info.hidden:
                report.add(WARN, path, "the Hub hides its sha256 until the licence is accepted, so it wasn't checked")
                continue
            elif info.size > MAX_HASHED:
                report.add(WARN, path, f"kept in Git at {_size(info.size)}, too large to download and hash here")
                continue
            else:
                try:
                    data = hub.get_file(report.repo, report.commit, path, info=info, limit=max(info.size, 1))
                except (HubError, IntegrityError) as e:
                    _unreadable(report, path, e)
                    continue
                actual = hashlib.sha256(data).hexdigest()
            if actual != digest:
                report.add(FAIL, path, f"its sha256 is {actual[:16]}..., but {sums} says {digest[:16]}...")
            else:
                ok += 1
        if entries:
            report.add(INFO, sums, f"all {ok} files it lists match their sha256" if ok == len(entries)
                       else f"{ok} of {len(entries)} files it lists match their sha256")
    if sums_files:
        left = sorted(p for p in listing if p not in covered and p != ".gitattributes")
        if left:
            names = ", ".join(left[:5]) + (", ..." if len(left) > 5 else "")
            report.add(INFO, "", f"{len(left)} file(s) not in {posixpath.basename(sums_files[0])}: {names}")


def _card(report: Report, info: dict) -> None:
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    licence = card.get("license_name") if card.get("license") == "other" else card.get("license")
    if not licence:
        licence = next((t[8:] for t in info.get("tags") or [] if isinstance(t, str) and t.startswith("license:")), None)
    if licence:
        report.add(INFO, "", f"licence: {licence}")
    else:
        report.add(WARN, "", "the model card states no licence, so the terms of use are unknown")
    base = card.get("base_model")
    bases = [base] if isinstance(base, str) else [b for b in base if isinstance(b, str)] if isinstance(base, list) else []
    if bases:
        report.add(INFO, "", f"base model{'s' if len(bases) > 1 else ''}: {', '.join(bases)} (the card names a repo, "
                             "not a commit)")
