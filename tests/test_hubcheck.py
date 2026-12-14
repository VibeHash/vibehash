"""vibehash.hubcheck: a read-only audit of a Hugging Face model repo, against the fake Hub of tests/test_hub.py.

Every pickle here is built with pickle.dumps or by hand and only ever scanned, never loaded.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import os
import pickle
import struct
import tarfile
import unittest
import zipfile
from unittest import mock

import numpy as np

from tests.test_hub import CONFIG, HubTestCase, rand, safetensors_bytes, single_files
from vibehash import cli, hubcheck
from vibehash.hubcheck import FAIL, INFO, WARN, scan_pickle

TORCH_MAGIC = 0x1950A86A20F9469CFC6C  # torch.serialization.MAGIC_NUMBER, the first pickle of the legacy format


class Evil:
    def __reduce__(self):
        return os.system, ("echo pwned",)


def rebuild_pickle() -> bytes:
    """What a torch zip's data.pkl starts with: a GLOBAL of an allowed rebuild function."""
    return b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\nq\x00."


def unicode(s: str) -> bytes:
    raw = s.encode()
    return b"\x8c" + bytes([len(raw)]) + raw  # SHORT_BINUNICODE


def torch_zip(extra: dict | None = None, data: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", rebuild_pickle())
        z.writestr("archive/data/0", data if data is not None else rand(1 << 20, 9))
        z.writestr("archive/version", "3\n")
        for name, content in (extra or {}).items():
            z.writestr(name, content)
    return buf.getvalue()


def npy_with_descr(descr: str) -> bytes:
    """A .npy header naming `descr` as written, which np.save would never write but np.load reads."""
    header = repr({"descr": descr, "fortran_order": False, "shape": (1,)}).encode()
    header += b" " * (63 - (10 + len(header)) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header


def npy(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=True)
    return buf.getvalue()


def npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def sums(files: dict, fmt: str = "{h}  {p}") -> bytes:
    return "".join(fmt.format(h=hashlib.sha256(d).hexdigest(), p=p) + "\n" for p, d in sorted(files.items())).encode()


def levels(report, level: str) -> list:
    return [f for f in report.findings if f.level == level]


def about(report, path: str, level: str | None = None) -> list:
    return [f for f in report.findings if f.path == path and (level is None or f.level == level)]


# --- the opcode scanner on its own ---------------------------------------------------------

class ScanPickleTests(unittest.TestCase):
    def test_a_reduce_to_os_system_is_seen(self):
        scan = scan_pickle(pickle.dumps(Evil(), protocol=2))
        self.assertTrue(any(i.endswith(".system") and i.split(".")[0] in ("os", "posix", "nt") for i in scan.imports))
        self.assertEqual(scan.problems, [])

    def test_stack_global_with_memoised_strings(self):
        scan = scan_pickle(pickle.dumps(collections.OrderedDict(a=1), protocol=4))
        self.assertEqual(scan.imports, ["collections.OrderedDict"])
        self.assertEqual(scan.problems, [])

    def test_global_opcode(self):
        self.assertEqual(scan_pickle(pickle.dumps(collections.OrderedDict(a=1), protocol=2)).imports,
                         ["collections.OrderedDict"])

    def test_a_popped_decoy_doesnt_hide_the_real_import(self):
        # 'os', 'decoy', POP, 'system', STACK_GLOBAL: "the last two strings pushed" would read decoy.system
        data = b"\x80\x04" + unicode("os") + unicode("decoy") + b"0" + unicode("system") + b"\x93."
        self.assertEqual(scan_pickle(data).imports, ["os.system"])

    def test_memo_and_dup_are_followed(self):
        # 'os' MEMOIZE POP ... BINGET 0, 'system' STACK_GLOBAL
        data = b"\x80\x04" + unicode("os") + b"\x94" + b"0" + b"h\x00" + unicode("system") + b"\x93."
        self.assertEqual(scan_pickle(data).imports, ["os.system"])
        data = b"\x80\x04" + unicode("posix") + b"2" + b"0" + unicode("system") + b"\x93."  # DUP then POP
        self.assertEqual(scan_pickle(data).imports, ["posix.system"])

    def test_an_unresolved_stack_global_fails_closed(self):
        data = b"\x80\x04" + b"]" + unicode("system") + b"\x93."  # a list as the module name
        scan = scan_pickle(data)
        self.assertTrue(any("STACK_GLOBAL" in p for p in scan.problems), scan.problems)

    def test_extension_registry_opcodes_fail(self):
        for op in (b"\x82\x01", b"\x83\x01\x00", b"\x84\x01\x00\x00\x00"):
            scan = scan_pickle(b"\x80\x02" + op + b".")
            self.assertTrue(any("EXT" in p for p in scan.problems), (op, scan.problems))

    def test_a_truncated_pickle_is_broken(self):
        scan = scan_pickle(pickle.dumps({"a": [1, 2, 3]}, protocol=4)[:-3])
        self.assertTrue(scan.broken)
        self.assertIsNone(scan_pickle(pickle.dumps({"a": [1, 2, 3]}, protocol=4)).broken)

    def test_every_pickle_of_the_legacy_torch_format(self):
        data = b"".join(pickle.dumps(x, protocol=2) for x in (TORCH_MAGIC, 1001, {"little_endian": True}))
        data += pickle.dumps(Evil(), protocol=2) + pickle.dumps(["0"], protocol=2) + rand(256, 3)
        scan = scan_pickle(data)
        self.assertTrue(any(i.endswith(".system") for i in scan.imports), scan.imports)
        self.assertEqual(scan.problems, [])

    def test_the_legacy_magic_is_known_by_value_not_by_bytes(self):
        # torch compares the unpickled magic number, so protocol 0 and a memoised copy both count
        for first in (pickle.dumps(TORCH_MAGIC, protocol=0),
                      b"\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19q\x00."):  # LONG1, BINPUT 0, STOP
            data = first + b"".join(pickle.dumps(x, protocol=0) for x in (1001, {}))
            data += pickle.dumps(Evil(), protocol=0) + pickle.dumps(["0"], protocol=0) + rand(64, 2)
            scan = scan_pickle(data)
            self.assertTrue(any(i.endswith(".system") for i in scan.imports), (first, scan.imports))


# --- whole repos on the fake Hub -----------------------------------------------------------

class CheckTestCase(HubTestCase):
    def add(self, files: dict, repo: str = "acme/x", **kw) -> str:
        return self.fake.add_commit(repo, files, **kw)

    def check(self, ref: str, **kw):
        return hubcheck.check(ref, hub=self.hub, **kw)


class PinningTests(CheckTestCase):
    def test_a_clean_repo_pinned_by_commit(self):
        commit = self.add(single_files())
        report = self.check(f"acme/x@{commit}")
        self.assertEqual(report.commit, commit)
        self.assertEqual(levels(report, FAIL) + levels(report, WARN), [])
        self.assertFalse(report.failed(strict=True))

    def test_a_branch_gets_a_warning_naming_the_commit(self):
        commit = self.add(single_files())
        for ref in ("acme/x", "acme/x@main"):
            report = self.check(ref)
            warns = [f for f in levels(report, WARN) if commit in f.what]
            self.assertEqual(len(warns), 1, report.findings)
            self.assertFalse(report.failed())
            self.assertTrue(report.failed(strict=True))


class PickleTests(CheckTestCase):
    def test_an_evil_pickle_fails(self):
        commit = self.add({**single_files(), "extra.pkl": pickle.dumps(Evil(), protocol=2)})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "extra.pkl", FAIL), report.findings)
        self.assertTrue(report.failed())

    def test_an_allowed_pickle_warns(self):
        commit = self.add({**single_files(), "state.pkl": pickle.dumps(collections.OrderedDict(a=1), protocol=4)})
        report = self.check(f"acme/x@{commit}")
        self.assertEqual(about(report, "state.pkl", FAIL), [])
        self.assertTrue(about(report, "state.pkl", WARN))

    def test_a_pickle_past_the_cap_says_the_tail_is_unchecked(self):
        big = pickle.dumps(collections.OrderedDict(a=rand(8192, 1)), protocol=4)
        commit = self.add({**single_files(), "big.pkl": big})
        report = self.check(f"acme/x@{commit}", max_pickle=1024)
        warns = about(report, "big.pkl", WARN)
        self.assertTrue(warns and any("not checked" in f.what for f in warns), report.findings)
        self.assertEqual(about(report, "big.pkl", FAIL), [])

    def test_a_raw_pickle_is_read_only_as_far_as_its_end(self):
        legacy = b"".join(pickle.dumps(x, protocol=2) for x in (TORCH_MAGIC, 1001, {}, collections.OrderedDict(), ["0"]))
        weights = legacy + rand(3 << 20, 4)  # the tensors' raw bytes follow the five pickles
        commit = self.add({"pytorch_model.bin": weights})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "pytorch_model.bin", WARN), report.findings)
        self.assertEqual(levels(report, FAIL), [])
        self.assertLess(self.fake.cdn_bytes, 2 << 20)

    def test_a_bin_in_another_format_isnt_downloaded_to_the_cap(self):
        commit = self.add({**single_files(), "openvino_model.bin": b"\xff" + rand(3 << 20, 5)})
        report = self.check(f"acme/x@{commit}")
        warns = about(report, "openvino_model.bin", WARN)
        self.assertTrue(warns and "not recognised" in warns[0].what, report.findings)
        self.assertLess(self.fake.cdn_bytes, 2 << 20)

    def test_a_torch_zip_is_scanned_by_range_without_the_tensors(self):
        z = torch_zip()
        commit = self.add({"pytorch_model.bin": z, "config.json": json.dumps(CONFIG).encode()})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "pytorch_model.bin:archive/data.pkl", WARN), report.findings)
        self.assertEqual(levels(report, FAIL), [])
        self.assertLess(self.fake.cdn_bytes, len(z) // 4)

    def test_every_pickle_and_any_code_inside_a_torch_zip(self):
        z = torch_zip({"archive/extra.pkl": pickle.dumps(Evil(), protocol=2), "archive/hook.py": b"import os\n"})
        commit = self.add({"pytorch_model.bin": z})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "pytorch_model.bin:archive/extra.pkl", FAIL), report.findings)
        self.assertTrue(about(report, "pytorch_model.bin:archive/hook.py", WARN), report.findings)
        self.assertTrue(any("pickles" in f.what for f in about(report, "pytorch_model.bin", WARN)), report.findings)

    def test_object_arrays_in_npy_and_npz(self):
        commit = self.add({**single_files(), "ok.npy": npy(np.arange(4, dtype=np.float32)),
                           "bad.npy": npy(np.array([{"a": 1}], dtype=object)),
                           "ok.npz": npz(a=np.zeros(3)), "bad.npz": npz(a=np.zeros(3), b=np.array([None, 1], dtype=object)),
                           "fields.npy": npy(np.zeros(2, dtype=[("Offset", "<f4")]))})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "bad.npy", FAIL), report.findings)
        self.assertTrue(about(report, "bad.npz:b.npy", FAIL), report.findings)
        for path in ("ok.npy", "ok.npz", "ok.npz:a.npy", "fields.npy", "bad.npz:a.npy"):
            self.assertEqual(about(report, path, FAIL), [], path)

    def test_object_dtypes_in_any_spelling_numpy_reads(self):
        # np.load passes the header's descr to np.dtype, which reads "object", "2O" and "(2,)O" as object arrays.
        for descr in ("object", "2O", "(2,)O", "|O", "float32"):
            header = hubcheck.npy_findings("a.npy", npy_with_descr(descr))
            self.assertTrue([f for f in header if f.level == FAIL or f.unchecked], descr)
        for arr in (np.zeros(2, np.float16), np.zeros(2, "<M8[ns]"), np.zeros(2, "m8[10ms]"), np.zeros(2, "S4"),
                    np.zeros(2, "U3"), np.zeros(2, bool), np.zeros(2, np.complex64), np.zeros(2, "V8")):
            self.assertEqual(hubcheck.npy_findings("a.npy", npy(arr)), [], arr.dtype)

    def test_numpy_files_are_read_by_content_as_np_load_does(self):
        hidden = io.BytesIO()
        with zipfile.ZipFile(hidden, "w") as z:
            z.writestr("data", npy(np.array([None], dtype=object)))  # NpzFile reads any member with the NPY magic
            z.writestr("notes", b"plain bytes")
        commit = self.add({**single_files(), "arr.npy": pickle.dumps(Evil(), protocol=2),
                           "zipped.npy": npz(b=np.array([None], dtype=object)), "x.npz": hidden.getvalue()})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "arr.npy", FAIL), report.findings)
        self.assertTrue(about(report, "zipped.npy:b.npy", FAIL), report.findings)
        self.assertTrue(about(report, "x.npz:data", FAIL), report.findings)
        self.assertEqual(about(report, "x.npz:notes"), [])

    def test_a_tar_checkpoint_is_not_passed(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as t:
            payload = pickle.dumps(Evil(), protocol=2)
            info = tarfile.TarInfo("pickle")
            info.size = len(payload)
            t.addfile(info, io.BytesIO(payload))
        commit = self.add({**single_files(), "old_model.bin": buf.getvalue()})
        report = self.check(f"acme/x@{commit}")
        fails = about(report, "old_model.bin", FAIL)
        self.assertTrue(fails and "tar" in fails[0].what, report.findings)


class SafetensorsTests(CheckTestCase):
    def test_a_corrupt_header_fails(self):
        good = safetensors_bytes({"w": ("F32", [2], rand(8, 1))})
        header = b'{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,99]}}'  # 99 bytes claimed for 8
        bad = struct.pack("<Q", len(header)) + header + rand(8, 2)
        commit = self.add({"model.safetensors": bad, "other.safetensors": good})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "model.safetensors", FAIL), report.findings)
        self.assertEqual(about(report, "other.safetensors", FAIL), [])

    def test_pickle_weights_without_safetensors_warn(self):
        commit = self.add({"pytorch_model.bin": torch_zip()})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(any("safetensors" in f.what for f in levels(report, WARN) if f.path == ""), report.findings)


class RemoteCodeTests(CheckTestCase):
    def test_auto_map_needs_trust_remote_code(self):
        config = {**CONFIG, "auto_map": {"AutoModel": "modeling_x.XModel", "AutoConfig": "other/repo--configuration_x.XConfig"}}
        tok = {"auto_map": {"AutoTokenizer": ["tokenization_x.XTok", None]}}
        commit = self.add({**single_files(), "config.json": json.dumps(config).encode(), "modeling_x.py": b"",
                           "tokenizer_config.json": json.dumps(tok).encode()})
        report = self.check(f"acme/x@{commit}")
        fails = about(report, "config.json", FAIL)
        self.assertEqual(len(fails), 1, report.findings)
        self.assertIn("trust_remote_code", fails[0].what)
        self.assertIn("modeling_x.py", fails[0].what)
        self.assertIn("other/repo", fails[0].what)
        tok_fails = about(report, "tokenizer_config.json", FAIL)
        self.assertTrue(tok_fails and "tokenization_x.py" in tok_fails[0].what, report.findings)
        self.assertIn("not in this repo", tok_fails[0].what)

    def test_nested_and_other_config_files(self):
        auto = json.dumps({"auto_map": {"AutoImageProcessor": "proc.P"}}).encode()
        commit = self.add({**single_files(), "encoder/config.json": auto, "preprocessor_config.json": auto})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "encoder/config.json", FAIL), report.findings)
        self.assertTrue(about(report, "preprocessor_config.json", FAIL), report.findings)

    def test_python_files_without_auto_map_are_noted(self):
        commit = self.add({**single_files(), "code/train.py": b"print(1)\n", "code/pkg/util.py": b""})
        report = self.check(f"acme/x@{commit}")
        self.assertEqual(levels(report, FAIL), [])
        self.assertTrue(any("Python" in f.what for f in levels(report, INFO)), report.findings)

    def test_an_adapter_base_without_a_revision(self):
        adapter = {"base_model_name_or_path": "org/base", "peft_type": "LORA"}
        commit = self.add({**single_files(), "adapter_config.json": json.dumps(adapter).encode()})
        found = about(self.check(f"acme/x@{commit}"), "adapter_config.json")
        self.assertTrue(any("org/base" in f.what and "commit" in f.what for f in found), found)
        pinned = {**adapter, "revision": "a" * 40}
        commit = self.add({**single_files(), "adapter_config.json": json.dumps(pinned).encode()}, repo="acme/y")
        found = about(self.check(f"acme/y@{commit}"), "adapter_config.json")
        self.assertFalse(any("not pinned" in f.what for f in found), found)


class ChecksumTests(CheckTestCase):
    def files(self) -> dict:
        return {**single_files(), "README.md": b"# x\n", "code/a.py": b"x = 1\n"}

    def test_matching_sums_in_every_spelling(self):
        files = self.files()
        for i, fmt in enumerate(("{h}  {p}", "{h} *{p}", "{h}  ./{p}")):
            commit = self.add({**files, "SHA256SUMS": sums(files, fmt)}, repo=f"acme/s{i}")
            report = self.check(f"acme/s{i}@{commit}")
            self.assertEqual(levels(report, FAIL), [], (fmt, report.findings))
            self.assertTrue(any("SHA256SUMS" in f.path and "match" in f.what for f in levels(report, INFO)),
                            report.findings)

    def test_a_tampered_line_and_a_missing_file_fail(self):
        files = self.files()
        text = sums({**files, "gone.bin": b"x"}).replace(hashlib.sha256(b"x = 1\n").hexdigest().encode(), b"0" * 64)
        commit = self.add({**files, "SHA256SUMS": text})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(about(report, "code/a.py", FAIL), report.findings)
        self.assertTrue(about(report, "gone.bin", FAIL), report.findings)

    def test_weights_are_compared_without_downloading_them(self):
        files = self.files()
        commit = self.add({**files, "SHA256SUMS": sums(files)})
        self.check(f"acme/x@{commit}")
        self.assertLess(self.fake.cdn_bytes, len(files["model.safetensors"]) // 2)

    def test_files_the_sums_leave_out_are_noted(self):
        files = self.files()
        commit = self.add({**files, "SHA256SUMS": sums({"README.md": files["README.md"]})})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(any("not in SHA256SUMS" in f.what for f in levels(report, INFO)), report.findings)


class SummaryTests(CheckTestCase):
    def test_the_all_clear_only_when_everything_was_checked(self):
        clean = self.add(single_files())
        self.assertIn("nothing found that runs code on load", str(self.check(f"acme/x@{clean}")))
        partly = self.add({**single_files(), "tf_model.h5": b"\x89HDF\r\n\x1a\n"}, repo="acme/h5")
        text = str(self.check(f"acme/h5@{partly}"))
        self.assertNotIn("nothing found", text)
        self.assertIn("1 file(s) weren't checked", text)


class CardTests(CheckTestCase):
    def test_base_model_as_a_list(self):
        commit = self.add(single_files(), card={"license": "apache-2.0", "base_model": ["org/a", "org/b"]})
        report = self.check(f"acme/x@{commit}")
        text = " ".join(f.what for f in levels(report, INFO))
        self.assertIn("org/a", text)
        self.assertIn("org/b", text)
        self.assertIn("apache-2.0", text)

    def test_no_licence_warns(self):
        commit = self.add(single_files(), licence=None, card={})
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(any("licence" in f.what for f in levels(report, WARN)), report.findings)

    def test_a_gated_repo_is_checked_as_far_as_it_can_be(self):
        commit = self.add(single_files(), gated=True)
        report = self.check(f"acme/x@{commit}")
        self.assertTrue(levels(report, WARN), report.findings)


class CliTests(CheckTestCase):
    def run_cli(self, *args) -> tuple[int, str]:
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"HF_ENDPOINT": self.fake.endpoint}), contextlib.redirect_stdout(out):
            try:
                cli.main(["hub", "check", *args])
                code = 0
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
        return code, out.getvalue()

    def test_exit_codes_and_json(self):
        clean = self.add(single_files())
        code, out = self.run_cli(f"acme/x@{clean}", "--json")
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertEqual(report["commit"], clean)
        self.assertEqual(report["counts"]["fail"], 0)
        self.assertEqual(self.run_cli("acme/x")[0], 0)
        self.assertEqual(self.run_cli("acme/x", "--strict")[0], 1)
        bad = self.add({**single_files(), "x.pkl": pickle.dumps(Evil(), protocol=2)}, repo="acme/bad")
        code, out = self.run_cli(f"acme/bad@{bad}")
        self.assertEqual(code, 1)
        self.assertIn("x.pkl", out)


if __name__ == "__main__":
    unittest.main()
