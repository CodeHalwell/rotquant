"""Exercise both halves of chunked Colab transfers entirely on a private filesystem."""

import hashlib
import json
import zipfile
from pathlib import Path
from types import FunctionType

import pytest

from rotquant import colab
from rotquant import colab_transfer as chunks


class Files:
    """Use isolated kernel source, without importing local objects in its namespace."""

    def __init__(self, tmp_path):
        self.base = tmp_path / "content"
        self.base.mkdir()
        self.job = "rq-abcdef0123456789"
        self.receipt = {
            "job_id": self.job,
            "sha256": "a" * 64,
            "session": "existing",
            "receipt": str(tmp_path / "receipt.json"),
            "weights": True,
            "owned": False,
        }
        self.error = None
        self.calls = []
        self.progress = []
        # The kernel has no controller imports or globals.
        self.remote = FunctionType(chunks.remote_transfer.__code__, {})
        self.remote.__kwdefaults__ = chunks.remote_transfer.__kwdefaults__

    def execute(self, receipt, action, **opts):
        reply = self.remote(action, self.job, {**opts, "sha256": receipt["sha256"]}, self.base)
        if self.error == "lost_ack" and action == "push_parts" and reply["end"] == opts["total"]:
            self.error = None
            raise RuntimeError("Connection lost after publication")
        return reply

    def call(self, mode, flag, session, src, dst, timeout):
        assert flag == "-s" and session == "existing"
        if mode == "upload":
            dst = self.base / Path(dst).relative_to("/content")
        else:
            assert mode == "download"
            src = self.base / Path(src).relative_to("/content")
        payload = src.read_bytes()
        assert 0 < len(payload) <= chunks.CHUNK
        self.calls.append((mode, len(payload)))
        if self.error == mode:
            payload = bytes([payload[0] ^ 1]) + payload[1:]
        dst.write_bytes(payload)

    def publish(self, payload):
        job = self.base / self.job
        job.mkdir()
        (job / "job.json").write_text(json.dumps({"sha256": self.receipt["sha256"]}))
        detail = {
            "state": "complete",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
        (job / "status.json").write_text(json.dumps(detail))
        (job / "output.zip").write_bytes(payload)
        return detail

    def move(self, path, total, archive=None):
        chunks.transfer(
            self.receipt,
            path,
            total,
            self.progress.append,
            call=self.call,
            execute=self.execute,
            archive=archive,
        )


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(chunks, "CHUNK", 37)
    return Files(tmp_path)


@pytest.mark.parametrize("length", [1, 37, 38, 296, 297, 678])
def test_round_trip_reuses_bounded_slots_and_preserves_archive(files, tmp_path, length):
    payload = bytes(i % 247 for i in range(length))
    source, destination = tmp_path / "source.zip", tmp_path / "destination.zip"
    source.write_bytes(payload)
    files.move(source, length)
    assert (files.base / (files.job + ".zip")).read_bytes() == payload
    detail = files.publish(payload)
    files.move(destination, length, detail["sha256"])
    assert destination.read_bytes() == payload
    assert len(files.calls) == 2 * ((length + 36) // 37)
    assert {p.name for p in files.base.iterdir()} == {files.job, files.job + ".zip"}
    assert (files.base / files.job / "output.zip").read_bytes() == payload


def test_lost_final_ack_can_replay_without_appending_the_last_batch(files, tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(bytes(range(199)) * 3)
    files.error = "lost_ack"
    files.move(source, source.stat().st_size)
    assert (files.base / (files.job + ".zip")).read_bytes() == source.read_bytes()
    assert sum("Retrying" in text for text in files.progress) == 1


@pytest.mark.parametrize("mode", ["upload", "download"])
def test_damaged_part_retries_but_never_publishes(files, tmp_path, mode):
    payload = b"data" * 19
    path = tmp_path / "data.zip"
    if mode == "upload":
        path.write_bytes(payload)
        archive = None
    else:
        archive = files.publish(payload)["sha256"]
    files.error = mode
    with pytest.raises(ValueError, match="digest mismatch"):
        files.move(path, len(payload), archive)
    assert sum("Retrying" in text for text in files.progress) == 2
    assert not (files.base / (files.job + ".zip")).exists()
    assert not list(files.base.glob("*.partial"))
    assert not list(files.base.glob("*.bin"))


def test_input_cannot_replace_an_existing_archive(files, tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(b"new" * 32)
    previous = files.base / (files.job + ".zip")
    previous.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        files.move(source, source.stat().st_size)
    assert previous.read_bytes() == b"original"


def test_output_refuses_other_jobs_and_unsafe_ranges(files, tmp_path):
    payload = b"abc" * 99
    state = files.publish(payload)
    with pytest.raises(ValueError, match="does not match"):
        files.move(tmp_path / "output.zip", len(payload), "b" * 64)
    assert not files.calls
    params = {
        "offset": 0,
        "chunk": 37,
        "total": len(payload),
        "token": "0" * 16,
        "archive": state["sha256"],
    }
    for change in ({"offset": -1}, {"offset": 3}, {"chunk": 2**30}, {"token": "../../other"}):
        with pytest.raises(ValueError):
            files.execute(files.receipt, "pull_parts", **{**params, **change})


def test_weights_reassemble_before_collect_and_verify_final_digest(files, tmp_path, monkeypatch):
    monkeypatch.setattr(colab, "_call", files.call)
    monkeypatch.setattr(colab, "_exec", files.execute)
    Path(files.receipt["receipt"]).write_text(json.dumps(files.receipt))
    path = tmp_path / "worker.zip"
    with zipfile.ZipFile(path, "x", allowZip64=True) as bundle:
        bundle.writestr("results/run/model/file.safetensors", bytes(range(217)))
        bundle.writestr("result.json", '{"status":"passed"}')
    detail = files.publish(path.read_bytes())
    job = files.base / files.job
    # Correct part hashes alone cannot authorize a changed archive.
    expected = dict(detail)
    detail["sha256"] = "c" * 64
    (job / "status.json").write_text(json.dumps(detail))
    with pytest.raises(ValueError, match="output digest mismatch"):
        colab._collect(files.receipt, detail, files.progress.append)
    assert not (tmp_path / "output").exists()
    assert not (tmp_path / "collected.json").exists()
    (job / "status.json").write_text(json.dumps(expected))
    result = colab._collect(files.receipt, expected, files.progress.append)
    assert result["status"] == "passed"
    assert (tmp_path / "output/results/run/model/file.safetensors").read_bytes() == bytes(
        range(217)
    )


def test_default_part_size_uses_a_bounded_transfer_for_large_archives(tmp_path):
    files = Files(tmp_path)
    source, destination = tmp_path / "source.zip", tmp_path / "download.zip"
    source.write_bytes(b"q" * chunks.CHUNK + b"tail")
    files.move(source, source.stat().st_size)
    detail = files.publish(source.read_bytes())
    files.move(destination, detail["bytes"], detail["sha256"])
    assert sorted(n for op, n in files.calls if op == "download") == [4, 16 << 20]
    assert colab.digest(destination) == colab.digest(source)


@pytest.mark.parametrize("action", ["pull_parts", "push_parts", "clean_parts", "status"])
def test_controller_sends_only_the_self_contained_kernel_handler(files, monkeypatch, action):
    import ast

    def invoke(op, flag, session, timeout, seconds, option, path):
        assert (op, flag, session, timeout, seconds, option) == (
            "exec",
            "-s",
            "existing",
            "--timeout",
            "180",
            "-f",
        )
        script = ast.parse(path.read_text()).body[0].value
        assert script.func.id == "exec"
        namespace = ast.literal_eval(script.args[1])
        assert not namespace
        code = ast.parse(ast.literal_eval(script.args[0]))
        expected = "_remote" if action == "status" else "remote_transfer"
        assert [node.name for node in code.body if isinstance(node, ast.FunctionDef)] == [expected]
        calls = [
            n
            for n in ast.walk(code.body[-1])
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == expected
        ]
        assert len(calls) == 1
        assert [ast.literal_eval(n) for n in calls[0].args] == [
            action,
            files.job,
            {"sha256": files.receipt["sha256"]},
        ]
        return 'RQJSON {"accepted":true}\n'

    monkeypatch.setattr(colab, "_call", invoke)
    assert colab._exec(files.receipt, action) == {"accepted": True}
