"""Export or inspect a single rq-stream-planes-v1 study arm.

python -m scripts.shortlist_stream_export plan lfm pair --scores study/scores.json
python -m scripts.shortlist_stream_export export lfm pair out.rqs --scores study/scores.json
python -m scripts.shortlist_stream_export verify lfm pair out.rqs --sha256 PACKED_SHA
python -m scripts.shortlist_stream_export read lfm pair out.rqs down.npy --sha256 PACKED_SHA \
    --tensor blk.2.ffn_down_exps.weight --expert 0

Without --source, export streams the pinned GGUF from the Hub. Keep the export
receipt and its artifact SHA-256. Read without --expert extracts a raw tensor.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from scripts import shortlist_archive as archive
from scripts import shortlist_eval as ev
from scripts import shortlist_gguf as hub
from scripts import shortlist_stream as study
from scripts import shortlist_stream_codec as codec
from scripts import shortlist_stream_input as fetch

CHUNK = 8 << 20
RESERVE = 8 << 30


def _scale(name):
    return name.removesuffix(".weight") + ".scale"


def _shape(t):
    width, rows, _ = t["shape"]
    return rows, width


def _rotation(name, j, mode):
    return f"{name}/{j}" if mode > 0 else None


class Plan:
    """Translate physical GGUF offsets, retaining every original gap and trailer."""

    def __init__(self, index, arm, scores=None):
        if index["key"] not in study.PROTECTED or index["control"] or arm not in study.ARMS:
            raise ValueError("Expected a primary MoE GGUF and known arm")
        hub.validate(index)
        self.index, self.arm = index, arm
        self.header, self.modes = study.directory(index, arm)
        self.offsets, self.strides = {}, {}
        self.expected = None
        self.tensors = index["tensors"]
        delta = len(self.header)
        for name in sorted(self.tensors, key=lambda n: self.tensors[n]["offset"]):
            t = self.tensors[name]
            self.offsets[name] = t["offset"] + delta
            if not name.endswith("_exps.weight"):
                continue
            shape = _shape(t)
            count = t["shape"][-1]
            if (
                count != index["metadata"][index["architecture"] + ".expert_count"]
                or t["bytes"] % count
            ):
                raise ValueError("Wrong expert inventory")
            scale = self.tensors.get(_scale(name))
            if t["type"] == "NVFP4":
                if not scale or scale["type"] != "F32" or scale["shape"] != [count]:
                    raise ValueError("Invalid external scale inventory")
                if scale["offset"] >= t["offset"]:
                    raise ValueError("Expected scale bank before projection")
            elif scale is not None:
                raise ValueError("Unexpected external scale")
            if name in self.modes:
                stride = codec._check(shape, abs(self.modes[name]))
                self.strides[name] = stride
                delta += stride * count - t["bytes"]
        self.metadata = {
            "bytes": index["bytes"] + delta,
            "header_bytes": len(self.header),
            "changed_banks": len(self.modes),
            "header_sha256": hashlib.sha256(self.header).hexdigest(),
        }
        if scores is not None:
            self._study(scores)

    def _study(self, scores):
        key = self.index["key"]
        if (
            scores.get("format") != "rq-whole-model-ladder-v1"
            or scores.get("key") != key
            or scores.get("reference") != hub.spec(key)
            or scores.get("source_sha256") != self.index["sha256"]
            or self.arm not in scores.get("arms", [])
        ):
            raise ValueError("Study does not match source or arm")
        recorded = scores.get("scores", {}).get(self.arm, {})
        if any(recorded.get(k) != v for k, v in self.metadata.items()):
            raise ValueError("Study header or size mismatch")
        self.expected = {}
        for name, mode in self.modes.items():
            identity = f"{name}/{mode}"
            proof = scores.get("bank_sha256", {}).get(identity)
            size = self.strides[name] * self.tensors[name]["shape"][-1]
            if (
                not isinstance(proof, list)
                or len(proof) != 2
                or proof[0] != size
                or not isinstance(proof[1], str)
                or len(proof[1]) != 64
            ):
                raise ValueError(f"Missing or wrong bank proof for {identity}")
            self.expected[identity] = proof


class Ranges(io.RawIOBase):
    """Sequential buffered reads keep a projection from becoming one Hub request."""

    def __init__(self, index):
        self.index, self.pos = index, 0

    def readable(self):
        return True

    def readinto(self, buf):
        n = min(len(buf), 48 << 20, self.index["bytes"] - self.pos)
        if n:
            buf[:n] = fetch.read_span(self.index, self.pos, self.pos + n, read=hub.read)
            self.pos += n
        return n


def _take(src, size):
    data = src.read(size)
    if len(data) != size:
        raise ValueError("Truncated file")
    return data


def _chunks(src, n):
    if n < 0:
        raise ValueError("Overlapping byte ranges")
    while n:
        data = _take(src, min(CHUNK, n))
        n -= len(data)
        yield data


def _reserve(path, needed, reserve):
    if type(reserve) is not int or reserve < 0 or needed < 0:
        raise ValueError("Invalid disk budget")
    if shutil.disk_usage(path.parent).free < reserve + needed:
        raise OSError(f"Insufficient disk space for {needed} bytes plus {reserve} reserved")


def _matrix(coder, data, t, scale, expert):
    x = coder.read(data, t["type"], _shape(t))
    if t["type"] == "NVFP4":
        factor = float(np.frombuffer(scale, "<f4")[expert])
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid external scale")
        x.mul_(factor)
    return x


def _bank(plan, name, proof):
    identity = f"{name}/{plan.modes[name]}"
    if plan.expected is not None and plan.expected[identity] != proof:
        raise ValueError(f"Study bank SHA-256 mismatch for {identity}")


@contextmanager
def _source(idx, source):
    if source is None:
        with io.BufferedReader(Ranges(idx), 48 << 20) as reader:
            yield reader
    else:
        with Path(source).open("rb") as reader:
            if os.fstat(reader.fileno()).st_size != idx["bytes"]:
                raise ValueError("Wrong source size")
            yield reader


@torch.inference_mode()
def export(plan, destination, coder, *, source=None, reserve=RESERVE):
    """Publish only after checking source, complete ledger and staged output."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _reserve(destination, plan.metadata["bytes"], reserve)
    idx = plan.index
    original, packed = hashlib.sha256(), hashlib.sha256()
    ledger = study.Ledger(idx, [plan.arm])
    with _source(idx, source) as src, archive._fresh(destination) as out:
        check_at = 0

        def emit(data):
            nonlocal check_at
            if out.tell() >= check_at:
                _reserve(destination, plan.metadata["bytes"] - out.tell(), reserve)
                check_at = out.tell() + (32 << 20)
            packed.update(data)
            out.write(data)

        emit(plan.header)
        cursor, scales = 0, {}
        for name in plan.offsets:
            t = plan.tensors[name]
            for raw in _chunks(src, t["offset"] - cursor):
                original.update(raw)
                emit(raw)
            if out.tell() != plan.offsets[name]:
                raise ValueError("Shifted output tensor")
            cursor = t["offset"] + t["bytes"]
            if name not in plan.modes:
                for raw in _chunks(src, t["bytes"]):
                    original.update(raw)
                    emit(raw)
                    if name.endswith("_exps.scale"):
                        scales[name] = raw
                continue
            mode = plan.modes[name]
            count = t["shape"][-1]
            for j in range(count):
                raw = _take(src, t["bytes"] // count)
                original.update(raw)
                x = _matrix(coder, raw, t, scales.get(_scale(name)), j)
                _, frame = coder.transcode(x, abs(mode), _rotation(name, j, mode), decode=False)
                if frame.nbytes != plan.strides[name]:
                    raise ValueError("Wrong frame length")
                ledger.record(name, mode, frame)
                emit(frame)
            _bank(plan, name, [ledger.count[name, mode], ledger.digest[name, mode].hexdigest()])
        for raw in _chunks(src, idx["bytes"] - cursor):
            original.update(raw)
            emit(raw)
        if src.read(1) or original.hexdigest() != idx["sha256"]:
            raise ValueError("Original GGUF SHA-256 mismatch")
        if ledger.summary()[plan.arm]["bytes"] != out.tell():
            raise ValueError("Study size mismatch")
        out.flush()
        os.fsync(out.fileno())
        with Reader(plan, out.name, packed.hexdigest()) as reader:
            result = reader.receipt
            if result["bank_sha256"] != ledger.proofs():
                raise ValueError("Staged bank mismatch")
        _reserve(destination, 0, reserve)
    return result


class Reader:
    """Verify a full artifact before allowing addressed reads on the same handle."""

    def __init__(self, plan, path, sha256):
        self.plan, self.path, self.expected = plan, Path(path), sha256

    def __enter__(self):
        self.f = self.path.open("rb")
        try:
            self.receipt = self._verify()
            return self
        except BaseException:
            self.f.close()
            raise

    def __exit__(self, *exc):
        self.f.close()

    def _verify(self):
        plan, src = self.plan, self.f
        if os.fstat(src.fileno()).st_size != plan.metadata["bytes"]:
            raise ValueError("Unexpected package size")
        if _take(src, len(plan.header)) != plan.header:
            raise ValueError("Wrong package header")
        digest = hashlib.sha256(plan.header)
        gguf = _take(src, plan.index["data_offset"])
        if hashlib.sha256(gguf).hexdigest() != plan.index["header_sha256"]:
            raise ValueError("Wrong embedded GGUF header")
        digest.update(gguf)
        proofs = {}
        for name, stride in plan.strides.items():
            for block in _chunks(src, plan.offsets[name] - src.tell()):
                digest.update(block)
            bank = hashlib.sha256()
            n = stride * plan.tensors[name]["shape"][-1]
            for block in _chunks(src, n):
                bank.update(block)
                digest.update(block)
            proof = [n, bank.hexdigest()]
            _bank(plan, name, proof)
            proofs[f"{name}/{plan.modes[name]}"] = proof
        for block in _chunks(src, plan.metadata["bytes"] - src.tell()):
            digest.update(block)
        if not plan.modes and self.expected != plan.index["sha256"]:
            raise ValueError("Unchanged input SHA-256 mismatch")
        if digest.hexdigest() != self.expected or src.read(1):
            raise ValueError("Artifact SHA-256 mismatch")
        return {
            "format": "rq-stream-export-v1",
            "key": plan.index["key"],
            "arm": plan.arm,
            **plan.metadata,
            "artifact_sha256": self.expected,
            "source_sha256": plan.index["sha256"],
            "bank_sha256": proofs,
            "study_matched": plan.expected is not None,
            "retained": True,
        }

    def raw_chunks(self, name):
        if name not in self.plan.offsets or name in self.plan.modes:
            raise ValueError("Expected a passthrough tensor")
        self.f.seek(self.plan.offsets[name])
        yield from _chunks(self.f, self.plan.tensors[name]["bytes"])

    def expert(self, name, j, coder):
        plan = self.plan
        if name not in plan.offsets or not name.endswith("_exps.weight"):
            raise ValueError("Expected an expert bank")
        t = plan.tensors[name]
        count = t["shape"][-1]
        if type(j) is not int or not 0 <= j < count:
            raise ValueError("Invalid expert ID")
        mode = plan.modes.get(name, 0)
        n = plan.strides.get(name, t["bytes"] // count)
        self.f.seek(plan.offsets[name] + j * n)
        data = _take(self.f, n)
        if mode:
            value, _ = coder.transcode(data, abs(mode), _rotation(name, j, mode), shape=_shape(t))
        else:
            scale = b"".join(self.raw_chunks(_scale(name))) if t["type"] == "NVFP4" else None
            value = _matrix(coder, data, t, scale, j)
        if tuple(value.shape) != _shape(t) or not torch.isfinite(value).all():
            raise ValueError("Invalid decoded expert")
        return value


@contextmanager
def _codec(library):
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "scalar.dylib"
        codec.build(path)
        yield codec.Codec(path, library)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for mode in ("plan", "export", "verify", "read"):
        sub = modes.add_parser(mode)
        sub.add_argument("key", choices=tuple(study.PROTECTED))
        sub.add_argument("arm", choices=study.ARMS)
        sub.add_argument("--scores", type=Path)
        if mode in ("verify", "read"):
            sub.add_argument("artifact", type=Path)
            sub.add_argument("--sha256", required=True)
        if mode in ("export", "read"):
            sub.add_argument("destination", type=Path)
            sub.add_argument("--library", type=Path, default=codec.LIBRARY)
            sub.add_argument("--reserve-gib", type=int, default=8)
        if mode == "export":
            sub.add_argument("--source", type=Path)
        if mode == "read":
            sub.add_argument("--tensor", required=True)
            sub.add_argument("--expert", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    scores = json.loads(args.scores.read_bytes()) if args.scores else None
    plan = Plan(hub.load(args.key), args.arm, scores)
    if args.action == "plan":
        result = plan.metadata
    elif args.action == "export":
        with _codec(args.library) as coder:
            result = export(
                plan, args.destination, coder, source=args.source, reserve=args.reserve_gib << 30
            )
        result.update(codec_sha256=ev.digest(codec.SOURCE), library_sha256=ev.digest(args.library))
    else:
        with Reader(plan, args.artifact, args.sha256) as reader:
            result = reader.receipt
            if args.action == "read":
                if args.tensor not in plan.tensors:
                    raise ValueError("Unknown tensor")
                t = plan.tensors[args.tensor]
                size = t["bytes"] if args.expert is None else 4 * np.prod(_shape(t)) + 256
                with archive._fresh(args.destination) as out:
                    _reserve(args.destination, int(size), args.reserve_gib << 30)
                    if args.expert is None:
                        for block in reader.raw_chunks(args.tensor):
                            out.write(block)
                    else:
                        with _codec(args.library) as coder:
                            matrix = reader.expert(args.tensor, args.expert, coder)
                        np.save(out, matrix.numpy(), allow_pickle=False)
                    out.flush()
                    _reserve(args.destination, 0, args.reserve_gib << 30)
                    result = {"tensor": args.tensor, "expert": args.expert, "bytes": out.tell()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
