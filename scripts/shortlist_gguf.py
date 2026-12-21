"""Bounded, revision-pinned GGUF reader for the four transfer studies."""

import argparse
import hashlib
import http.client
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GGUF_PACKAGE = ROOT / "third_party/llama.cpp/gguf-py"
OUT = ROOT / "research/results/shortlist_gguf_2026_12_17"
SOURCE = OUT.parent / "rotquant_shortlist_2026_12_17.json"
PIN = "dcfd6305e7025c7dc8b3a06a3f3ba0a62da0f889737d7e838d9aa95fc4e62b53"
KEYS = ("bolt", "lfm", "inkling", "flint")
LIMIT = 64 << 20
INDEX_SHA256 = {
    "glimmer15.json": "f0d3cbbc3124d9e0a87919c0ad163520b9a5e5c281669adacdbc135118993b7a",
    "bolt.json": "2b3f3252718382fa924e965c71f81125998b3c75bd79a1a71b9ce688d965a8c9",
    "bolt-control.json": "4c86623fa52d2b7b688f6890b51bd8994017eff17a0fa1b94c59a5107e14ddac",
    "lfm.json": "e3950b17caf8c7a5c9dd1e5ee9c63e456de209f47d537a371568032b058bdcca",
    "lfm-control.json": "d5200ae9366d7b856cac56c97926e7502ee815e8d61a1d0a8b2d8e44e9a6b986",
    "inkling.json": "99bfb127ccb690c73d65ec2354710237b497d670362b8090cb72eb458bb5e373",
    "inkling-control.json": "84b5400771dc221e9b8631e3d08eb3c4eac4a82fcc851fb80a341b418e0d2ea8",
    "flint.json": "01d839651830db4f47ec9a0f123a6aa59db4ee8fa531cadde3bb6ee7b3475808",
    "flint-control.json": "5251bbb4b7e29d54aa27be39e70a2ca7558cb30ac5b2ba6c8749e09ed5c68613",
}


def gguf():
    package = GGUF_PACKAGE
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    import gguf

    if not Path(gguf.__file__).resolve().is_relative_to(package.resolve()):
        raise RuntimeError("Expected the repository gguf library")
    return gguf


def spec(key, control=False):
    if key == "glimmer15" and not control:
        raw = (ROOT / "recipes/muse-glimmer-1.5-30b-ud-q4.json").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "a88f2f6f44b48e3f1c2eaaf19c4117cf6bb44b6bb2ea82bcae5e5dc326d67290"
        ):
            raise ValueError("Changed Muse Glimmer recipe")
        return json.loads(raw)
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Unexpected shortlist")
    row = json.loads(raw)["models"][KEYS.index(key)]
    tier = row["control_tier" if control else "tier"]
    f = row["files"][tier]
    return {
        "key": key,
        "control": control,
        "gguf": row["gguf"],
        "revision": row["gguf_revision"],
        "file": f["name"],
        "tier": tier,
        "sha256": f["sha256"],
        "bytes": f["bytes"],
    }


def _check(index):
    if any(index[k] != v for k, v in spec(index["key"], index["control"]).items()):
        raise ValueError("Unexpected model identity")


def read(index, offset, size):
    _check(index)
    if (
        type(size) is not int
        or type(offset) is not int
        or not 0 < size <= LIMIT
        or not 0 <= offset <= index["bytes"] - size
    ):
        raise ValueError("Invalid byte range")
    interval = f"{offset}-{offset + size - 1}"
    url = f"https://huggingface.co/{index['gguf']}/resolve/{index['revision']}/{index['file']}"
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={interval}", "Accept-Encoding": "identity"}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=70) as r:
                if (
                    r.status != 206
                    or r.headers.get("Content-Range") != f"bytes {interval}/{index['bytes']}"
                    or r.headers.get("Content-Encoding", "identity") != "identity"
                ):
                    raise ValueError("Server did not return the requested range")
                raw = r.read(size + 1)
                if len(raw) != size:
                    raise OSError("Truncated range")
                return raw
        except (OSError, http.client.IncompleteRead) as exc:
            if attempt == 3 or (
                isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429
            ):
                raise
            time.sleep(2**attempt)


class More(Exception):
    pass


class Directory:
    """Read only GGUF v3 layout. Skip tokenizer arrays without allocating string objects."""

    def __init__(self, raw):
        self.raw = raw
        self.pos = 0
        self.descriptors = {}

    def take(self, n):
        start = self.pos
        if not 0 <= n <= LIMIT or start + n > LIMIT:
            raise ValueError("Oversize directory")
        if start + n > len(self.raw):
            raise More
        self.pos += n
        return start

    def number(self, fmt):
        return struct.unpack_from("<" + fmt, self.raw, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        length = self.number("Q")
        start = self.take(length)
        return self.raw[start : self.pos].decode("utf8")

    def field(self, kind):
        types = "BbHhIif?  Qqd"
        if kind == 8:
            return self.string()
        if kind == 9:
            t = self.number("I")
            n = self.number("Q")
            if n > LIMIT or t > 12 or t == 9:
                raise ValueError("Unsupported array")
            if t == 8:
                for _ in range(n):
                    self.take(self.number("Q"))
            else:
                self.take(n * struct.calcsize("<" + types[t]))
            return None
        if kind > 12:
            raise ValueError("Unknown metadata type")
        return self.number(types[kind])

    def parse(self, source):
        lib = gguf()
        if self.number("I") != lib.GGUF_MAGIC or self.number("I") != 3:
            raise ValueError("Expected GGUF v3")
        count = self.number("Q")
        fields = self.number("Q")
        if not 0 < count <= 1000000 or not 0 < fields <= 100000:
            raise ValueError("Invalid GGUF counts")
        metadata = {}
        for _ in range(fields):
            key = self.string()
            if key in metadata:
                raise ValueError("Repeated metadata")
            metadata[key] = self.field(self.number("I"))
        arch = metadata["general.architecture"]
        align = metadata.get("general.alignment", 32)
        if type(align) is not int or not 1 <= align <= 4096 or align & (align - 1):
            raise ValueError("Bad alignment")
        tensors = {}
        for _ in range(count):
            descriptor_start = self.pos
            name = self.string()
            nd = self.number("I")
            if not 1 <= nd <= 4 or name in tensors:
                raise ValueError("Invalid tensor")
            shape = [self.number("Q") for _ in range(nd)]
            kind = lib.GGMLQuantizationType(self.number("I"))
            block, size = lib.GGML_QUANT_SIZES[kind]
            offset = self.number("Q")
            self.descriptors[name] = (descriptor_start, self.pos)
            if not all(shape) or shape[0] % block or offset % align:
                raise ValueError(f"Incorrect layout for {name}")
            tensors[name] = {
                "shape": shape,
                "type": kind.name,
                "offset": offset,
                "bytes": math.prod(shape) // block * size,
            }
        self.take(-self.pos % align)
        for t in tensors.values():
            t["offset"] += self.pos
        result = dict(
            **source,
            architecture=arch,
            data_offset=self.pos,
            alignment=align,
            header_sha256=hashlib.sha256(self.raw[: self.pos]).hexdigest(),
            metadata={
                k: v
                for k, v in metadata.items()
                if k.startswith(arch + ".") and isinstance(v, (int, float))
            },
            tensors=tensors,
        )
        validate(result)
        return result


def validate(index):
    lib = gguf()
    end = index["data_offset"]
    if not index["tensors"] or not 0 < end <= LIMIT:
        raise ValueError("Invalid directory")
    for t in sorted(index["tensors"].values(), key=lambda t: t["offset"]):
        start = t["offset"]
        shape = t["shape"]
        block, size = lib.GGML_QUANT_SIZES[lib.GGMLQuantizationType[t["type"]]]
        if (
            not shape
            or not all(type(d) is int and d > 0 for d in shape)
            or shape[0] % block
            or math.prod(shape) // block * size != t["bytes"]
            or start < end
            or start % index["alignment"]
            or start + t["bytes"] > index["bytes"]
        ):
            raise ValueError("Invalid or overlapping tensor")
        end = start + t["bytes"]


def path(key, control=False):
    if key == "glimmer15" and not control:
        return OUT.parent / "glimmer_2026_12_19/glimmer15.json"
    if key not in KEYS:
        raise ValueError("Unknown key")
    return OUT / (key + ("-control" if control else "") + ".json")


def load(key, control=False):
    filename = path(key, control)
    raw = filename.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256[filename.name]:
        raise ValueError("Changed GGUF index")
    data = json.loads(raw)
    if (data["key"], data["control"]) != (key, control):
        raise ValueError("Swapped index")
    _check(data)
    validate(data)
    return data


def fetch(key, control=False):
    source = spec(key, control)
    raw = b""
    for power in range(22, 27):
        raw += read(source, len(raw), (1 << power) - len(raw))
        try:
            data = Directory(raw).parse(source)
        except More:
            continue
        dest = path(key, control)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
        return data
    raise ValueError("No directory in the first 64 MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=KEYS)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    idx = fetch(args.name, args.control)
    print(args.name, idx["architecture"], idx["data_offset"], len(idx["tensors"]))
