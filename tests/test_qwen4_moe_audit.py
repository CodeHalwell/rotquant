"""Header-only Qwen4 coverage, range validation and packed size arithmetic."""

import hashlib
import io
import json
import math

import pytest

from scripts import audit_qwen4_moe as audit

LAYER = "model.language_model.layers.0"
EXPERT = LAYER + ".mlp.experts.gate_up_proj"
NGRAM = LAYER + ".ple.ple_embedding.ngram_embedding.shard_0.weight"
ROUTER = LAYER + ".mlp.gate.weight"


def _blob(spec):
    raw = json.dumps(spec).encode()
    return len(raw).to_bytes(8, "little") + raw


def _header(tensors):
    specs = {}
    offset = 0
    for key, shape, dtype in tensors:
        stop = offset + math.prod(shape) * audit.SIZES[dtype]
        specs[key] = {"shape": shape, "dtype": dtype, "data_offsets": [offset, stop]}
        offset = stop
    return _blob(specs)


def test_experts_per_matrix_padding_and_router_protection():
    blob = _header(
        [
            (EXPERT, [2, 3, 129], "BF16"),
            (NGRAM, [5, 128], "BF16"),
            (ROUTER, [2, 128], "BF16"),
            ("mtp.layers.0.mlp.shared_expert_gate.weight", [1, 128], "BF16"),
            (LAYER + ".ple.ple_embedding.ngram_heads_offsets", [16], "I64"),
        ]
    )
    tensors = audit._parse(blob, "shard")
    assert tensors[EXPERT]["start"] == len(blob)
    assert tensors[NGRAM]["start"] == len(blob) + 2 * 3 * 129 * 2
    assert audit._counts(tensors.values())["parameters"] == 2 * 3 * 129 + 5 * 128 + 3 * 128
    plans = audit._bounds(tensors)
    experts = plans["routed_only"]
    assert experts["quantized_parameters"] == 2 * 3 * 129
    assert experts["modes"]["W3"]["code_bytes"] == 2 * 4 * math.ceil(3 * 129 * 3 / 32)
    assert experts["modes"]["PTQ1_0"]["code_bytes"] == 2 * 3 * 2 * 26
    all_matrices = plans["all_eligible_matrices"]
    protected = (2 + 1) * 128 * 2 + 16 * 8
    assert all_matrices["protected_bytes"] == protected
    assert all_matrices["protected_by_component"]["mtp_routers"] == 256
    assert all_matrices["scale_bytes"] == (2 * 3 * 2 + 5) * 2
    assert all_matrices["rotation_sign_bytes"] == 2 * 129 + 128
    assert all_matrices["modes"]["PTQ1_0"]["total_bytes"] == protected + 17 * 28 + 386
    assert plans["matrices_except_ngram"]["protected_bytes"] == protected + 5 * 128 * 2


def test_headers_reject_gaps_overlaps_bad_width_and_empty_tail(monkeypatch):
    valid = _header([(EXPERT, [1, 4, 8], "BF16"), (ROUTER, [1, 8], "BF16")])
    for offsets in ([62, 78], [66, 82], [64, 79]):
        obj = json.loads(valid[8:])
        obj[ROUTER]["data_offsets"] = offsets
        with pytest.raises(ValueError, match="layout"):
            audit._parse(_blob(obj), "shard")
    with pytest.raises(ValueError, match="prefix"):
        audit._parse(valid[:-1], "shard")
    with pytest.raises(ValueError, match="unaccounted"):
        audit._parse(valid, "shard", len(valid) + 81)
    monkeypatch.setattr(audit, "SHARDS", ("a", "b"))
    files = {"a.header": valid, "b.header": valid, audit.INDEX: b"{}"}
    with pytest.raises(ValueError, match="duplicate tensor"):
        audit._inventory(files, {})


@pytest.mark.parametrize(
    "status,content_range,body",
    [
        (200, "bytes 0-7/999", b""),
        (206, "bytes 1-8/999", b""),
        (206, "bytes 0-7/999", b"short"),
        (206, "bytes 0-7/999", b"too many bytes"),
        (206, "bytes 0-7/9999999", (audit.LIMIT + 1).to_bytes(8, "little")),
    ],
)
def test_ignored_or_invalid_ranges_stop_before_payload(monkeypatch, status, content_range, body):
    response = io.BytesIO(body)
    response.status = status
    response.headers = {"Content-Range": content_range}
    calls = []

    def request(req, **_):
        calls.append(req.get_header("Range"))
        return response

    monkeypatch.setattr(audit, "urlopen", request)
    with pytest.raises(ValueError):
        audit._header("shard")
    assert calls == ["bytes=0-7"]


def test_pinned_online_and_offline_match_and_reject_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "SHARDS", ("shard",))
    config = {
        "num_hidden_layers": 1,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "hidden_size": 128,
        "moe_intermediate_size": 64,
        "mtp_num_hidden_layers": 0,
        "tie_word_embeddings": False,
        "split_ngram_parts": 0,
        "ple_layer_ids": [],
    }
    blob = _header([(EXPERT, [2, 128, 128], "BF16")])
    nbytes = 2 * 128 * 128 * 2
    index = {"weight_map": {EXPERT: "shard"}, "metadata": {"total_size": nbytes}}
    files = {
        "shard.header": blob,
        "config.json": json.dumps({"text_config": config}).encode(),
        audit.INDEX: json.dumps(index).encode(),
    }
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + len(data).to_bytes(8, "little") + data)
    monkeypatch.setattr(audit, "DIGEST", digest.hexdigest())
    ranges = []

    def request(req, **_):
        assert audit.REVISION in req.full_url
        name = req.full_url.split("?")[0].split("/")[-1]
        if name == "shard":
            interval = req.get_header("Range").split("=")[1]
            ranges.append(interval)
            start, end = map(int, interval.split("-"))
            response = io.BytesIO(blob[start : end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {interval}/{len(blob) + nbytes}"}
        else:
            response = io.BytesIO(files[name])
            response.status = 200
            response.headers = {}
        return response

    monkeypatch.setattr(audit, "urlopen", request)
    result = audit.run(tmp_path, fetch=True)
    assert ranges == ["0-7", f"8-{len(blob) - 1}"]
    assert result["safetensors_bytes"] == len(blob) + nbytes
    assert result["metadata_bytes"] == sum(map(len, files.values()))
    monkeypatch.setattr(audit, "urlopen", lambda *_: pytest.fail("unexpected network call"))
    assert audit.run(tmp_path) == result
    (tmp_path / "shard.header").write_bytes(blob[:-1])
    with pytest.raises(ValueError, match="checksum"):
        audit.run(tmp_path)
