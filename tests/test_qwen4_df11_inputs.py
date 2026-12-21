"""The bootstrap needs only pinned headers and synthetic records in CI."""

import json
from types import SimpleNamespace

import pytest

from scripts import qwen4_df11_inputs as inputs


def test_original_pins_are_digest_only():
    data = inputs.PINS.read_bytes()
    pins = json.loads(data)
    assert set(pins) == {"revision", "inventory_sha256", "rows"}
    assert pins["revision"] == inputs.headers.REVISION
    assert set(pins["rows"]) == {"embedding_rows", "ple_rows", "sha256"}
    assert len(pins["inventory_sha256"]) == 1102
    assert (
        inputs.prep._sha(data) == "32ca6697cf64e7fea4b786a9db381112e0e8557e4490539c473587fb34c39f03"
    )


@pytest.fixture
def sample(tmp_path, monkeypatch):
    docs = [
        {"row": i, "ids": [i] * 128, "split": "calibration" if i < 8 else "test"} for i in range(16)
    ]
    records = tmp_path / "records.json"
    records.write_text(json.dumps(docs))
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"{}")
    monkeypatch.setattr(inputs.full, "TOKENIZER", inputs.prep._sha(tokenizer.read_bytes()))
    pins = {
        "revision": inputs.headers.REVISION,
        "rows": {"embedding_rows": 1, "ple_rows": 2, "sha256": "0" * 64},
        "inventory_sha256": {"tensor": "1" * 64},
    }
    pins_path = tmp_path / "pins.json"
    pins_path.write_text(json.dumps(pins))
    monkeypatch.setattr(inputs, "PINS", pins_path)
    spec = {"shape": [1], "dtype": "BF16"}
    calls = []

    def sources(folder, fetch):
        calls.append(("headers", fetch))
        if not fetch:
            assert folder == tmp_path / "audit"
        return {"config.json": b'{"text_config":{"example":true}}'}, {}

    def get(url):
        calls.append(url)
        return tokenizer.read_bytes()

    monkeypatch.setattr(inputs.headers, "_sources", sources)
    monkeypatch.setattr(inputs.headers, "_inventory", lambda *_: ({"tensor": spec}, None))
    monkeypatch.setattr(inputs.full, "select", lambda inv: inv)
    monkeypatch.setattr(inputs.full, "_get", get)
    metadata = {
        "revision": inputs.headers.REVISION,
        "audit_sha256": inputs.headers.DIGEST,
        "layers": 40,
        "config": {"example": True},
        "records": docs,
        "source_data": inputs.prep.DATA,
        "tokenizer": inputs.full.TOKENIZER,
        "inventory": {"tensor": dict(spec, sha256="1" * 64)},
        "rows": pins["rows"],
    }
    expected = json.dumps(metadata, sort_keys=True).encode()
    monkeypatch.setattr(inputs, "SOURCE", inputs.prep._sha(expected))
    return SimpleNamespace(
        records=records,
        output=tmp_path / "out",
        tokenizer=tokenizer,
        expected=expected,
        audit=tmp_path / "audit",
        calls=calls,
        pins=pins,
        pins_path=pins_path,
    )


@pytest.mark.parametrize("offline", [True, False])
def test_replay_exact_bytes(sample, offline):
    kwargs = {"audit": sample.audit, "tokenizer": sample.tokenizer} if offline else {}
    result = inputs.build(sample.records, sample.output, **kwargs)
    expected_calls = [("headers", not offline)]
    if not offline:
        expected_calls.append(f"{inputs.headers.BASE}/tokenizer-compat/tokenizer.json")
    assert sample.calls == expected_calls
    assert result["source_sha256"] == inputs.SOURCE
    assert {p.name for p in sample.output.iterdir()} == {"sources.json", "tokenizer.json"}
    assert (sample.output / "sources.json").read_bytes() == sample.expected
    assert (sample.output / "tokenizer.json").read_bytes() == sample.tokenizer.read_bytes()
    with pytest.raises(FileExistsError):
        inputs.build(sample.records, sample.output)
    assert sample.calls == expected_calls


@pytest.mark.parametrize("change", ["records", "tokenizer", "revision", "tensor", "hash"])
def test_refuse_changed_inputs_without_publishing(sample, change):
    if change == "records":
        docs = json.loads(sample.records.read_bytes())
        docs[0]["ids"][0] += 1
        sample.records.write_text(json.dumps(docs))
    elif change == "tokenizer":
        sample.tokenizer.write_bytes(b"unverified")
    elif change == "revision":
        sample.pins["revision"] = "unverified"
    elif change == "tensor":
        sample.pins["inventory_sha256"].clear()
    else:
        sample.pins["inventory_sha256"]["tensor"] = "2" * 64
    sample.pins_path.write_text(json.dumps(sample.pins))
    with pytest.raises(ValueError, match="sources.json|revision|cover"):
        inputs.build(sample.records, sample.output, audit=sample.audit, tokenizer=sample.tokenizer)
    assert not sample.output.exists()
