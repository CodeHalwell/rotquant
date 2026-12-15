"""Selection and sparse override checks on compact PLE examples."""

import json

import pytest
import torch

from scripts import qwen4_ple_hot as hot


def _fit_data():
    ids = torch.tensor([2, 4, 7, 9, 11, 15, 18])
    teacher = torch.arange(7).bfloat16()[:, None].expand(-1, 128)
    packed = teacher.float() + torch.tensor([3, 5, 1, 8, 2, 2, 0.5])[:, None]
    counts = torch.tensor([1, 1, 2, 0, 2, 2, 3])
    return ids, packed, teacher, counts


@pytest.mark.parametrize(
    ("limit", "selected"),
    [(0, []), (1, [18]), (2, [11, 18]), (5, [4, 7, 11, 15, 18]), (20, [2, 4, 7, 11, 15, 18])],
)
def test_count_first_then_absolute_error_then_smaller_id(limit, selected):
    ids, packed, teacher, counts = _fit_data()
    result = hot.fit(ids, packed, teacher, counts, limit=limit)
    assert result["ids"].tolist() == selected
    assert result["ids"].dtype == torch.long and result["weights"].dtype == torch.bfloat16
    assert all(t.is_contiguous() and t.device.type == "cpu" for t in result.values())
    assert torch.equal(result["weights"], teacher[torch.searchsorted(ids, result["ids"])])


def test_bad_fit_inputs_rejected():
    ids, packed, teacher, counts = _fit_data()
    with pytest.raises(ValueError, match="limit"):
        hot.fit(ids, packed, teacher, counts, limit=-1)
    with pytest.raises(ValueError, match="sorted unique"):
        hot.fit(ids.flip(0), packed, teacher, counts)
    with pytest.raises(ValueError, match="nonnegative"):
        hot.fit(ids, packed, teacher, -counts)
    with pytest.raises(ValueError, match="BF16"):
        hot.fit(ids, packed, teacher.float(), counts)
    with pytest.raises(ValueError, match="128"):
        hot.fit(ids, packed[:, :-1], teacher, counts)
    packed[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        hot.fit(ids, packed, teacher, counts)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_sparse_lookup_preserves_order_duplicates_misses_and_shapes(device):
    fitted = hot.fit(*_fit_data(), limit=3)
    table = {key: value.to(device) for key, value in fitted.items()}
    matrix = torch.tensor([[[-1, 15, 19], [11, 15, 18]], [[12, 14, 1], [16, 9, 7]]], device=device)
    for ids in (matrix.transpose(1, 2), matrix[0, 0, 1], matrix[:0]):
        decoded = torch.full((*ids.shape, 128), -1.25, device=device)
        expected = decoded.clone()
        for key, value in zip(table["ids"], table["weights"], strict=True):
            expected = torch.where((ids == key)[..., None], value.float(), expected)
        out = hot.apply(ids, decoded, table)
        assert torch.equal(out, expected) and out.dtype == torch.float32
        assert (decoded == -1.25).all()
        assert torch.equal(hot.apply(ids, decoded, {k: v[:0] for k, v in table.items()}), decoded)


def test_hash_counts_match_official_lookup_including_repeated_ngrams_and_eos(tmp_path):
    qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    config = {
        "vocab_size": 47,
        "hidden_size": 16,
        "ple_layer_ids": [2],
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 97,
        "eos_token_id": 1,
    }
    cfg = hot.context._config(config, 1)
    with torch.random.fork_rng(devices=[]):
        layer = qwen.Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, 1, 0)
    # Use non-default hash multipliers to confirm the actual checkpoint is loaded.
    layer.layer_multipliers.fill_(17)
    inventory = {}
    for i, (key, value) in enumerate(layer.named_buffers()):
        spec = {
            "shard": str(i),
            "start": 0,
            "stop": value.nbytes,
            "dtype": "I64",
            "shape": list(value.shape),
        }
        file = hot.prep._file(tmp_path, spec)
        file.write_bytes(value.numpy().tobytes())
        spec["sha256"] = hot.prep._sha256(file)
        inventory[hot.prep.PREFIX + "1.ple.ple_embedding." + key] = spec
    source = {
        "config": config,
        "inventory": inventory,
        "revision": hot.prep.REVISION,
        "audit_sha256": hot.prep.DIGEST,
    }
    (tmp_path / "sources.json").write_text(json.dumps(source))
    observed = []
    training = [{"ids": [6, 8, 1, 6, 8]}, {"ids": [6, 8, 6, 8], "split": "calibration"}]
    with layer.ngram_embedding.register_forward_pre_hook(
        lambda _, args: observed.append(args[0].flatten())
    ):
        for doc in training:
            layer(torch.tensor([doc["ids"]]), cache=None)
    ids = torch.arange(layer.ngram_embedding.num_embeddings)
    counts = hot.frequencies(tmp_path, training, ids)
    assert torch.equal(counts, torch.bincount(torch.cat(observed), minlength=len(ids)))
    assert counts.dtype == torch.long and counts.max() >= 3
    assert counts.sum() == layer.ngram_heads * 9
    assert torch.equal(hot.frequencies(tmp_path, training, ids[::3]), counts[::3])
    with pytest.raises(ValueError, match="calibration"):
        hot.frequencies(tmp_path, [{"ids": [6], "split": "test"}], ids)
