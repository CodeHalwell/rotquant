"""Ternary vocabulary ownership, bounded execution and resumable packing."""

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rotquant import trit_vocab
from rotquant.trit_vocab import TritEmbedding, TritHead, install_vocab, pack_vocabulary
from rotquant.trits import TritLinear


class TinyVocabulary(nn.Module):
    def __init__(self, tied=True):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.tokens = nn.Embedding(13, 144, padding_idx=0)
        self.project = nn.Linear(144, 13, bias=False)
        if tied:
            self.project.weight = self.decoder.tokens.weight

    def get_input_embeddings(self):
        return self.decoder.tokens

    def get_output_embeddings(self):
        return self.project


@pytest.mark.parametrize("tied", [False, True])
def test_bounded_rows_order_and_owner_storage(monkeypatch, tied):
    torch.manual_seed(11)
    monkeypatch.setattr(trit_vocab, "_ROWS", 5)
    model = TinyVocabulary(tied).eval()
    source = copy.deepcopy(model)
    original_rng = torch.get_rng_state()
    stats = pack_vocabulary(model, block=1024, seed=31, cache_dir=None)
    assert torch.equal(original_rng, torch.get_rng_state())
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    assert isinstance(embedding, TritEmbedding) and isinstance(head, TritHead)
    assert not embedding.training and not head.training
    assert (embedding.owner is head.owner) == tied
    assert stats["mode"] == "ptq1_0" and stats["tied"] == tied
    assert stats["packed_bytes"] == (13 * 2 * 28 + 144) * (1 if tied else 2)
    assert stats["packed_bytes"] == sum(t.nbytes for t in model.buffers())
    assert not list(model.parameters())
    assert all(t.dtype in (torch.uint8, torch.int8) for t in model.state_dict().values())
    assert torch.equal(head.owner.blocks, TritLinear.from_linear(source.project, seed=31).blocks)
    dense = embedding.owner.act_rotation.inverse_activation(embedding.owner.dequantize())
    dense_head = head.owner.act_rotation.inverse_activation(head.owner.dequantize())
    visited = []
    decode = trit_vocab._decode

    def bounded(blocks, width):
        visited.append(len(blocks))
        assert len(blocks) <= 5
        return decode(blocks, width)

    monkeypatch.setattr(trit_vocab, "_decode", bounded)
    for ids in [
        torch.tensor(7),
        torch.empty((1, 0), dtype=torch.long),
        torch.tensor([[12, 3, 3], [1, 0, 11]], dtype=torch.int32).T,
    ]:
        visited.clear()
        torch.testing.assert_close(embedding(ids), dense[ids.long()])
        assert sum(visited) == ids.numel()
    for token in (-1, 13):
        with pytest.raises(IndexError):
            embedding(torch.tensor([token]))
    with pytest.raises(TypeError):
        embedding(torch.tensor([1.0]))
    visited.clear()
    hidden = torch.randn(2, 3, 144)
    torch.testing.assert_close(head(hidden), F.linear(hidden, dense_head), rtol=2e-5, atol=2e-5)
    assert visited == [5, 5, 3]
    names = install_vocab(source, embedding.owner, head.owner)
    assert names == {"embedding": "decoder.tokens", "head": "project"}
    assert source.project.owner is head.owner
    model.bfloat16()
    assert embedding(torch.tensor([5])).dtype == torch.bfloat16
    assert head(hidden.bfloat16()).dtype == torch.bfloat16
    assert embedding.owner.blocks.dtype == torch.uint8
    assert head.owner.act_rotation.signs.dtype == torch.int8


def test_cache_resume_checks_identity_and_block_bytes(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    torch.manual_seed(12)
    monkeypatch.setattr(trit_vocab, "_ROWS", 5)
    source = TinyVocabulary(False)
    model = copy.deepcopy(source)
    options = {"cache_dir": tmp_path, "block": 128, "seed": 42}

    def budget():
        if len(list(tmp_path.glob("*.safetensors"))) >= 3:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        pack_vocabulary(model, **options, check_budget=budget)
    assert isinstance(model.decoder.tokens, nn.Embedding) and isinstance(model.project, nn.Linear)
    assert len(list(tmp_path.glob("*.safetensors"))) == 3
    stats = pack_vocabulary(model, **options)
    assert len(list(tmp_path.glob("*.safetensors"))) == 6
    different = copy.deepcopy(source)
    with torch.no_grad():
        different.project.weight[0, 0] += 1
    assert pack_vocabulary(different, **options)["fingerprint"] != stats["fingerprint"]
    assert len(list(tmp_path.glob("*.safetensors"))) == 7
    monkeypatch.setattr(
        TritLinear, "from_linear", lambda *a, **k: pytest.fail("repacked cached tile")
    )
    restored = copy.deepcopy(source)
    assert pack_vocabulary(restored, **options) == stats
    assert torch.equal(restored.project.owner.blocks, model.project.owner.blocks)
    # Corrupt a tile that belongs to the original input embedding.
    tile = next(
        path
        for path in tmp_path.glob("*.safetensors")
        if model.decoder.tokens.owner.blocks[:5].numpy().tobytes() in path.read_bytes()
    )
    data = bytearray(tile.read_bytes())
    data[-1] ^= 1
    tile.write_bytes(data)
    with pytest.raises(ValueError, match="checksum"):
        pack_vocabulary(source, **options)
    assert isinstance(source.project, nn.Linear)


def test_install_checks_tying_and_rejects_dense_screening_owners():
    model = TinyVocabulary()
    owner = TritLinear.from_linear(model.project)
    with pytest.raises(ValueError, match="tying"):
        install_vocab(model, owner, copy.deepcopy(owner))
    with pytest.raises(ValueError, match="incompatible"):
        install_vocab(model, owner.enable_fallback(), owner)
    assert model.decoder.tokens.weight is model.project.weight


@pytest.mark.parametrize(
    "failure", ["bias", "max_norm", "module_alias", "parameter_alias", "nonfinite"]
)
def test_unsafe_vocabularies_do_not_partially_install(failure):
    model = TinyVocabulary(False)
    if failure == "bias":
        model.project.bias = nn.Parameter(torch.ones(13))
    elif failure == "max_norm":
        model.decoder.tokens.max_norm = 1
    elif failure == "module_alias":
        model.extra = model.project
    elif failure == "parameter_alias":
        model.extra = model.project.weight
    else:
        with torch.no_grad():
            model.project.weight[-1, -1] = float("nan")
    with pytest.raises(ValueError):
        pack_vocabulary(model, block=16, seed=0, cache_dir=None)
    assert isinstance(model.decoder.tokens, nn.Embedding) and isinstance(model.project, nn.Linear)
