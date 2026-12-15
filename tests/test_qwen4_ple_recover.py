"""Checks for the Qwen4 n-gram identity-prior correction."""

import pytest
import torch

from scripts import qwen4_ple_recover as ple


def _direct(x, y):
    # Independently fit the full map W with a penalty on W - I.
    x, y = x.double(), y.double()
    gram = x.T @ x
    eye = torch.eye(128, dtype=torch.float64)
    reg = 0.25 * gram.diagonal().mean() * eye
    return torch.linalg.solve(gram + reg, x.T @ y + reg) - eye


@pytest.mark.parametrize("groups", [1, 16])
def test_matches_direct_identity_prior_and_inactive_heads(groups):
    gen = torch.Generator().manual_seed(31415)
    # The first boundary is the prime 10,000,019 rather than a shard boundary.
    ids = torch.cat([torch.arange(10_000_000, 10_000_061), torch.arange(150_002_747, 150_002_782)])
    x = torch.randn(len(ids), 128, generator=gen).bfloat16()
    y = x.float() + torch.randn(len(ids), 128, generator=gen) * 0.2
    inputs = ids.clone(), x.clone(), y.clone()
    maps = ple.fit(ids, x, y, groups=groups)
    assert maps.is_contiguous() and maps.device.type == "cpu" and maps.dtype == torch.float16
    assert maps.shape == (groups, 128, 128)
    expected = torch.zeros_like(maps)
    if groups == 1:
        expected[0] = _direct(x, y)
    else:
        expected[0] = _direct(x[:19], y[:19])
        expected[1] = _direct(x[19:61], y[19:61])
        expected[15] = _direct(x[61:], y[61:])
    torch.testing.assert_close(maps, expected, atol=1e-7, rtol=0.001)
    assert all(torch.equal(a, b) for a, b in zip(inputs, (ids, x, y), strict=True))
    result = ple.apply(ids, x, maps.float())
    assert (y - result).norm() < (y - x).norm()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_prime_boundaries_permutations_and_repeated_heads(device):
    # Actual Qwen4 ngram_heads_vocab_sizes, before final embedding-table padding.
    sizes = (
        torch.tensor(
            [19, 79, 103, 121, 139, 141, 169, 189, 223, 229, 247, 253, 261, 271, 303, 339],
            device=device,
        )
        + 10_000_000
    )
    ends = sizes.cumsum(0)
    ids = torch.stack((ends - sizes, ends - 1)).unsqueeze(0)
    gain = torch.arange(16, device=device, dtype=torch.float32)
    maps = torch.eye(128, device=device) * gain[:, None, None]
    rows = torch.ones(1, 2, 16, 128, dtype=torch.bfloat16, device=device)
    for order in (torch.arange(16, device=device), (torch.arange(16, device=device) * 6) % 16):
        with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
            result = ple.apply(ids[..., order], rows, maps)
        assert result.dtype == torch.float32
        assert torch.equal(result, rows.float() * (gain[order, None] + 1))
    # Padding is addressable in the physical table, after the final hash range.
    last = torch.tensor(160_003_583, device=device)
    assert torch.equal(ple.apply(last, rows[0, 0, 0], maps), torch.full_like(result[0, 0, 0], 16))


def test_arbitrary_noncontiguous_batches_and_shared_map():
    gen = torch.Generator().manual_seed(256)
    maps = torch.randn(16, 128, 128, generator=gen) * 0.01
    heads = torch.randint(16, (13, 47), generator=gen).T
    ids = (heads.T * 10_000_000 + 5_000_000).int().T
    packed = torch.randn(13, 47, 128, generator=gen).transpose(0, 1)
    expected = packed.clone()
    for h in range(16):
        expected[heads == h] += packed[heads == h] @ maps[h]
    torch.testing.assert_close(ple.apply(ids, packed, maps), expected)
    torch.testing.assert_close(ple.apply(ids, packed, maps[:1]), packed + packed @ maps[0])


def test_exact_identity_empty_and_degenerate_training():
    ids = torch.arange(4100)
    x = torch.ones(len(ids), 128)
    for rows, source, target in ((ids[:0], x[:0], x[:0]), (ids, x, x), (ids, 0 * x, x)):
        maps = ple.fit(rows, source, target)
        assert not maps.count_nonzero()
        assert torch.equal(ple.apply(rows, source, maps.float()), source)


def test_invalid_training_rows_and_lookups():
    x = torch.zeros(2, 128)
    for ids in ([1, 1], [3, 1], [-1, 2], [0, 160_003_584]):
        with pytest.raises(ValueError, match="global"):
            ple.fit(torch.tensor(ids), x, x)
    ids = torch.arange(2)
    for bad in (x[:, :127], x.half(), x * torch.nan, x[:1]):
        with pytest.raises(ValueError):
            ple.fit(ids, x, bad)
    with pytest.raises(ValueError, match="16"):
        ple.fit(ids, x, x, groups=8)
    with pytest.raises(ValueError, match="FP32"):
        ple.apply(ids, x, ple.fit(ids, x, x))
