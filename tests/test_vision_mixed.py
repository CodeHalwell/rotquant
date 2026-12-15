"""Exact byte allocation, mixed-width restoration and evidence isolation."""

from __future__ import annotations

import itertools
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rotquant.vision_mixed import WIDTHS, allocate, pack_mixed_vision, unpack_mixed_vision
from rotquant.vision_packing import pack_vision, unpack_vision

SITES = [f"model.visual.blocks.{i}.attn.proj.weight" for i in range(4)]
DENSE = "model.visual.patch_embed.proj.bias"


def test_byte_allocation_matches_exhaustive_search():
    scores = {
        f"m{i}": {b: ((b - 4) * unit, penalty / (b - 3) ** 2) for b in WIDTHS}
        for i, (unit, penalty) in enumerate([(1, 3), (3, 20), (4, 4), (9, 1)])
    }
    for budget in (0, 1, 8, 25, 68):
        plan, size, loss = allocate(scores, budget)
        assert size == sum(row[plan[k]][0] for k, row in scores.items()) <= budget
        brute = min(
            sum(e for _, e in arm)
            for arm in itertools.product(*(s.values() for s in scores.values()))
            if sum(extra for extra, _ in arm) <= budget
        )
        assert loss == pytest.approx(brute)
    with pytest.raises(ValueError, match="invalid"):
        allocate({"m": {4: (0, float("nan"))}}, 10)
    with pytest.raises(ValueError, match="fits"):
        allocate({"m": {6: (8, 1.0)}}, 7)


@pytest.fixture
def donors(tmp_path):
    source = tmp_path / "source"
    generator = torch.Generator().manual_seed(91)
    tensors = {name: torch.randn(8, 128, generator=generator).half() for name in SITES}
    tensors[DENSE] = torch.arange(16).half()
    save_file(tensors, source, metadata={"origin": "tiny"})
    paths = {b: tmp_path / f"vision-{b}" for b in WIDTHS}
    for b, path in paths.items():
        pack_vision(source, path, bits=b)
    return paths, dict(zip(SITES, WIDTHS))


def test_mixed_reconstruction_matches_each_donor(donors, tmp_path):
    sources, plan = donors
    mixed, full = tmp_path / "mixed", tmp_path / "full"
    pack_mixed_vision(sources, plan, mixed)
    unpack_mixed_vision(mixed, full)
    restored = load_file(full)
    assert set(restored) == set(SITES) | {DENSE}
    with safe_open(full, framework="pt") as file:
        assert file.metadata() == {"origin": "tiny"}
    for name, bits in plan.items():
        donor = tmp_path / f"uniform-{bits}"
        unpack_vision(sources[bits], donor, expected_bits=bits)
        dense = load_file(donor)
        assert torch.equal(restored[name], dense[name])
        assert torch.equal(restored[DENSE], dense[DENSE])
    with pytest.raises(FileExistsError):
        pack_mixed_vision(sources, plan, mixed)
    with pytest.raises(FileExistsError):
        unpack_mixed_vision(mixed, full)


def test_corruption_and_incompatible_donors_are_rejected(donors, tmp_path):
    sources, plan = donors
    mixed, bad = tmp_path / "mixed", tmp_path / "bad"
    pack_mixed_vision(sources, plan, mixed)
    with safe_open(mixed, framework="pt") as src:
        metadata = src.metadata()
    weights = load_file(mixed)
    metadata["widths"] = json.dumps(dict(plan, **{SITES[0]: 3}))
    save_file(weights, bad, metadata=metadata)
    with pytest.raises(ValueError, match="allocation"):
        unpack_mixed_vision(bad, tmp_path / "result")
    with safe_open(sources[5], framework="pt") as src:
        metadata = src.metadata()
    changed = load_file(sources[5])
    changed[DENSE] = changed[DENSE] + 1
    sources[5] = tmp_path / "bad5"
    save_file(changed, sources[5], metadata=metadata)
    with pytest.raises(ValueError, match="retained"):
        pack_mixed_vision(sources, plan, tmp_path / "different")
