"""Compose retained, already fitted GPTQ matrices at a full-model byte budget.

Run with python -m scripts.run_qwen35_mixed. The source matrices are never
requantised. A matrix and its exact stored FWHT signs travel together.
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import uuid
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rotquant.checkpoint import (
    MANIFEST_NAME,
    _quantized_weight_spec,
    _read_quantized_weight,
    verify_checkpoint,
)
from rotquant.dynamic import _repair_exact_byte_selection
from rotquant.format import validate_checkpoint_manifest
from scripts.export_rotquant_gguf_v2 import validate_recipe
from scripts.native_hashing import digest

TARGET = 2_750_000_000
ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / 'research/results/raw/qwen35_4b_allocator_v4_8ba3b751bb82/model_trials'
SCORES_HASH = 'd6e543e24d0045c8d458b4a3fb735296fc9dbc6901cd543c6bba8fb41edd3fe4'
REVISION = '3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636'
# Fixed overhead includes the W6 vocabulary, GGUF directory, GDN maps,
# rotation signs and every unquantised text tensor from the W4 control.
BASE_GGUF = 2_322_640_960
BASE_AUX = 667_061_152
AUX_HASH = '97d8113bdc1bc62f3440a315416ed423e420b08db5dd8eb8ba4b51da462ada63'


def read(path):
    return Path(path).read_text(encoding='utf-8')


def checkpoint_paths(root):
    study = root / 'ternary_research_v1'
    models = root / 'qwen35_allocator_v4/8ba3b751bb82/artifacts/allocator-v4'
    return {
        'w4': study / '085fef0e9fc22a7f-s0/stages/prepare-w4_v6/attempt-001/checkpoint',
        'w5': study / 'fdebcb3d309c34fb-s0/stages/prepare-w5_v6/attempt-001/checkpoint',
        'bits': models / 'bits_only_pareto/seed-0',
        'random': models / 'format_random_exact/seed-0',
    }


@dataclass(frozen=True)
class Choice:
    donor: str
    bits: int
    delta: int
    score: float


def byte_delta(spec, bits):
    """Exact change vs W4 for aligned RQ3 scalar g128 with identical scales."""
    n = spec['out_features'] * spec['in_features']
    if n % 256 or bits not in (3, 4, 5):
        raise ValueError('expected an aligned W3, W4 or W5 matrix')
    # Codebook and code stream are part of the same 32-byte-aligned tensor.
    return n * (bits - 4) // 8 + 4 * ((1 << bits) - 16)


def eligible(spec):
    q = spec['qweight']
    bits = q['packed']['bits']
    return (bits in (3, 4, 5) and q['group_size'] == 128
            and q['scale_bits_main'] == 8 and q['scale_quant_group_size'] == 256
            and spec['rotation'] == {'kind': 'fwht', 'dim': spec['in_features'], 'block': 128}
            and not spec['has_bias'] and not spec.get('aliases') and not spec.get('lora_rank')
            and not spec.get('activation_bits') and not q.get('residual_packed') and not q.get('sketch'))


def options(manifests, local_weight, *, allow_five=True):
    path, = TRIALS.glob('*38138eec09f5_s0.json')
    if digest(path) != SCORES_HASH or not math.isfinite(local_weight) or local_weight < 0:
        raise ValueError('invalid sensitivity table or weight')
    trial = json.loads(read(path))
    if trial['config']['model_revision'] != REVISION or trial['config']['seed'] != 0:
        raise ValueError('sensitivity data must match the retained source')
    costs = {(c['name'], c['format_id']): c for c in trial['metrics']['dynamic_quantization']['candidate_table']}
    base = manifests['w4']
    validate_recipe(base)
    if base['tied_vocabulary']['config']['bits'] != 6:
        raise ValueError('W6 vocabulary required')
    dims = {m['name']: (m['out_features'], m['in_features']) for m in base['quantized_modules']}
    if len(dims) != 200 or sum(r * c for r, c in dims.values()) != 3_565_158_400:
        raise ValueError('unexpected Qwen3.5-4B topology')
    choices = {name: [] for name in dims}
    for donor, manifest in manifests.items():
        if (manifest['base_model_revision'] != REVISION or manifest['base_model'] != 'unsloth/Qwen3.5-4B'
                or manifest['torch_dtype'] != 'float16'
                or manifest['files_sha256']['config.json'] != base['files_sha256']['config.json']):
            raise ValueError('incompatible checkpoint')
        for m in manifest['quantized_modules']:
            name, q = m['name'], m['qweight']
            bits = q['packed']['bits']
            if dims[name] != (m['out_features'], m['in_features']):
                raise ValueError('mismatched projection shape')
            if donor in ('bits', 'random') and bits != 3:
                continue
            if not eligible(m) or (bits == 5 and not allow_five):
                continue
            book = q['codebook']['name']
            if book not in ('gaussian', 'calibrated_w3'):
                continue
            fmt = f"{book.split('_')[0]}_w{bits}_g128"
            row = costs[name, fmt]
            cost = row['normalized_global_kl'] + local_weight * row['normalized_local']
            choices[name].append(Choice(donor, bits, byte_delta(m, bits), cost))
    if not all(any(c.donor == 'w4' and c.bits == 4 for c in entries) for entries in choices.values()):
        raise ValueError('incomplete W4 baseline')
    return choices


def allocate(choices, *, fixed, target):
    chosen, stats = _repair_exact_byte_selection(
        choices, size_attr='delta', fixed_bytes=fixed, lower=0, upper=target)
    if chosen is None:
        raise ValueError(f'no usable allocation under {target} bytes: {stats}')
    size = fixed + sum(c.delta for c in chosen.values())
    return {'sources': {k: c.donor for k, c in chosen.items()},
            'counts': dict(Counter(c.bits for c in chosen.values())),
            'estimated_bytes': size, 'proxy': math.fsum(c.score for c in chosen.values()),
            'solver_status': stats['status']}


class Bank(ExitStack):
    """Open read-only safetensors files, indexed by module name, never tensor ordinal."""

    def __init__(self, paths, *, expected=None):
        super().__init__()
        self.paths = paths
        self.manifests = {
            k: verify_checkpoint(p, expected_manifest_sha256=expected[k] if expected is not None else None)
            for k, p in paths.items()
        }
        self.specs = {k: {s['name']: s for s in m['quantized_modules']} for k, m in self.manifests.items()}
        self.handles = {}
        try:
            for donor, path in paths.items():
                for field in ('model_state', 'packed_state'):
                    file = path / self.manifests[donor][field]
                    self.handles[donor, field] = self.enter_context(safe_open(file, framework='pt'))
        except BaseException:
            self.close()
            raise

    def dense(self, name):
        return self.handles['w4', 'model_state'].get_tensor(name)

    def matrix(self, donor, name):
        spec = self.specs[donor][name]
        if not eligible(spec):
            raise ValueError(f'unsupported matrix {name}')
        weight = _read_quantized_weight(self.handles[donor, 'packed_state'], spec['qweight'])
        signs = self.handles[donor, 'model_state'].get_tensor(name + '.act_rotation.signs')
        if (signs.shape != (weight.in_features,) or signs.dtype != torch.int8
                or not torch.all((signs == 1) | (signs == -1))):
            raise ValueError(f'invalid signs for {name}')
        return weight, signs

    def vocabulary(self):
        packed = self.handles['w4', 'packed_state']
        for spec in self.manifests['w4']['tied_vocabulary']['chunks']:
            yield _read_quantized_weight(packed, spec)


def assemble(bank, selection, destination):
    """Write a new standard v3 checkpoint, retaining one shared W6 embedding/head."""
    base = bank.paths['w4']
    manifest = copy.deepcopy(bank.manifests['w4'])
    state, packed = manifest['model_state'], manifest['packed_state']
    dense = {name: bank.dense(name) for name in sorted(bank.handles['w4', 'model_state'].keys())}
    if set(selection) != bank.specs['w4'].keys():
        raise ValueError('allocation does not cover exactly the W4 backbone')
    tensors = {}
    modules = manifest['quantized_modules']
    if len({m['rotation_id'] for m in modules}) != len(modules):
        raise ValueError('independent rotation state required for each selected matrix')
    for i, item in enumerate(modules):
        name = item['name']
        weight, signs = bank.matrix(selection[name], name)
        dense[name + '.act_rotation.signs'] = signs
        item['qweight'] = _quantized_weight_spec(i, weight, tensors)
    # The original vocabulary includes a shared codebook key. Copy each stored
    # tensor once, independently of any layer codebook aliases in the donors.
    for chunk in manifest['tied_vocabulary']['chunks']:
        for key in (chunk['packed']['tensor'], chunk['scales'], chunk['codebook']['centroids']):
            if key not in tensors:
                tensors[key] = bank.handles['w4', 'packed_state'].get_tensor(key)
    manifest['deployment'] = {'protocol': 'rotquant-mixed-2750-v1', 'sources': selection,
                              'parents': {k: digest(p / MANIFEST_NAME) for k, p in bank.paths.items()}}
    manifest['generation_id'] = uuid.uuid4().hex
    destination.mkdir(parents=True, exist_ok=False)
    for key in manifest['files_sha256']:
        if key not in (state, packed):
            shutil.copyfile(base / key, destination / key)
    save_file(dense, destination / state, metadata={'format': 'pt', 'rotquant_format': '3'})
    save_file(tensors, destination / packed, metadata={'format': 'pt', 'rotquant_format': '3'})
    manifest['files_sha256'] = {k: digest(destination / k) for k in manifest['files_sha256']}
    validate_checkpoint_manifest(manifest)
    validate_recipe(manifest)
    (destination / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + '\n')
    return verify_checkpoint(destination)



def neighbours(parent, candidates, limit=3):
    """Trade precision at equal byte cost across same-sized matrices.

    Try disjoint small groups of the cheapest trades under the sensitivity
    proxy. Only an improvement on frozen selection text can replace a parent.
    """
    selected = parent['sources']
    by_name = {name: {x.donor: x for x in choices} for name, choices in candidates.items()}
    trades = []
    for left, donor in selected.items():
        x = by_name[left][donor]
        for y in candidates[left]:
            if y.bits <= x.bits:
                continue
            for right, other in selected.items():
                z = by_name[right][other]
                if z.bits != y.bits:
                    continue
                for t in candidates[right]:
                    if t.bits == x.bits and t.delta - z.delta == x.delta - y.delta:
                        trades.append((y.score+t.score-x.score-z.score, left, right, y.donor, t.donor))
    used, pairs = set(), []
    for cost, left, right, higher, lower in sorted(trades):
        if left not in used and right not in used:
            pairs.append((cost, left, right, higher, lower))
            used.update([left, right])
    for start in range(0, min(len(pairs), limit*2), 2):
        child = copy.deepcopy(parent)
        child['parent_solver_status'] = child.pop('solver_status')
        for cost, left, right, higher, lower in pairs[start:start+2]:
            child['sources'].update({left: higher, right: lower})
            child['proxy'] += cost
        yield child
