"""Reproduce the seed-0, 2.75 GB mixed-precision experiment on retained checkpoints."""
from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers import Qwen3_5TextConfig

from rotquant.auxiliary import compress_auxiliary, publish_payload, restore_auxiliary
from rotquant.vision_packing import pack_vision_w8
from scripts.export_rotquant_gguf_v2 import export_checkpoint
from scripts.qwen35_mixed_budget import (
    AUX_HASH,
    BASE_AUX,
    BASE_GGUF,
    REVISION,
    ROOT,
    SCORES_HASH,
    TARGET,
    Bank,
    allocate,
    assemble,
    checkpoint_paths,
    digest,
    neighbours,
    options,
    read,
)
from scripts.qwen35_mixed_eval import evaluate

DATA = 'ternary_research_v1/fdebcb3d309c34fb-s0/stages/freeze/attempt-001/data.json'
DATA_HASH = 'c65a8d626c12b28dfac9116976effdc4e37b9b01ca64288690acd99e21751f2d'
SOURCE_HASH = '93346cc555c1aa4bed5e69c48a0a02f99656371da108c98f191ba2788a558784'
PARENTS = {
    'w4': '33e1280495556dc2917e2567c4219c1d682a76654a347b8a3f7fba5268898136',
    'w5': '17566fb5018c5c457c8680bd703c48a14aa022bb5185b23ad9e7f2f1d03a7378',
    'bits': 'e39e5094a542c79f3b17f26fd3b50340886599b218f762cdf980b46dfd21823d',
    'random': 'ab0a6243763f55e21b4e9e61422aab2bc75a81853b65bb6e87610d6a0d9931d2',
}
# The selected sidecar must be remeasured when packaging the export.
GROUPS = {
    'native34': ('auxiliary.safetensors', BASE_AUX, False),
    'lossless34': ('auxiliary.rqa', 453_600_548, False),
    'lossless345': ('auxiliary.rqa', 453_600_548, True),
    'w8mixed': ('vision-w8.safetensors', 343_165_704, True),
}


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def first_round(bank):
    plans = {}
    for group, (_, size, five) in GROUPS.items():
        for index, weight in enumerate([0.25, 0., 1.]):
            plan = allocate(options(bank.manifests, weight, allow_five=five),
                            fixed=BASE_GGUF + size, target=TARGET)
            if any(p['group'] == group and p['sources'] == plan['sources'] for p in plans.values()):
                continue
            plans[f'{group}_{index}'] = dict(plan, group=group, local_weight=weight)
    return plans


def winners(plans, scores):
    if set(scores) != set(plans):
        raise ValueError('selection coverage mismatch')
    reference = next(iter(scores.values()))['selection']
    for record in scores.values():
        row = record['selection']
        if (set(record) != {'selection'} or not math.isfinite(row['nll'])
                or row['source_rows'] != reference['source_rows'] or row['tokens'] != reference['tokens']):
            raise ValueError('only matched selection data may choose a plan')
    return {group: min((k for k, p in plans.items() if p['group'] == group),
                       key=lambda k: (scores[k]['selection']['nll'], plans[k]['estimated_bytes'], k))
            for group in GROUPS}


def screen(config, docs, bank, output, device):
    def measure(arms):
        return evaluate(config, {'selection': docs['selection']}, device=device, bank=bank,
                        recipes={k: p['sources'] for k, p in arms.items()})

    plans = first_round(bank)
    write(output/'plans.json', plans)
    scores = {}
    for group in GROUPS:
        records = measure({k: v for k, v in plans.items() if v['group'] == group})
        write(output/(group+'.json'), records)
        scores.update(records)
    children = {}
    for group, parent in winners(plans, scores).items():
        if group == 'native34':
            continue
        plan = plans[parent]
        pool = options(bank.manifests, plan['local_weight'], allow_five=GROUPS[group][2])
        for n, candidate in enumerate(neighbours(plan, pool, limit=2)):
            children[f'{parent}_step{n}'] = dict(candidate, parent=parent)
    write(output/'children.json', children)
    refined = measure(children) if children else {}
    write(output/'refined.json', refined)
    return lock(plans | children, scores | refined, output)


def lock(plans, scores, output):
    picked = winners(plans, scores)
    result = {'plans': plans, 'scores': scores, 'winners': picked}
    write(output/'selection-lock.json', result)
    return result


def package(path, plan):
    """Count every stored weight file, including the auxiliary payload."""
    native = path/'native'
    payload = path/'payload'
    payload.mkdir()
    name, expected, _ = GROUPS[plan['group']]
    sidecar = native/'auxiliary.safetensors'
    if digest(sidecar) != AUX_HASH:
        raise ValueError('different vision source')
    if name == sidecar.name:
        publish_payload(sidecar, payload/name)
    elif name == 'auxiliary.rqa':
        compress_auxiliary(sidecar, payload/name)
        if restore_auxiliary(payload/name, path/'verified.safetensors') != AUX_HASH:
            raise ValueError('changed auxiliary content after round trip')
        (path/'verified.safetensors').unlink()
    else:
        pack_vision_w8(sidecar, payload/name)
    publish_payload(native/'model.gguf', payload/'model.gguf')
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in sorted(payload.iterdir())}
    total = sum(f['bytes'] for f in files.values())
    if files[name]['bytes'] != expected or total != plan['estimated_bytes'] or total > TARGET:
        raise ValueError(f'export does not match the allocation: {total} bytes')
    audit = json.loads(read(native/'export.json'))
    if files['model.gguf'] != audit['artifact_files']['model.gguf']:
        raise ValueError('GGUF integrity check failed')
    receipt = {'files': files, 'bytes': total, 'unpacked_bytes': files['model.gguf']['bytes']+BASE_AUX,
               'vision_lossless': name != 'vision-w8.safetensors'}
    write(path/'package.json', receipt)
    return receipt


def compare(scores, baseline):
    deltas = {}
    for part in ('test', 'long_test'):
        actual, original = scores[part], baseline[part]
        if (actual['tokens'] != original['tokens'] or actual['source_rows'] != original['source_rows']
                or not actual['source_rows'] or actual['tokens'] <= 0):
            raise ValueError('held-out documents must match')
        for record in (actual, original):
            if not math.isfinite(record['ppl']) or record['ppl'] < 1:
                raise ValueError('invalid perplexity')
        deltas[part] = 100 * (actual['ppl']/original['ppl'] - 1)
    return {'ppl_increase_percent': deltas,
            'both_below_two_percent': all(scores[k]['ppl'] < 1.02 * baseline[k]['ppl'] for k in deltas)}


def confirm(config, docs, bank, source, locked, output, device):
    parts = {k: docs[k] for k in ('test', 'long_test')}
    with safe_open(source, framework='pt') as handle:
        scores = evaluate(config, parts, device=device, source=handle)
    write(output/'held-fp16.json', scores)
    recipes = {'w4': dict.fromkeys(bank.specs['w4'], 'w4')}
    recipes.update({k: locked['plans'][k]['sources'] for k in locked['winners'].values()})
    keys = list(recipes)
    for i in range(0, len(keys), 2):
        if device == 'mps':
            torch.mps.empty_cache()
        arms = {k: recipes[k] for k in keys[i:i+2]}
        result = evaluate(config, parts, device=device, bank=bank, recipes=arms)
        write(output/f'held-{i}.json', result)
        scores.update(result)
    write(output/'held.json', scores)
    return scores


def report(locked, scores, packages, device):
    records = {}
    for name in locked['winners'].values():
        plan = locked['plans'][name]
        delta = compare(scores[name], scores['fp16'])
        records[name] = {**delta, 'counts': plan['counts'], 'payload': packages[name],
                         'meets_text_and_storage_target': (delta['both_below_two_percent']
                                                           and packages[name]['bytes'] <= TARGET)}
    trials = {k: {**{key: val for key, val in p.items() if key != 'sources'},
                  'selection_ppl': locked['scores'][k]['selection']['ppl']}
              for k, p in locked['plans'].items()}
    return {'protocol': 'qwen35-4b-mixed-2750-v1', 'revision': REVISION, 'seed': 0,
            'scope': 'Rotated FP16 evaluation of packed weights. Text only. Serialized weight payloads.',
            'target_bytes': TARGET, 'relative_ppl_limit_exclusive': 0.02,
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': device, 'platform': platform.machine(), 'manifests': PARENTS,
            'data_sha256': DATA_HASH, 'source_sha256': SOURCE_HASH, 'sensitivity_sha256': SCORES_HASH,
            'selection': trials, 'winners': records,
            'w4_control': {'bytes': BASE_GGUF + BASE_AUX, **compare(scores['w4'], scores['fp16'])},
            'scores': scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='retained research directory')
    parser.add_argument('--source', type=Path, help='optional local copy of verified FP16 model.safetensors')
    parser.add_argument('--output', type=Path, required=True, help='new directory')
    parser.add_argument('--llama-cpp', type=Path, default=ROOT/'third_party/llama.cpp')
    parser.add_argument('--device', choices=['mps', 'cuda', 'cpu'], required=True)
    args = parser.parse_args()
    data = args.root/DATA
    source = args.source or data.parents[2]/'teacher/attempt-001/source/model.safetensors'
    if digest(data) != DATA_HASH or digest(source) != SOURCE_HASH:
        raise ValueError('frozen data or FP16 source mismatch')
    args.output.mkdir(parents=True, exist_ok=False)
    docs = json.loads(read(data))['documents']
    torch.set_num_threads(4)
    with Bank(checkpoint_paths(args.root), expected=PARENTS) as bank:
        config = Qwen3_5TextConfig(**json.loads(read(bank.paths['w4']/'config.json'))['text_config'])
        config._attn_implementation = 'sdpa'
        locked = screen(config, docs, bank, args.output, args.device)
        scores = confirm(config, docs, bank, source, locked, args.output, args.device)
        packages = {}
        for name in locked['winners'].values():
            plan = locked['plans'][name]
            path = args.output/name
            assemble(bank, plan['sources'], path/'checkpoint')
            export_checkpoint(path/'checkpoint', path/'native', args.llama_cpp.resolve())
            packages[name] = package(path, plan)
    write(args.output/'report.json', report(locked, scores, packages, args.device))


if __name__ == '__main__':
    main()
