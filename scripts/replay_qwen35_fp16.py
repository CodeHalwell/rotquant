"""Replay the exact T4 seed-0 prompt histories locally without creating a v2 study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen3_5ForConditionalGeneration

from scripts.cached_decode_models import REFERENCE_POLICY, HFDecodeModel, parity_reference
from scripts.cached_decode_parity import audit_default_hf, capture_references, verify_references
from scripts.native_gpu_workflow import write_json
from scripts.native_hashing import digest
from scripts.run_qwen35_mixed import SOURCE_HASH

CASE_HASH = 'f184ecc7bc60fe0feb7409f9b70bdfb20fee8835a3e25ff0bcd7c3a05a9eb9b7'
CONFIG_HASH = 'b8c38ffec79fa59bf77b1f7083f7d4f7ef0a7d692efdff6a3eae1801ad247411'


@torch.inference_mode()
def replay(source, diagnostics, device, output):
    if (digest(diagnostics) != CASE_HASH or digest(source/'config.json') != CONFIG_HASH
            or digest(source/'model.safetensors') != SOURCE_HASH):
        raise ValueError('expected the frozen 4B model and seed-0 T4 case file')
    data = json.loads(diagnostics.read_text())
    output.mkdir(parents=True, exist_ok=False)
    binding = {'policy': REFERENCE_POLICY, 'device': device,
               'fp16_sha256': SOURCE_HASH, 't4_case_file_sha256': CASE_HASH}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(source), dtype=torch.float16, use_safetensors=True, local_files_only=True,
        attn_implementation='sdpa', device_map=device,
    ).eval()
    audit = audit_default_hf(model, device, data, binding)
    write_json(output/'hf-default-drift.json', audit)
    with parity_reference(model, device):
        result = capture_references(
            lambda mode: HFDecodeModel(model, device, cached=mode != 'recompute'),
            data['cases'], data['stop_ids'], output, binding, max_steps=data['max_steps'])
    checks = [check for case in result['cases'] for history in case['histories'].values()
              if 'reused_from' not in history for check in history['hf_checks']]
    rows = [row for check in checks for row in check['rows']]
    summary = {'binding': binding, 'passed': result['passed'], 'decisions': len(rows),
               'failures': sum(not row['passed'] for row in rows),
               'worst_mae': max(row['metrics']['mean_abs_error'] for row in rows),
               'post_continuation_outside_threshold': sum(not x['post_continuation']['passed'] for x in checks),
               'default_hf_drift': audit['summary']}
    write_json(output/'summary.json', summary)
    verify_references(result, binding)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))
