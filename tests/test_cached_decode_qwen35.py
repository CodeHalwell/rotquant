import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from rotquant.checkpoint import load_packed_model, save_packed_checkpoint
from rotquant.ternary_train import TernaryTrainConfig, train_and_patch_ternary
from scripts.cached_decode_models import (
    DecodeTrace,
    HFDecodeModel,
    _cuda_reference_math,
    _fixed_projection,
    parity_reference,
)
from scripts.cached_decode_parity import capture_references, compare_step


@pytest.mark.parametrize('label', ['fp16', 'ternary_ptq'])
def test_worker_audits_default_hf_and_accounts_for_grouped_callbacks(tmp_path, monkeypatch, label):
    from rotquant import checkpoint
    from rotquant.ternary import TernaryLinear
    from scripts import w4_research_model
    from scripts.preflight_packed_validation import tiny_model
    from scripts.ternary_research_v2_worker import V2Worker

    torch.manual_seed(17)
    model = tiny_model(dtype=torch.float16)
    grouped = label == 'ternary_ptq'
    arithmetic = 'w2a8' if grouped else 'w2a16'
    if grouped:
        mlp = model.model.language_model.layers[0].mlp
        mlp.up_proj = TernaryLinear.from_linear(mlp.up_proj).to_quant_linear()

    def packed_load(path, *, device, dtype, fallback):
        assert path == tmp_path and not fallback
        return model

    monkeypatch.setattr(checkpoint, 'verify_checkpoint', lambda path: None)
    monkeypatch.setattr(checkpoint, 'load_packed_model', packed_load)
    monkeypatch.setattr(w4_research_model, 'load_source', lambda config: (model,))
    worker = V2Worker.__new__(V2Worker)
    worker.args = SimpleNamespace(label=label, source=tmp_path, checkpoint=tmp_path if grouped else None)
    worker.config, worker.output = {'device': 'cpu'}, tmp_path
    worker.profile = lambda: SimpleNamespace(arithmetic=arithmetic)
    worker.cache_binding = lambda: {'model': label, 'identity': 'test', 'arithmetic': arithmetic}
    cases = [{'id': 'short', 'prompt_ids': [3, 4, 5], 'teacher_ids': [128]},
             {'id': 'long', 'prompt_ids': list(range(3, 22)), 'teacher_ids': [7]}]
    worker.bound_diagnostics = lambda: {'cases': cases, 'stop_ids': [128], 'max_steps': 1}
    result = worker.cache_reference()
    assert result['passed']
    execution = json.loads((tmp_path / 'reference-execution.json').read_text())
    assert execution['binding'] == result['binding']
    if grouped:
        receipt = execution['grouped_w2a8']
        sites = ['model.language_model.layers.0.mlp.up_proj']
        assert execution['projections']['grouped_unpadded_sites'] == receipt['sites'] == sites
        assert receipt['projection_calls'][sites[0]] > 0 and receipt['fallback_cache_bytes'] == 0
        assert set(receipt['activation_rows_per_call']) >= {'1', '16', '19'}
        assert not receipt['dense_weights_retained'] and mlp.up_proj._fp_cache is None
        assert not (tmp_path / 'hf-default-drift.json').exists()
    else:
        audit = json.loads((tmp_path / 'hf-default-drift.json').read_text())
        assert audit['binding'] == result['binding']
        assert audit['summary'] == execution['hf_default_drift']
        assert [(r['id'], r['step'], r['forced_token']) for r in audit['rows']] == [
            ('short', 0, None), ('short', 1, 128), ('long', 0, None), ('long', 1, 7)]
        for row in audit['rows']:
            assert '128' in row['actual']['stop_tokens'] and '128' in row['reference']['stop_tokens']
            assert {'mean_kl', 'mean_abs_error', 'top1_agreement'} <= row['metrics'].keys()


@torch.inference_mode()
def test_fp16_scan_preserves_actual_full_chunk_and_single_token_calls(monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from rotquant import ternary_numerics
    from scripts.preflight_packed_validation import tiny_model

    torch.manual_seed(527)
    model = tiny_model(dtype=torch.float16)
    prompt = list(range(3, 32))
    forced = [9, 4, 128]
    raw = HFDecodeModel(model, 'cpu', cached=False).evaluate(prompt, reset=True)
    calls, scans = [], []

    resolve = ternary_numerics._torch_reference
    recurrent = resolve(qwen, 'torch_recurrent_gated_delta_rule')

    def record_scan(query, *args, **kwargs):
        scans.append((query.shape[1], kwargs['initial_state'] is not None))
        return recurrent(query, *args, **kwargs)

    if hasattr(qwen, 'torch_causal_conv1d_update'):
        monkeypatch.setattr(qwen, 'torch_recurrent_gated_delta_rule', record_scan)
    else:
        monkeypatch.setattr(ternary_numerics, '_torch_reference', lambda impl, name: (
            record_scan if name == 'torch_recurrent_gated_delta_rule' else resolve(impl, name)))

    def observe(module, args, kwargs):
        calls.append((kwargs['input_ids'].shape[1], kwargs['attention_mask'].shape[1],
                      kwargs['use_cache'], kwargs.get('cache', kwargs.get('past_key_values')) is not None))

    with model.register_forward_pre_hook(observe, with_kwargs=True), parity_reference(model, 'cpu'):
        def replay(mode):
            trace = DecodeTrace(HFDecodeModel(model, 'cpu', cached=mode != 'recompute'), prompt, mode)
            return [trace.logits] + [trace.advance(token) for token in forced]

        full = replay('recompute')
        cached = replay('cached')
        chunked = replay('chunked')
    assert calls == ([(n, n, False, False) for n in range(29, 33)]
                     + [(29, 29, True, False)] + [(1, n, True, True) for n in range(30, 33)]
                     + [(16, 16, True, False), (13, 29, True, True)]
                     + [(1, n, True, True) for n in range(30, 33)])
    assert scans == [(tokens, has_state) for tokens, _, _, has_state in calls]
    assert compare_step(full[0], raw, [128], 0)['passed']
    for row in (cached, chunked):
        assert all(compare_step(actual, expected, [128], step)['passed']
                   for step, (actual, expected) in enumerate(zip(row, full, strict=True)))
    np.testing.assert_array_equal(HFDecodeModel(model, 'cpu', cached=False).evaluate(prompt, reset=True), raw)


def test_fp16_projection_has_constant_reduction_shape_without_padding_model_input():
    calls = []

    def projection(x):
        calls.append(x.shape)
        return x[..., :3] + 1

    for count in (1, 13, 16, 29, 64, 65):
        x = torch.arange(count * 8, dtype=torch.float16).view(1, count, 8)
        assert torch.equal(_fixed_projection(projection)(x), x[..., :3] + 1)
    assert calls == [(1, 64, 8)] * 7


def test_cuda_projection_policy_exempts_grouped_callbacks_without_cuda_allocations():
    from rotquant.ternary import TernaryLinear
    from rotquant.ternary_w2a8 import grouped_w2a8_model
    from scripts.preflight_packed_validation import tiny_model

    model = tiny_model(dtype=torch.float16)
    mlp = model.model.language_model.layers[0].mlp
    mlp.up_proj = TernaryLinear.from_linear(mlp.up_proj).to_quant_linear()
    with grouped_w2a8_model(model) as grouped:
        original = mlp.up_proj.forward
        with parity_reference(model, 'cuda', grouped_sites=grouped['sites']) as projections:
            assert mlp.up_proj.forward is original and projections['fixed_projection_count'] > 0
            mlp.up_proj(torch.ones(1, 3, 128, dtype=torch.float16))
    assert grouped['activation_rows_per_call'] == {'3': 1}


@pytest.mark.parametrize('split', [None, False, True])
def test_cuda_reference_permits_cublas_split_k_and_restores_state(monkeypatch, split):
    # On T4, disallowing split-K on the cuBLAS backend raises before inference.
    matmul = SimpleNamespace(allow_fp16_reduced_precision_reduction=True)
    if split is not None:
        matmul.allow_fp16_reduced_precision_reduction_split_k = split
    monkeypatch.setattr(torch.backends.cuda, 'matmul', matmul)
    with _cuda_reference_math():
        requested = matmul.allow_fp16_reduced_precision_reduction
        assert requested == (False if split is None else (False, True))
    restored = matmul.allow_fp16_reduced_precision_reduction
    assert restored == (True if split is None else (True, split))


def test_reference_restores_module_and_backend_settings_on_failure():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from scripts.preflight_packed_validation import tiny_model

    def settings():
        cuda = torch.backends.cuda
        return (cuda.matmul.allow_fp16_reduced_precision_reduction,
                getattr(cuda.matmul, 'allow_fp16_reduced_precision_reduction_split_k', None),
                getattr(cuda.matmul, 'allow_fp16_accumulation', None),
                cuda.math_sdp_enabled(), cuda.flash_sdp_enabled(), cuda.mem_efficient_sdp_enabled())

    model = tiny_model(dtype=torch.float16)
    gdn = model.model.language_model.layers[0].linear_attn
    projection = gdn.in_proj_qkv
    original = (gdn.forward, projection.forward, qwen.torch_chunk_gated_delta_rule, settings())
    # Only set and restore backend controls. No CUDA allocations or operations.
    with pytest.raises(RuntimeError, match='interrupted'), parity_reference(model, 'cuda'):
        assert projection.forward != original[1]
        assert qwen.torch_chunk_gated_delta_rule is original[2]
        reduction, split, accumulation, *sdp = settings()
        assert not reduction and not accumulation and split in (None, True)
        assert sdp == [True, False, False]
        raise RuntimeError('interrupted')
    assert (gdn.forward, projection.forward, qwen.torch_chunk_gated_delta_rule, settings()) == original


@torch.inference_mode()
def test_multimodal_text_cache_after_generate_matches_fresh_single_and_chunked_decode():
    from scripts.preflight_packed_validation import tiny_model

    torch.manual_seed(738)
    model = tiny_model()
    decoder = HFDecodeModel(model, 'cpu')
    tokens = torch.arange(3, 16)[None]
    full = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits[0]

    def decode():
        rows = []
        for start, end in ((0, 5), (5, 6), (6, 12), (12, 13)):
            logits = decoder.evaluate(tokens[0, start:end].tolist(), reset=start == 0, selected=end-start)
            rows.append(torch.from_numpy(logits).reshape(end-start, -1))
        return torch.cat(rows)

    fresh = decode()
    torch.testing.assert_close(fresh, full, rtol=1e-5, atol=1e-6)
    # The multimodal wrapper retains M-RoPE deltas even for text-only generation.
    prompt = tokens[:, :4]
    model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=1, do_sample=False)
    torch.testing.assert_close(decode(), fresh, rtol=0, atol=0)


def test_real_hybrid_qwen_cache_and_chunked_history_after_ternary_reload(tmp_path):
    torch.manual_seed(731)
    torch.set_num_threads(2)
    config = Qwen3_5TextConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1, head_dim=128,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128,
        linear_value_head_dim=128, layer_types=['linear_attention', 'full_attention'],
        tie_word_embeddings=True, max_position_embeddings=256,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000000.,
                         'partial_rotary_factor': .5, 'mrope_section': [11, 11, 10]})
    model = Qwen3_5ForCausalLM(config).eval()
    train_and_patch_ternary(model, [{'input_ids': torch.arange(3, 19)[None]}],
        [{'input_ids': torch.arange(23, 39)[None]}],
        TernaryTrainConfig(steps=0, train_batches=1, validation_batches=1), device='cpu')
    save_packed_checkpoint(model, tmp_path / 'checkpoint')
    reloaded = load_packed_model(tmp_path / 'checkpoint', device='cpu', dtype=torch.float32, fallback=True)
    factory = lambda mode: HFDecodeModel(reloaded, 'cpu', cached=mode != 'recompute')
    prompt = torch.arange(3, 23)[None]
    with torch.no_grad():
        full = reloaded(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                        logits_to_keep=0, use_cache=False).logits[0]
    for selected in (1, 2, 16):
        actual = factory('recompute').evaluate(prompt[0].tolist(), reset=True, selected=selected)
        torch.testing.assert_close(torch.from_numpy(actual).reshape(selected, -1), full[-selected:],
                                   rtol=1e-5, atol=1e-6)
    report = capture_references(factory, [{'id': 'hybrid', 'prompt_ids': list(range(3, 23)),
        'teacher_ids': [7, 8, 9, 2]}], [2], tmp_path / 'parity', {'model': 'random-tiny'}, max_steps=4)
    assert report['passed']
    assert all(check['passed'] for row in report['cases'] for trajectory in row['histories'].values()
               for check in trajectory['hf_checks'])


@torch.inference_mode()
def test_gpu_reference_keeps_original_cache_dtype_and_restores_routing_on_cpu():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from scripts.preflight_packed_validation import tiny_model

    torch.manual_seed(874)
    model = tiny_model(dtype=torch.float16)
    attention = model.model.language_model.layers[1].self_attn
    original = attention.config
    prompt = list(range(3, 32))
    with parity_reference(model, 'mps') as projections:
        assert projections['fixed_projection_count'] > 0
        route = attention.config._attn_implementation
        assert route != original._attn_implementation
        cached = DecodeTrace(HFDecodeModel(model, 'cpu'), prompt, 'chunked')
        recomputed = DecodeTrace(HFDecodeModel(model, 'cpu', cached=False), prompt, 'recompute')
        for step, token in enumerate([6, 12, 42]):
            assert compare_step(cached.advance(token), recomputed.advance(token), [128], step)['passed']
        assert cached.model.cache.layers[1].keys.dtype == torch.float16
    assert route not in qwen.ALL_ATTENTION_FUNCTIONS
    assert attention.config is original


@pytest.mark.parametrize('tokens', [1, 17, 64, 65])
def test_reference_norm_keeps_head_rows_and_gates_aligned(tokens):
    from scripts.cached_decode_models import _fixed_norm

    shapes = []

    def gated(x, gate):
        shapes.append((x.shape, gate.shape))
        return x * gate

    x = torch.arange(2 * tokens * 4 * 8).reshape(2, tokens, 4, 8).transpose(1, 2)
    gate = x + 31
    result = _fixed_norm(gated, 64)(x, gate)
    torch.testing.assert_close(result, x * gate)
    assert shapes and all(a == b == (64, 8) for a, b in shapes)


@pytest.mark.parametrize('rows,columns,mask_kind', [
    (21, 21, 'implicit'), (1, 37, 'implicit'), (12, 33, 'bool'), (8, 72, 'additive'), (67, 67, 'implicit'),
])
def test_bounded_attention_matches_explicit_causal_gqa(rows, columns, mask_kind):
    from scripts.cached_decode_models import _reference_attention

    torch.manual_seed(rows + columns)
    module = SimpleNamespace(is_causal=True, num_key_value_groups=2)
    q = torch.randn(1, 4, rows, 8, dtype=torch.float16)
    k, v = torch.randn(2, 1, 2, columns, 8, dtype=torch.float16)
    keep = torch.ones(1, 1, rows, columns, dtype=torch.bool).tril(diagonal=columns-rows)
    if mask_kind != 'implicit':
        keep[..., 0] = False
    mask = None if mask_kind == 'implicit' else keep
    if mask_kind == 'additive':
        mask = torch.zeros_like(keep, dtype=torch.float16).masked_fill(~keep, -torch.inf)
    actual, _ = _reference_attention(module, q, k, v, mask, scaling=0.3)
    scores = (q.float() @ k.float().repeat_interleave(2, dim=1).transpose(-1, -2)) * 0.3
    expected = scores.masked_fill(~keep, -torch.inf).softmax(-1) @ v.float().repeat_interleave(2, dim=1)
    torch.testing.assert_close(actual, expected.transpose(1, 2).half(), atol=0.001, rtol=0)
    assert k.shape[-2] == v.shape[-2] == columns
    if 1 < rows < columns:
        with pytest.raises(ValueError, match="prefix mask"):
            _reference_attention(module, q, k, v, None, scaling=0.3)


def test_gdn_scan_norm_handles_noncontiguous_recurrence_groups_and_partial_tiles():
    from rotquant.ternary_numerics import _scan_norm

    torch.manual_seed(114)
    x = torch.randn(2, 35, 16, 128).transpose(1, 2)
    expected = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
    actual = _scan_norm(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.cat([_scan_norm(z) for z in x.split(16, dim=2)], dim=2), actual)
    with pytest.raises(ValueError, match='final dimension'):
        _scan_norm(x, dim=1)
