import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.native_gpu_workflow import artifacts
from scripts.ternary_inference import InferenceProfile
from scripts.ternary_research_v2_worker import V2Worker


class NativeFixture:
    vocab = 9
    supports_no_logits = True
    supports_compact_greedy = True

    def __init__(self, compact_drift=False):
        self.history, self.requests = [], []
        self.compact_drift = compact_drift

    def evaluate(self, ids, reset=False, selected=1):
        if reset:
            self.history = []
        self.history.extend(map(int, ids))
        self.requests.append(selected)
        result = np.zeros(self.vocab, dtype=np.float32)
        result[sum(self.history) % self.vocab] = 1
        return np.empty((0, self.vocab)) if selected == 0 else result

    def greedy(self, ids, reset=False):
        result = self.evaluate(ids, reset=reset)
        value = int(result.argmax())
        return (value + 1) % self.vocab if self.compact_drift and not reset and len(ids) == 1 else value


def worker():
    result = V2Worker.__new__(V2Worker)
    profile = InferenceProfile(graph_prefill=True, compact_greedy=True)
    result.profile = lambda: profile
    return result


def test_graph_prefill_and_compact_greedy_validate_every_forced_cached_step():
    result = worker()
    raw = NativeFixture()
    case = {'id': 'chat', 'prompt_ids': list(range(40))}
    receipt = result.capability_trace(raw, result.profile().wrap(raw), case, 'teacher', [4, 8, 2])
    assert receipt['passed'] and len(receipt['rows']) == 3
    assert receipt['post_continuation']['step'] == 3
    assert 0 in raw.requests
    broken = NativeFixture(compact_drift=True)
    failed = result.capability_trace(broken, result.profile().wrap(broken), case, 'candidate', [4, 8])
    assert not failed['passed'] and failed['first_failed_step'] == 1
    assert failed['rows'][0]['compact_token_identical']
    assert not failed['rows'][1]['compact_token_identical']
    stopped = result.capability_trace(broken, result.profile().wrap(broken), case, 'candidate', [4])
    assert stopped['passed'] and not stopped['post_continuation']['compact_token_identical']


def test_native_checks_binding_against_current_source_and_diagnostics(tmp_path):
    result = worker()
    diagnostic = tmp_path / 'diagnostics.json'
    cases = [{'id': 'chat', 'prompt_ids': [2], 'teacher_ids': [3]}]
    diagnostic.write_text(json.dumps({'cases': cases, 'stop_ids': [3], 'max_steps': 4}))
    shard = tmp_path / 'model.safetensors'
    shard.write_bytes(b'weights')
    result.args = SimpleNamespace(identity='run', source=tmp_path, checkpoint=None,
                                  diagnostics=diagnostic, label='fp16')
    record = {'binding': result.cache_binding(), 'source_cases': cases, 'stop_ids': [3], 'max_steps': 4}
    assert result.expected_binding(record) == record['binding']
    for key, value in [('stop_ids', [2]), ('max_steps', 5), ('source_cases', []),
                       ('binding', {**record['binding'], 'identity': 'old'})]:
        with pytest.raises(ValueError, match='active weights'):
            result.expected_binding({**record, key: value})
    shard.write_bytes(b'other weights')
    with pytest.raises(ValueError, match='active weights'):
        result.expected_binding(record)


def test_cache_binding_uses_actual_rotquant_checkpoint_manifest(tmp_path):
    result = worker()
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    manifest = checkpoint / 'rotquant_config.json'
    manifest.write_text('{}')
    diagnostic = tmp_path / 'diagnostics.json'
    diagnostic.write_text('{}')
    result.args = SimpleNamespace(identity='source', checkpoint=checkpoint, diagnostics=diagnostic, label='ternary')
    binding = result.cache_binding()
    assert binding['checkpoint'] == artifacts([manifest])


@pytest.mark.parametrize('dispatched', [True, False])
def test_native_publishes_combined_parity_only_after_dispatch(tmp_path, monkeypatch, dispatched):
    from scripts.cached_decode_parity import capture_references
    from scripts.rq3_test_runtime import NativeTests
    from scripts.ternary_research_v2_worker import DispatchReceipt

    result = worker()
    result.output = tmp_path / 'native'
    diagnostic = tmp_path / 'diagnostics.json'
    cases = [{'id': 'chat', 'prompt_ids': [2], 'teacher_ids': [2, 4]}]
    diagnostic.write_text(json.dumps({'cases': cases, 'stop_ids': [4], 'max_steps': 2}))
    for name in ('model.gguf', 'runtime.so', 'rotquant_config.json'):
        (tmp_path / name).write_bytes(b'fixture')
    result.args = SimpleNamespace(identity='run', source=tmp_path, checkpoint=tmp_path,
                                  diagnostics=diagnostic, label='w4_v6_recovered', native=tmp_path,
                                  references=tmp_path / 'hf' / 'references.json', library=tmp_path / 'runtime.so')
    capture_references(lambda mode: NativeFixture(), cases, [4], tmp_path / 'hf', result.cache_binding(), 2)
    monkeypatch.setenv('ROTQUANT_REQUIRE_GPU', '0')
    monkeypatch.setenv('ROTQUANT_RQ3_KERNEL', 'reference')
    monkeypatch.setattr(NativeTests, '__init__', lambda *args: None)
    monkeypatch.setattr(NativeTests, 'model', lambda *args: nullcontext(NativeFixture()))
    monkeypatch.setattr(DispatchReceipt, '__init__', lambda *args: None)
    counters = {'w4_s8': {'reference': int(dispatched)}, 'w6': {'reference': 1}}
    monkeypatch.setattr(DispatchReceipt, 'snapshot', lambda *args, **kwargs: counters)
    parity = result.output / 'parity.json'
    if not dispatched:
        with pytest.raises(RuntimeError, match='did not execute'):
            result.cache_native()
        assert (result.output / 'logit-parity.json').is_file()
        assert not parity.exists()
        return
    receipt = result.cache_native()
    assert receipt['parity_artifacts'] == artifacts([parity])
    assert receipt['native_artifacts'] == artifacts([tmp_path / 'model.gguf'])
    saved = json.loads(parity.read_text())
    assert saved['passed'] and saved['dispatch'] == counters
    assert len(saved['capability_checks']) == 1 and saved['rows'][0]['also_covers_candidate']


def test_bonsai_partial_measurement_context_keeps_prism_backend(monkeypatch, tmp_path):
    from scripts.w4_research_worker import Worker
    result = worker()
    result.args = SimpleNamespace(phase='bonsai', identity='source', label=None, profile='reference')
    result.output, result.data = tmp_path, {'fingerprint': 'frozen-inputs'}
    monkeypatch.setattr(Worker, 'native_results', lambda *args: {'measured': True})
    assert result.native_results(None, None, None, None) == {'measured': True}
    context = json.loads((tmp_path / 'measurement-context.json').read_text())
    assert context['label'] == 'bonsai2_4b' and context['profile'] == 'prism'
    assert context['backend'] == 'CUDA0/Prism/chunk16'
