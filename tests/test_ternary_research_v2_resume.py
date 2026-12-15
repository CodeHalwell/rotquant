import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.cached_decode_models import REFERENCE_POLICY
from scripts.native_gpu_workflow import artifacts, fingerprint, write_json
from scripts.ternary_inference import InferenceProfile
from scripts.ternary_research_plan import LABELS
from scripts.ternary_research_v2_resume import hydrate, measurement_context, preserve_partial
from scripts.ternary_research_v2_study import V2Study


def study(tmp_path):
    result = V2Study.__new__(V2Study)
    result.root, result.identity = tmp_path, 'exact-source-config-runtime'
    result.config = {'v2': {'inference_profiles': {'reference': {}}}}
    result.config_path = tmp_path / 'config.json'
    result.args = SimpleNamespace(historical_root=tmp_path.parent / 'historical')
    result.workflow = SimpleNamespace(state={'attempts': []})
    result.data = {'fingerprint': 'frozen', 'data_path': str(tmp_path / 'data.json')}
    result.teacher, result.bonsai_export = None, {}
    result.historical_rows, result.historical_receipt = [], None
    result.prepared, result.exported, result.measured, result.failures = {}, {}, {}, {}
    result.gates, result.native_parity, result.references = {}, {}, {}
    result.reloaded = {}
    result.diagnostics = None
    return result


def passed_worker(result, name, value):
    directory = result.root / 'stages' / name / 'attempt-001'
    write_json(directory / 'report.json', value)
    row = {'name': name, 'directory': str(directory), 'status': 'passed',
           'value': {**value, 'report_path': str(directory / 'report.json')},
           'artifacts': artifacts([directory / 'report.json'])}
    result.workflow.state['attempts'].append(row)
    return row


def test_resume_hydrates_prepared_exported_and_completed_profile_metrics_before_setup_failure(tmp_path):
    result = study(tmp_path)
    passed_worker(result, 'prepare-ternary_global_qat', {'checkpoint': '/saved/checkpoint', 'artifact_bytes': 200})
    passed_worker(result, 'export-ternary_global_qat', {'native': '/saved/native', 'artifact_bytes': 150})
    passed_worker(result, 'measure-ternary_global_qat@decode4',
                  {'status': 'complete', 'quality': {'test': {'summary': {'ppl': 18.2}}}})
    hydrate(result)
    assert result.prepared['ternary_global_qat']['artifact_bytes'] == 200
    assert result.exported['ternary_global_qat']['artifact_bytes'] == 150
    assert result.measured['ternary_global_qat@decode4']['quality']['test']['summary']['ppl'] == 18.2
    result.failures['build-runtime'] = 'new runtime unavailable'
    row = result.fresh_row('ternary_global_qat', 'decode4')
    assert row['quality']['test']['summary']['ppl'] == 18.2
    assert row['native_payload_bytes'] == 150


def test_resume_refuses_changed_receipts_or_reports(tmp_path):
    result = study(tmp_path)
    row = passed_worker(result, 'measure-ternary_global_qat@reference', {'status': 'complete'})
    Path(row['directory'], 'report.json').write_text('{"changed": true}')
    hydrate(result)
    assert result.measured == {}


@pytest.mark.parametrize('damage', [None, 'signature', 'report'])
def test_resume_requires_reload_for_the_current_preparation(tmp_path, damage):
    result = study(tmp_path)
    options = {'checkpoint': '/saved/checkpoint', 'probes': '/saved/probes.npz'}
    passed_worker(result, 'prepare-ternary_global_qat', options)
    row = passed_worker(result, 'reload-ternary_global_qat', {'parity': [{'passed': True}]})
    request = result.worker_options(**options)
    if damage == 'signature':
        request['checkpoint'] = '/older/checkpoint'
    if damage == 'report':
        Path(row['directory'], 'report.json').unlink()
    row['signature'] = fingerprint({k: str(v) for k, v in request.items()})
    hydrate(result)
    assert ('ternary_global_qat' in result.reloaded) == (damage is None)


def cache_receipts(result, label, profile, runtime):
    lane = InferenceProfile.from_mapping(result.config['v2']['inference_profiles'][profile])
    source = 'source/model.safetensors'
    if label != 'fp16':
        checkpoint = f'{label}/checkpoint'
        result.prepared[label] = {'checkpoint': checkpoint, 'identity': result.identity, 'chat_data': 'chat'}
        result.reloaded[label] = checkpoint
        source = checkpoint + '/rotquant_config.json'
    result.exported[label] = {'native': f'{label}/native'}
    refs = {'passed': True, 'references': f'{label}-references.json',
            'binding': {'identity': result.identity, 'model': label, 'arithmetic': lane.arithmetic,
                        'reference_policy': REFERENCE_POLICY,
                        'diagnostics_fingerprint': result.diagnostics['fingerprint'],
                        'checkpoint': {source: {}}, 'diagnostics': {result.diagnostics['diagnostics']: {}}}}
    parity = f'{label}-{profile}-parity.json'
    native = {'passed': True, 'references': refs['references'], 'runtime_files': runtime,
              'reference_policy': REFERENCE_POLICY,
              'diagnostics_fingerprint': result.diagnostics['fingerprint'],
              'parity': parity, 'parity_artifacts': {parity: {'sha256': 'new'}},
              'inference': lane.identity(), 'native_artifacts': {f'{label}/native/model.gguf': {}}}
    return refs, native


@pytest.mark.parametrize('damage', [
    None, 'preflight-reference', 'freeze-cached-chat-diagnostics', 'cache-reference-fp16',
    'different-reference', 'different-runtime', 'different-policy', 'different-diagnostics',
])
def test_parity_resume_requires_verified_dependencies(tmp_path, damage):
    result = study(tmp_path)
    result.args.stage = 'parity'
    result.historical_rows = [{'label': label} for label in LABELS]
    result.teacher = {'source': 'source'}
    diagnostics = str(tmp_path / 'diagnostics.json')
    runtime = {'libggml-cuda.so': 'verified-digest'}
    result.diagnostics = {'diagnostics': diagnostics, 'fingerprint': 'frozen'}
    passed_worker(result, 'freeze-cached-chat-diagnostics', result.diagnostics)
    passed_worker(result, 'preflight-reference', {'passed': True, 'runtime_files': runtime})
    for label in LABELS:
        if label == 'bonsai2_4b':
            continue
        references, native = cache_receipts(result, label, 'reference', runtime)
        passed_worker(result, f'cache-reference-{label}', references)
        if label == 'fp16' and damage == 'different-reference':
            native['references'] = str(tmp_path / 'old-reference.json')
        if label == 'fp16' and damage == 'different-runtime':
            native['runtime_files'] = {'libggml-cuda.so': 'old-digest'}
        if label == 'fp16' and damage == 'different-policy':
            references['binding']['reference_policy'] = native['reference_policy'] = 'old'
        if label == 'fp16' and damage == 'different-diagnostics':
            native['diagnostics_fingerprint'] = 'old'
        passed_worker(result, f'cache-native-{label}@reference', native)
    result.diagnostics = None
    if damage and not damage.startswith('different-'):
        row = next(row for row in result.workflow.state['attempts'] if row['name'] == damage)
        Path(row['directory'], 'report.json').unlink()

    hydrate(result)
    assert result.requested_complete() == (damage is None)


def partial_files(result, key):
    directory = result.root / 'stages' / ('measure-' + key) / 'attempt-001'
    label, profile = key.split('@')
    write_json(directory / 'measurement-context.json', measurement_context(result, label, profile))
    write_json(directory / 'test' / 'quality.json', {'rows': [{'id': 'q'}], 'summary': {'ppl': 17.5}})
    row = {'name': 'measure-' + key, 'directory': str(directory), 'status': 'interrupted', 'error': 'cap'}
    result.workflow.state['attempts'].append(row)
    return directory, row


def test_partial_measurement_is_bound_hashed_and_reconstructed_after_process_loss(tmp_path):
    result = study(tmp_path)
    key = 'ternary_global_qat@decode4'
    directory, row = partial_files(result, key)
    hydrate(result)
    assert row['partial']['artifacts']
    assert result.measured[key]['quality']['test']['summary']['ppl'] == 17.5
    assert result.measured[key]['status'] == 'failed'
    assert result.row_error('ternary_global_qat', 'decode4') == 'cap'
    assert result.row_error('ternary_global_qat', 'reference') is None
    assert result.fresh_row('ternary_global_qat', 'decode4')['status'] == 'failed'
    assert not (directory / 'speed.json').exists()


def test_partial_wrong_backend_does_not_turn_into_valid_measurement(tmp_path):
    result = study(tmp_path)
    directory, row = partial_files(result, 'bonsai2_4b@prism')
    path = directory / 'measurement-context.json'
    value = json.loads(path.read_text())
    value['backend'] = 'CUDA0/reference/chunk16'
    write_json(path, value)
    preserve_partial(result, directory, 'bonsai2_4b@prism', RuntimeError('failed'), row=row)
    assert 'partial' not in row and not result.measured


@pytest.mark.parametrize('path,value', [
    (('cached_parity', 'max_steps'), True),
    (('chat', 'max_new_tokens'), 9999),
    (('chat', 'context_lengths'), [512.0, 1024, 2048]),
    (('global', 'temperature'), 0),
    (('inference_profiles', 'reference'), {'kernel': 'decode4'}),
    (('inference_profiles', '../bad'), {'kernel': 'reference'}),
    (('refresh_controls',), ['fp16', 'w4_v6', 'w5_v6', 'w6_v6', 'w6_v6']),
])
def test_invalid_dynamic_settings_fail_before_gpu_launch(path, value):
    import yaml

    from scripts.ternary_research_v2_plan import DEFAULT_CONFIG, validate_config
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    target = config['v2']
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises((TypeError, ValueError)):
        validate_config(config)


def test_read_only_hydration_runs_after_expiry_and_charges_elapsed_without_renewal(monkeypatch, tmp_path):
    from scripts import ternary_research_v2_resume as resume
    result = study(tmp_path)
    result.workflow.state['active_seconds'] = 480 * 60
    saved = []
    result.workflow.save = lambda: saved.append(result.workflow.state['active_seconds'])
    result.workflow.stage = lambda *args, **kwargs: pytest.fail('expired resume started an execution stage')
    clock = iter((100., 100.1, 102.5))
    monkeypatch.setattr(resume.time, 'monotonic', lambda: next(clock))
    checks = []
    monkeypatch.setattr(resume, 'hydrate', lambda value, verify: checks.append(value.identity))
    resume.hydrate_charged(result)
    assert checks == [result.identity]
    assert result.workflow.state['active_seconds'] == 480 * 60 + 2.5
    assert result.workflow.state['read_only_verification_seconds'] == 2.5
    assert saved == [480 * 60 + 2.5]
