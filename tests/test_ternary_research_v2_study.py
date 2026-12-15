import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import yaml
from test_ternary_research_v2_resume import cache_receipts

from scripts.ternary_research_v2_plan import DEFAULT_CONFIG, candidates, validate_config
from scripts.ternary_research_v2_study import V2Study


def config():
    return validate_config(yaml.safe_load(DEFAULT_CONFIG.read_text()))


class StudyProbe(V2Study):
    def __init__(self, tmp_path, *, stage='parity', fail=False):
        self.config = config()
        self.args = SimpleNamespace(stage=stage)
        self.root, self.identity = tmp_path, 'new-source'
        self.workflow, self.events, self.fail = nullcontext(), [], fail
        self.prepared, self.exported, self.measured, self.failures, self.gates = {}, {}, {}, {}, {}
        self.historical_rows, self.historical_receipt, self.teacher = [], None, None
        self.bonsai_export = {}
        self.reference_requests, self.reloaded = {}, {}

    def hydrate_verified(self):
        return None

    def import_history(self):
        self.events.append('verify-history')

    def build_runtime(self):
        self.events.append('build-current-runtime')

    def parity_first(self):
        self.events.append('cached-parity')
        if self.fail:
            raise RuntimeError('cache divergence')
        self.gates['retained-cached-parity'] = {'passed': True}
        self.diagnostics = {'diagnostics': 'frozen.json', 'fingerprint': 'frozen'}

    def worker(self, name, phase, **options):
        self.events.append(phase)
        assert self.gates['retained-cached-parity']['passed']
        return {'chat': 'chat.json', 'calls': 'calls.pt'}

    def train_candidate(self, candidate):
        self.events.append('train:' + candidate.name)

    def fresh_measure(self, label, profile):
        self.events.append('measure:' + label + '@' + profile)

    def fresh_bonsai(self):
        self.events.append('measure:bonsai')


def test_parity_is_first_and_default_stage_never_trains(tmp_path):
    probe = StudyProbe(tmp_path)
    probe.run()
    assert probe.events == ['verify-history', 'build-current-runtime', 'cached-parity']
    report = json.loads((tmp_path / 'comparison.json').read_text())
    assert report['parity_complete'] and not report['complete']
    assert all(row['status'] == 'pending' and row['quality'] is None for row in report['rows'])


def test_cache_failure_blocks_teacher_capture_training_and_measurement(tmp_path):
    probe = StudyProbe(tmp_path, stage='full', fail=True)
    with pytest.raises(RuntimeError, match='cache divergence'):
        probe.run()
    assert probe.events == ['verify-history', 'build-current-runtime', 'cached-parity']
    report = json.loads((tmp_path / 'comparison.json').read_text())
    assert not report['complete'] and not report['parity_complete']
    assert 'cache divergence' in report['errors']['cached-parity']


def test_full_stage_runs_declared_candidates_and_fresh_controls_after_gate(tmp_path):
    probe = StudyProbe(tmp_path, stage='full')
    # This probe schedules every operation but returns no measurement receipts.
    with pytest.raises(RuntimeError, match='missing or mismatched measurement receipts'):
        probe.run()
    assert probe.events[:4] == ['verify-history', 'build-current-runtime', 'cached-parity', 'freeze_chat']
    assert [x for x in probe.events if x.startswith('train:')] == [
        'train:' + candidate.name for candidate in candidates()]
    assert 'measure:fp16@reference' in probe.events
    assert 'measure:w4_v6@decode4' in probe.events
    assert 'measure:w5_v6@ternary-g128' in probe.events
    assert 'measure:w6_v6@reference' in probe.events
    assert 'measure:bonsai' in probe.events


def test_profile_failure_finishes_independent_work_and_fails_workflow(tmp_path):
    probe = StudyProbe(tmp_path, stage='full')
    def measure(label, profile):
        if profile == 'decode4':
            probe.failures[f'measure-{label}@{profile}'] = 'kernel failed'
        else:
            probe.events.append('measured:' + label + '@' + profile)
    probe.fresh_measure = measure
    with pytest.raises(RuntimeError, match='fresh comparison incomplete .*decode4'):
        probe.run()
    assert 'measured:w6_v6@ternary-g128' in probe.events and 'measure:bonsai' in probe.events
    report = json.loads((tmp_path / 'comparison.json').read_text())
    assert not report['complete'] and report['errors']['measure-w6_v6@decode4'] == 'kernel failed'


def test_profiles_cannot_claim_unsupported_arithmetic_or_change_identity(tmp_path):
    settings = config()
    changed = copy.deepcopy(settings)
    changed['v2']['inference_profiles']['bad'] = {'kernel': 'reference', 'arithmetic': 'invented'}
    with pytest.raises(ValueError):
        validate_config(changed)
    changed = copy.deepcopy(settings)
    changed['v2']['chat']['context_lengths'] = [512]
    with pytest.raises(ValueError, match='context mixture'):
        validate_config(changed)


def test_profile_preflight_builds_w2_v6_graph_and_requires_device_dispatch(tmp_path):
    probe = StudyProbe(tmp_path)
    library = tmp_path / 'runtime.so'
    library.write_bytes(b'current-runtime')
    probe.runtime = {'source': '/bound/runtime/source', 'library': str(library)}
    probe.calls = []
    stage = SimpleNamespace(directory=tmp_path / 'preflight')
    stage.directory.mkdir()
    def command(stage, script, *arguments):
        probe.calls.append((script, list(map(str, arguments))))
        if script == 'check_ternary_inference.py':
            (stage.directory / 'report.json').write_text(json.dumps({
                'passed': True, 'profile': {'kernel': 'decode4'},
                'operators': {'dispatch': {'w2_g128_s16': {'tiled4': 1}}}}))
    probe.command = command
    class FakeWorkflow:
        def stage(self, name, action, **options):
            assert name == 'preflight-decode4'
            assert options['signature']['runtime'] == probe.runtime
            return action(stage)[0]
    probe.workflow = FakeWorkflow()
    result = probe.preflight_profile('decode4')
    assert result['passed'] and probe.gates['preflight@decode4']['passed']
    assert probe.calls[0][0] == 'make_rq3_model_fixture.py'
    assert probe.calls[0][1][-4:] == ['--backbone-bits', '2', '--vocabulary-bits', '6']
    assert probe.calls[1][0] == 'check_ternary_inference.py'
    assert '--kernel' in probe.calls[1][1]


def test_optional_profile_failure_isolated_and_mandatory_reference_still_stops(tmp_path):
    probe = StudyProbe(tmp_path)
    probe.fresh_measure = lambda label, profile: V2Study.fresh_measure(probe, label, profile)
    def failing_gate(label, profile):
        raise RuntimeError('profile-specific compile failure')
    probe.gate = failing_gate
    probe.native_parity = {}
    probe.fresh_measure('ternary_global_qat', 'decode4')
    assert probe.row_error('ternary_global_qat', 'decode4')
    assert probe.row_error('ternary_global_qat', 'reference') is None
    with pytest.raises(RuntimeError, match='profile-specific'):
        probe.fresh_measure('ternary_global_qat', 'reference')


def test_pre_hydration_expired_cap_never_overwrites_saved_comparison(tmp_path):
    probe = StudyProbe(tmp_path, stage='full')
    previous = {'historical_rows': [{'label': 'fp16', 'measured': 123}],
                'rows': [{'label': 'ternary@decode4', 'quality': {'ppl': 18.2}}]}
    path = tmp_path / 'comparison.json'
    path.write_text(json.dumps(previous))
    before = path.read_bytes()
    def expired():
        raise TimeoutError('persisted execution allowance exhausted')
    probe.hydrate_verified = expired
    with pytest.raises(TimeoutError, match='exhausted'):
        probe.run()
    assert path.read_bytes() == before
    failure = json.loads((tmp_path / 'resume-error.json').read_text())
    assert failure['preserved_comparison'] == str(path)
    assert probe.events == []


def test_timeout_mid_verification_preserves_previous_comparison(tmp_path):
    from test_ternary_research_v2_resume import passed_worker

    from scripts.ternary_research_v2_resume import hydrate_charged

    probe = StudyProbe(tmp_path)
    probe.workflow.state = {'active_seconds': 0, 'attempts': []}
    probe.workflow.save = lambda: None
    passed_worker(probe, 'measure-fp16@reference', {'status': 'complete'})
    previous = tmp_path / 'comparison.json'
    previous.write_text('{"complete":true}')
    probe.hydrate_verified = lambda: hydrate_charged(probe, seconds=-1)
    with pytest.raises(TimeoutError, match='verification time limit'):
        probe.run()
    assert previous.read_text() == '{"complete":true}'
    assert (tmp_path / 'resume-error.json').exists()
    assert probe.events == []


def test_initial_historical_verification_obeys_remaining_stage_budget(tmp_path, monkeypatch):
    from scripts import ternary_research_v2_resume as resume

    probe = StudyProbe(tmp_path)
    probe.args.historical_root = tmp_path / 'history'
    stage = SimpleNamespace(limit=1)
    probe.workflow = SimpleNamespace(stage=lambda name, action, **options: action(stage))
    clock = iter((0., 2.))
    monkeypatch.setattr(resume.time, 'monotonic', lambda: next(clock))

    def verify_history(root, verify):
        verify({str(root / 'payload'): {}})
        pytest.fail('historical verification continued past the deadline')

    monkeypatch.setattr(resume, 'load_current_history', verify_history)
    with pytest.raises(TimeoutError, match='verification time limit'):
        V2Study.import_history(probe)


@pytest.mark.parametrize('damage', [
    None, 'preflight', 'checkpoint', 'export', 'reload', 'chat', 'runtime', 'parity',
    'native_artifacts', 'inference', 'label', 'data_fingerprint', 'backend', 'bonsai',
])
def test_completed_full_resume_requires_current_payloads_and_gate_receipts(tmp_path, damage):
    probe = StudyProbe(tmp_path, stage='full')
    probe.native_parity, probe.references = {}, {}
    probe.data = {'fingerprint': 'same-data'}
    probe.teacher = {'source': 'source'}
    probe.chat = {'fingerprint': 'chat'}
    probe.bonsai_artifacts = {'pinned.gguf': {'sha256': 'original'}}
    def verified():
        probe.events.append('verify-saved-receipts')
        probe.historical_rows = [{'label': 'fp16', 'status': 'measured'}]
        probe.gates['retained-cached-parity'] = {'passed': True}
        probe.diagnostics = {'diagnostics': 'verified-diagnostics.json', 'fingerprint': 'verified'}
        runtime = {'libggml-cuda.so': 'verified-digest'}
        for label, profile in probe.expected_rows():
            key = label + '@' + profile
            value = probe.measured[key] = {
                'status': 'complete', 'data_fingerprint': 'same-data', 'label': label,
                'quality': {part: {'summary': {'ppl': 18.2}} for part in ('test', 'long_test')},
                'tasks': {'rows': [{'id': 'one'}], 'summary': {'task': {'items': 1}}},
                'speed': {'completed': True, 'summary': {'512': {'decode_tokens_per_second': 25.}}}}
            if label == 'bonsai2_4b':
                value.update(backend='CUDA0/Prism/chunk16', artifacts={'artifact_files': probe.bonsai_artifacts})
                continue
            references, native = cache_receipts(probe, label, profile, runtime)
            probe.references[label] = references
            probe.native_parity[key] = probe.gates[key] = native
            probe.gates['preflight@' + profile] = {'passed': True, 'runtime_files': runtime}
            value.update(backend=f'CUDA0/{profile}/chunk16', inference=native['inference'], runtime=runtime,
                         parity=native['parity_artifacts'], native_artifacts=native['native_artifacts'])
        target = 'ternary_haware_ptq'
        if damage == 'preflight':
            del probe.gates['preflight@decode4']
        elif damage == 'checkpoint':
            probe.prepared[target]['checkpoint'] = 'new/checkpoint'
        elif damage == 'export':
            del probe.exported[target]
        elif damage == 'reload':
            del probe.reloaded[target]
        elif damage == 'chat':
            probe.chat = None
        elif damage == 'bonsai':
            probe.measured['bonsai2_4b@prism']['artifacts'] = {}
        elif damage:
            probe.measured[target + '@decode4'][damage] = 'old'
        assert probe.requested_complete('full') == (damage is None)
    probe.hydrate_verified = verified
    if damage:
        probe.args.stage = 'parity'  # Opening parity must not re-certify a stale full comparison.
    probe.run()
    assert probe.events == ['verify-saved-receipts']
    report = json.loads((tmp_path / 'comparison.json').read_text())
    assert report['complete'] == (damage is None)
    assert all(row['status'] == 'measured' for row in report['rows']) == (damage is None)
    for row in report['rows']:
        if row['status'] == 'pending':
            assert row['quality'] is None and row['speed'] is None and row['tasks'] is None


def test_v2_rejects_unsupported_precision_scope_and_missing_text_mixture():
    settings = config()
    settings['ternary']['scope'] = 'all'
    with pytest.raises(ValueError, match='precision scope'):
        validate_config(settings)
    settings = config()
    settings['v2']['chat']['text_train_documents'] = 0
    with pytest.raises(ValueError, match='text_train_documents'):
        validate_config(settings)


@pytest.mark.parametrize('changed', [False, True])
def test_fresh_bonsai_reacquires_pinned_weights_outside_the_old_runtime(tmp_path, changed):
    probe = StudyProbe(tmp_path)
    probe.work = tmp_path / 'current-runtime'
    probe.config['bonsai'] = {'packing': 'PTQ1_0'}
    probe.bonsai_assets = tmp_path / 'missing-historical-runtime'
    probe.bonsai_artifacts = {'model.gguf': {'bytes': 10, 'sha256': 'pinned'}}
    def command(stage, script, phase, *args):
        assert script == 'ternary_research_bonsai.py' and phase == 'acquire'
        options = dict(zip(args[::2], args[1::2]))
        destination = options['--output-dir']
        assert destination.is_relative_to(probe.work)
        receipt = {'model': str(destination / 'model.gguf'), 'vision': str(destination / 'vision.gguf'),
                   'artifact_files': {} if changed else probe.bonsai_artifacts}
        options['--report'].write_text(json.dumps(receipt))
    probe.command = command
    def stage(name, action, **kwargs):
        directory = tmp_path / 'acquire-stage'
        directory.mkdir()
        return action(SimpleNamespace(directory=directory))[0]
    probe.workflow = SimpleNamespace(stage=stage)
    if changed:
        with pytest.raises(ValueError, match='historical pinned model'):
            probe.acquire_bonsai()
    else:
        probe.acquire_bonsai()
        assert probe.bonsai_assets.is_relative_to(probe.work)


def test_native_gate_request_changes_when_only_the_cuda_dependency_is_rebuilt(tmp_path):
    library, cuda = tmp_path / 'runtime.so', tmp_path / 'libggml-cuda.so'
    library.write_bytes(b'unchanged-bridge')
    cuda.write_bytes(b'first-cuda-binary')
    probe = StudyProbe(tmp_path)
    probe.data = {'data_path': 'frozen.json'}
    probe.config_path = tmp_path / 'config.json'
    before = probe.worker_options(library=library)['runtime_id']
    cuda.write_bytes(b'rebuilt-cuda-binary')
    after = probe.worker_options(library=library)['runtime_id']
    assert before != after


@pytest.mark.parametrize('label', ['fp16', 'ternary_global_qat'])
def test_native_gate_rechecks_hydrated_w2a8_reference_and_binds_the_current_inputs(tmp_path, label):
    probe = StudyProbe(tmp_path)
    settings = probe.config['v2']
    settings['inference_profiles']['w2a8'] = settings['optional_inference_profiles']['w2a8']
    probe.preflight_profile = lambda profile: None
    probe.native_parity = {}
    probe.teacher, probe.runtime = {'source': 'source'}, {'library': 'runtime.so'}
    probe.diagnostics = {'diagnostics': 'current.json', 'fingerprint': 'current'}
    probe.prepared[label], probe.exported[label] = {'checkpoint': 'current'}, {'native': 'native'}
    probe.references = {label + '@w2a8': {'references': 'stale.json'}}
    calls = []

    def worker(name, phase, **options):
        calls.append((phase, options))
        return {'references': 'fresh.json'} if phase == 'cache_reference' else {'passed': True}

    probe.worker = worker
    probe.gate(label, 'w2a8')
    assert [phase for phase, _ in calls] == ['cache_reference', 'cache_native']
    assert calls[1][1]['references'] == 'fresh.json'
    for _, options in calls:
        assert options['source'] == 'source' and options['diagnostics'] == 'current.json'
        assert options['diagnostics_fingerprint'] == 'current'
        assert options.get('checkpoint') == (None if label == 'fp16' else 'current')
    probe.diagnostics = {'diagnostics': 'current.json', 'fingerprint': 'refrozen'}
    probe.gate(label, 'w2a8')
    assert calls[-2][0] == 'cache_reference' and calls[-1][1]['diagnostics_fingerprint'] == 'refrozen'
    probe.diagnostics = {'diagnostics': 'replacement.json', 'fingerprint': 'refrozen'}
    probe.gate(label, 'w2a8')
    assert calls[-2][0] == 'cache_reference' and calls[-1][1]['diagnostics'] == 'replacement.json'


def test_fresh_measure_rechecks_parity_even_with_a_hydrated_old_gate(tmp_path):
    probe = StudyProbe(tmp_path)
    probe.native_parity = {'ternary_global_qat@reference': {'passed': True, 'parity': 'stale.json'}}
    probe.fresh_measure = lambda label, profile: V2Study.fresh_measure(probe, label, profile)
    def reject_stale(label, profile):
        raise ValueError('rebuilt runtime needs a fresh bound parity gate')
    probe.gate = reject_stale
    with pytest.raises(ValueError, match='fresh bound parity'):
        probe.fresh_measure('ternary_global_qat', 'reference')
