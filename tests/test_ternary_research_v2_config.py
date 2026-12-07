import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from scripts.run_qwen35_ternary_research_v2 import load_config
from scripts.ternary_research_v2_plan import DEFAULT_CONFIG, bind_run, read_bound_prompts
from scripts.ternary_research_v2_worker import V2Worker


@pytest.mark.parametrize('serialize', [yaml.safe_dump, json.dumps], ids=['yaml', 'notebook-json'])
def test_v2_config_preserves_learning_rates_through_cli_and_worker(tmp_path, monkeypatch, serialize):
    monkeypatch.delenv('ROTQUANT_TOKEN_CACHE_DIR', raising=False)
    expected = yaml.safe_load(DEFAULT_CONFIG.read_text())
    expected['v2']['global']['lr'] = 1e-5
    path = tmp_path / 'config.yaml'
    path.write_text(serialize(expected))
    config = load_config(path)
    assert config == expected
    assert type(config['v2']['global']['lr']) is float
    worker_path = tmp_path / 'config.json'
    worker_path.write_text(json.dumps(config))
    worker = V2Worker(SimpleNamespace(config=worker_path, output=tmp_path / 'stage',
                                     root=tmp_path, data=None))
    assert worker.config == expected
    result = subprocess.run([sys.executable, '-B', '-m', 'scripts.run_qwen35_ternary_research_v2',
        '--config', str(path), '--historical-root', str(tmp_path / 'history'),
        '--output-dir', str(tmp_path / 'results'), '--stage', 'parity', '--dry-run'],
        check=True, text=True, capture_output=True, timeout=30)
    assert json.loads(result.stdout)['stage'] == 'parity'
    assert not (tmp_path / 'results').exists()


def test_v2_config_does_not_coerce_explicit_text_learning_rates(tmp_path):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config['v2']['global']['lr'] = '1e-5'
    path = tmp_path / 'config.yaml'
    path.write_text(json.dumps(config))
    with pytest.raises(TypeError):
        load_config(path)


@pytest.mark.parametrize('section', ['cached_parity', 'chat'])
def test_external_prompt_file_is_bound_at_run_creation_and_worker_read(tmp_path, section):
    prompt_file = tmp_path / 'prompts.json'
    prompt_file.write_text('{"id": "private", "prompt": "original"}\n')
    config = load_config(DEFAULT_CONFIG)
    config['v2'][section]['prompts'] = str(prompt_file)
    root, history = tmp_path / 'results', tmp_path / 'history'

    identity = bind_run(root, config, {}, history)
    assert read_bound_prompts(root, identity, section) == prompt_file.read_text()
    initial_receipt = (root / 'identity.json').read_bytes()
    prompt_file.write_text('{"id": "private", "prompt": "changed"}\n')

    with pytest.raises(ValueError, match='prompt input changed after binding'):
        read_bound_prompts(root, identity, section)
    with pytest.raises(ValueError, match='prompt inputs changed'):
        bind_run(root, config, {}, history)
    assert (root / 'identity.json').read_bytes() == initial_receipt
    assert bind_run(tmp_path / 'new-results', config, {}, history) != identity


def test_builtin_chat_prompts_do_not_require_an_external_file(tmp_path):
    config = load_config(DEFAULT_CONFIG)
    identity = bind_run(tmp_path, config, {}, tmp_path / 'history')
    assert read_bound_prompts(tmp_path, identity, 'chat') is None
