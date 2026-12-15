"""Prevent byte-budget, selection-leakage and strict quality gate regressions."""
from __future__ import annotations

import copy

import pytest

from scripts.qwen35_mixed_budget import Choice, allocate, byte_delta, neighbours
from scripts.run_qwen35_mixed import GROUPS, compare, winners


def test_solver_counts_codebook_bytes_and_spends_on_sensitive_matrix():
    pytest.importorskip('scipy')
    spec = {'in_features': 128, 'out_features': 128}
    assert byte_delta(spec, 3) == -2080
    assert byte_delta(spec, 4) == 0
    assert byte_delta(spec, 5) == 2112
    pool = {k: [Choice('w3', 3, -2080, cost), Choice('w4', 4, 0, 0)]
            for k, cost in [('sensitive', 12.), ('robust', 1.)]}
    plan = allocate(pool, fixed=10000, target=7920)
    assert plan['sources'] == {'robust': 'w3', 'sensitive': 'w4'}
    assert plan['estimated_bytes'] == 7920
    before = copy.deepcopy(plan)
    other, = neighbours(plan, pool)
    assert other['sources'] == {'robust': 'w4', 'sensitive': 'w3'}
    assert other['estimated_bytes'] == 7920 and other['proxy'] == 12
    assert before == plan
    pool['sensitive'][0] = Choice('w3', 3, -1040, 12)
    assert list(neighbours(plan, pool)) == []
    with pytest.raises(ValueError, match='no usable allocation'):
        allocate(pool, fixed=10000, target=1000)


def test_model_selection_uses_only_matching_selection_rows():
    plans = {g: {'group': g, 'estimated_bytes': 100} for g in GROUPS}
    plans['second'] = dict(plans['lossless34'])
    scores = {k: {'selection': {'nll': 2., 'tokens': 10, 'source_rows': [42]}} for k in plans}
    scores['second']['selection']['nll'] = 1.8
    assert winners(plans, scores)['lossless34'] == 'second'
    with pytest.raises(ValueError, match='coverage'):
        winners(plans, {'second': scores['second']})
    scores['second']['test'] = dict(scores['second']['selection'])
    with pytest.raises(ValueError, match='only matched selection'):
        winners(plans, scores)
    scores['second'].pop('test')
    scores['second']['selection']['source_rows'] = [27]
    with pytest.raises(ValueError, match='only matched selection'):
        winners(plans, scores)


def test_quality_is_strict_on_each_split_and_same_documents():
    original = {k: {'tokens': 40, 'source_rows': [12, 31], 'ppl': 20.}
                for k in ('test', 'long_test')}
    candidate = copy.deepcopy(original)
    candidate['test']['ppl'] = 19.
    candidate['long_test']['ppl'] = 20.4
    assert not compare(candidate, original)['both_below_two_percent']
    candidate['long_test']['ppl'] = 20.399
    assert compare(candidate, original)['both_below_two_percent']
    candidate['long_test']['ppl'] = float('nan')
    with pytest.raises(ValueError, match='perplexity'):
        compare(candidate, original)
    candidate['test']['source_rows'].reverse()
    with pytest.raises(ValueError, match='documents'):
        compare(candidate, original)
