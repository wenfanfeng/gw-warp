import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('compute_budget', ROOT / 'tools/summarize_compute_budget.py')
budget = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(budget)


def test_ledger_reconciles_to_merged_exports():
    rows = budget.read_ledger(ROOT / 'data/compute_job_ledger.csv')
    provenance = json.loads((ROOT / 'data/compute_ledger_provenance.json').read_text())
    summary = budget.summarize(rows, provenance)
    assert summary['total']['job_count'] == 214
    assert summary['total']['charge_cny'] == '7493.914'
    assert summary['total']['display']['charge_cny'] == 7494
    assert sum(Decimal(c['charge_cny']) for c in summary['campaigns'].values()) == Decimal('7493.914')
    assert summary == json.loads((ROOT / 'data/compute_budget_summary.json').read_text())


def test_shared_h3_is_not_double_counted():
    rows = budget.read_ledger(ROOT / 'data/compute_job_ledger.csv')
    h3 = [r for r in rows if r['model'] == 'H3_M3' and r['execution_seconds']]
    assert len(h3) == 2  # First allocation plus checkpoint continuation.
    assert all(r['campaign'] == 'noisy_M3' for r in h3)
    assert budget.aggregate(h3)['charge_cny'] == '561.789'


def test_parallel_shards_are_not_serial_elapsed_time():
    rows = budget.read_ledger(ROOT / 'data/compute_job_ledger.csv')
    shards = [r for r in rows if r['campaign'] == 'native' and r['stage'] == 'selection_shards']
    summary = budget.aggregate(shards)
    assert summary['job_count'] == 64
    assert summary['peak_concurrent_nodes'] == 32
    assert summary['charge_cny'] == '1872.047'
    assert summary['node_hours'] == pytest.approx(585.0158333333)
    assert summary['elapsed_span_hours'] == pytest.approx(30.7125)


def test_named_reruns_keep_their_scientific_campaign():
    rows = budget.read_ledger(ROOT / 'data/compute_job_ledger.csv')
    by_id = {r['job_id']: r for r in rows}
    assert by_id['14747864']['campaign'] == 'Asimov'
    assert by_id['14969394']['campaign'] == 'H0_H3'
    assert by_id['14969425']['campaign'] == 'H0_H3'


def test_early_asimov_shards_and_upstream_are_included():
    rows = budget.read_ledger(ROOT / 'data/compute_job_ledger.csv')
    early = [r for r in rows if r['source_file'].endswith('16_07_01.csv')]
    assert len(early) == 74
    assert budget.aggregate(early)['charge_cny'] == '1970.758'
    shards = [r for r in early if r['stage'] == 'selection_shards']
    result = budget.aggregate(shards)
    assert result['job_count'] == 64
    assert result['peak_concurrent_nodes'] == 32
    assert result['display']['elapsed_span_hours'] == 26
    assert result['display']['node_hours'] == 574
    assert result['charge_cny'] == '1836.621'


def test_project_residual_is_testing_cost_without_invented_runtime():
    rows = budget.read_ledger(ROOT / 'data/compute_job_ledger.csv')
    provenance = json.loads((ROOT / 'data/compute_ledger_provenance.json').read_text())
    result = budget.summarize(rows, provenance)['project_accounting']
    assert result['total_charge_cny'] == '13500.000'
    assert result['code_testing_debugging_charge_cny'] == '6006.086'
    assert result['code_testing_debugging_runtime_hours'] is None
    assert result['display_cny'] == {'total': 13500, 'recorded_production': 7494,
                                  'code_testing_debugging': 6006}


def test_integer_display_preserves_underlying_precision():
    assert budget.whole('0.498') == 0
    assert budget.whole('0.5') == 1
    assert budget.whole('7493.914') == 7494
