#!/usr/bin/env python3
"""Rebuild measured compute totals from the sanitized billing ledger (stdlib only).

This is documentation tooling. It does not submit jobs or modify inference
configuration. Charge arithmetic uses Decimal at the source's 0.001 CNY precision.
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGNS = ('Asimov', 'noisy_M3', 'H0_H3', 'native')
MODELS = ('Asimov_M3', 'H3_M3', 'H0', 'H1', 'H2', 'native_8D')


def whole(value):
    """Presentation rounding only; never round per-job charges before summing."""
    return int(Decimal(str(value)).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def read_ledger(path):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        jid = row['job_id']
        if jid in seen:
            raise ValueError(f'Duplicate job ID: {jid}')
        seen.add(jid)
        if row['campaign'] not in CAMPAIGNS:
            raise ValueError(f'Unknown campaign for {jid}')
        for field in ('execution_seconds', 'allocated_nodes', 'allocated_cpus'):
            row[field] = int(row[field])
            if row[field] < 0:
                raise ValueError(f'Negative {field} for {jid}')
        row['charge_cny'] = Decimal(row['charge_cny'])
        if not row['charge_cny'].is_finite() or row['charge_cny'] < 0:
            raise ValueError(f'Invalid charge for {jid}')
        if row['execution_seconds']:
            start = datetime.fromisoformat(row['started_at'])
            end = datetime.fromisoformat(row['ended_at'])
            if (end - start).total_seconds() != row['execution_seconds']:
                raise ValueError(f'Execution timestamp mismatch for {jid}')
            if not row['allocated_nodes'] or not row['allocated_cpus']:
                raise ValueError(f'Missing allocation for executed job {jid}')
    return rows


def aggregate(rows):
    executed = [row for row in rows if row['execution_seconds'] > 0]
    seconds = sum(row['execution_seconds'] for row in rows)
    node_seconds = sum(row['execution_seconds'] * row['allocated_nodes'] for row in rows)
    cpu_seconds = sum(row['execution_seconds'] * row['allocated_cpus'] for row in rows)
    first = min((row['started_at'] for row in executed), default=None)
    last = max((row['ended_at'] for row in executed), default=None)
    span = ((datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()
            if first else 0)
    events = sorted((row[field], delta * row['allocated_nodes']) for row in executed
                    for field, delta in (('started_at', 1), ('ended_at', -1)))
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    charge = sum((row['charge_cny'] for row in rows), Decimal(0))
    return {
        'job_count': len(rows),
        'executed_job_count': len(executed),
        'zero_execution_job_count': len(rows) - len(executed),
        'execution_seconds': seconds,
        'summed_job_hours': seconds / 3600,
        'node_hours': node_seconds / 3600,
        'cpu_core_hours': cpu_seconds / 3600,
        'charge_cny': format(charge, '.3f'),
        'display': {
            'charge_cny': whole(charge),
            'summed_job_hours': whole(Decimal(seconds) / 3600),
            'node_hours': whole(Decimal(node_seconds) / 3600),
            'elapsed_span_hours': whole(Decimal(str(span)) / 3600),
        },
        'first_start': first,
        'last_end': last,
        'elapsed_span_hours': span / 3600,
        'peak_concurrent_nodes': peak,
    }


def summarize(rows, provenance):
    stages = defaultdict(list)
    for row in rows:
        stages[(row['campaign'], row['stage'])].append(row)
    nested = {model: aggregate([r for r in rows if r['stage'] == 'nested' and r['model'] == model])
              for model in MODELS}
    total = aggregate(rows)
    project_total = Decimal(provenance['project_report']['total_charge_cny'])
    recorded_charge = Decimal(total['charge_cny'])
    if project_total < recorded_charge:
        raise ValueError('Recorded job charges exceed the reported project total')
    debugging_charge = project_total - recorded_charge
    return {
        'schema_version': 'measured-compute-ledger-v2',
        'provenance': provenance,
        'total': total,
        'project_accounting': {
            'period': provenance['project_report']['period'],
            'source': provenance['project_report']['source'],
            'total_charge_cny': format(project_total, '.3f'),
            'recorded_production_charge_cny': format(recorded_charge, '.3f'),
            'code_testing_debugging_charge_cny': format(debugging_charge, '.3f'),
            'code_testing_debugging_runtime_hours': None,
            'display_cny': {
                'total': whole(project_total),
                'recorded_production': whole(recorded_charge),
                'code_testing_debugging': whole(debugging_charge),
            },
        },
        'campaigns': {campaign: aggregate([r for r in rows if r['campaign'] == campaign])
                      for campaign in CAMPAIGNS},
        'stages': {campaign: {stage: aggregate(group) for (camp, stage), group in stages.items()
                             if camp == campaign} for campaign in CAMPAIGNS},
        'nested_models': nested,
        'H0_H3_nested_reusing_noisy_M3': aggregate([
            r for r in rows if r['stage'] == 'nested' and r['model'] in ('H0', 'H1', 'H2', 'H3_M3')]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, default=ROOT / 'data/compute_job_ledger.csv')
    parser.add_argument('--provenance', type=Path, default=ROOT / 'data/compute_ledger_provenance.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/compute_budget_summary.json')
    args = parser.parse_args()
    result = summarize(read_ledger(args.ledger), json.loads(args.provenance.read_text()))
    if result['total']['job_count'] != result['provenance']['source_data_rows']:
        raise ValueError('Source row count does not reconcile')
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"{result['total']['job_count']} jobs, CNY {result['total']['display']['charge_cny']:,}")
    print(f"Project total CNY {result['project_accounting']['display_cny']['total']:,}; "
          f"code testing/debugging CNY {result['project_accounting']['display_cny']['code_testing_debugging']:,}")


if __name__ == '__main__':
    main()
