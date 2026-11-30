"""Verify the published snapshot and recompute accuracy without MLX or a checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'research/residual-open1b'

def read(path):
    return json.loads(path.read_text())

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-activations', action='store_true', help='Require and hash extracted release activation files too')
    args = parser.parse_args()
    manifest = read(ROOT / 'release-manifest.json')
    checked = 0
    for entry in manifest['files']:
        if entry['location'] != 'git' and not args.with_activations:
            continue
        path = ROOT / entry['path']
        assert path.is_file(), f'Missing: {entry["path"]}'
        assert path.stat().st_size == entry['bytes'], f'Size mismatch: {entry["path"]}'
        assert digest(path) == entry['sha256'], f'Hash mismatch: {entry["path"]}'
        checked += 1
    report = read(RUN / 'final-results.json')
    rows_checked = 0
    cells = 0
    for name, tasks in report['conditions'].items():
        # Frozen absolute producer paths stay intact; only the read location is remapped.
        recorded = report['dirs'][name]
        marker = '/research/residual-open1b/'
        assert marker in recorded, 'Unexpected recorded location'
        folder = RUN / recorded.split(marker, 1)[1]
        for task in ('arc', 'memory', 'updates'):
            if task not in tasks:
                continue
            truth = records(RUN / f'data-v3/{task}/final.evaluator.jsonl')
            outputs = records(folder / f'{task}-final.jsonl')
            assert [r['id'] for r in outputs] == [r['id'] for r in truth], f'ID mismatch: {name}/{task}'
            assert len({r['id'] for r in outputs}) == len(outputs), 'Duplicate case ID'
            correct = 0
            for output, target in zip(outputs, truth):
                if 'error' in output:
                    continue
                p = output['p']
                assert len(p) == len(target['options']) if 'options' in target else len(p) >= 2
                assert all(math.isfinite(x) and x >= 0 for x in p), 'Invalid probability'
                assert abs(sum(p) - 1) < 1e-6, 'Invalid probability sum'
                predicted = max(range(len(p)), key=p.__getitem__)
                assert output['prediction'] == predicted, 'Prediction mismatch'
                correct += predicted == target['gold']
            expected = tasks[task]
            assert len(outputs) == expected['n'] and correct == expected['correct'], f'Count mismatch: {name}/{task}'
            assert abs(correct / len(outputs) - expected['accuracy']) < 1e-12
            rows_checked += len(outputs)
            cells += 1
    assert report['gates']['head']['adjusted_conjunction_claim_passed'] is True
    assert all(report['gates'][name]['adjusted_conjunction_claim_passed'] is False for name in ('residual', 'physical'))
    print(json.dumps({'status':'PASS','snapshot_files_hashed':checked,'accuracy_cells_recomputed':cells,'prediction_rows_checked':rows_checked,'activations_required':args.with_activations,'scope':'Release integrity and raw accuracy arithmetic; no new inference, statistical replication or model equivalence claim'}, indent=2))

if __name__ == '__main__':
    main()
