"""Show completed manual TEST results, preserving manifest order (no TEST model selection)."""
import argparse
import csv
import json
from pathlib import Path


def pct(value):
    return f'{100*float(value):6.2f}%' if value not in ('', None) else '    N/A'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-id', required=True, type=int)
    p.add_argument('--root', type=Path, default=Path('/cfs/earth/scratch/troxlflo/BA'))
    a = p.parse_args()
    directory = a.root/'data/qa'/f'manual_test_models_v1_{a.job_id}'
    report = json.loads((directory/'evaluation_report.json').read_text())
    print(f"Completed: {report['ok']}/53; errors: {report['errors']}")
    if not report['complete']:
        print('PARTIAL RESULTS; review errors before comparison.')
    path = directory/'model_comparison.csv'
    if not path.exists():
        return
    with path.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['group'] == 'all']
    print('Binary accuracy | binary mIoU | common-5 mIoU | gravel IoU | run')
    for r in rows:
        print(' | '.join([pct(r[k]) for k in ['binary_accuracy', 'binary_miou', 'common5_miou', 'gravel_iou']])+' | '+r['run'])
    print('All models use the same masks. N/A gravel: no dedicated gravel class in five-class models.')
    print('Descriptive TEST comparison; do not use this table for further tuning.')


if __name__ == '__main__':
    main()
