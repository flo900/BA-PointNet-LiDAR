"""Summarize selected checkpoints of completed paired runs; automatic validation only."""
import argparse,csv,json
from pathlib import Path


def binary(cm):
    groups=({0,1,2,5},{3,4})
    b=[[sum(cm[i][j] for i in x for j in y) for y in groups] for x in groups]
    total=sum(map(sum,b))
    return sum(b[i][i] for i in (0,1))/total if total else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--array-id',type=int,required=True)
    p.add_argument('--runs-dir',type=Path,default=Path('/cfs/earth/scratch/troxlflo/BA/runs'))
    a=p.parse_args()
    for task,name in [(0,'RGB'),(1,'RGB+NIR')]:
        run=a.runs_dir/f'paired_gravel_v2_{a.array_id}_{task}'
        if not (run/'completion.json').is_file():
            print(f'{name}: incomplete/missing; check sacct and logs');continue
        done=json.loads((run/'completion.json').read_text())
        if not done.get('complete'):
            print(f'{name}: planned pause, not final');continue
        cfg=json.loads((run/'config.json').read_text())['config']
        expected=('rgb','rgb_nir')[task]
        if cfg['experiment']!='paired_gravel_v2' or cfg['modality']!=expected:
            raise ValueError('Wrong run configuration')
        with (run/'history.csv').open() as f:history=list(csv.DictReader(f))
        if int(history[-1]['epoch'])!=done['last_epoch']:raise ValueError('History/completion differs')
        best=min(history,key=lambda r:float(r['val_loss']));epoch=int(best['epoch'])
        m=json.loads((run/f'metrics_epoch_{epoch:03d}.json').read_text())
        v=m['results']['val']
        print(f"\n{name}: best checkpoint epoch {epoch}; val loss={float(best['val_loss']):.6f}")
        print(f"Automatic validation: accuracy={v['accuracy']:.2%}, six-class mIoU={v['mean_iou']:.2%}, binary accuracy={binary(v['confusion_matrix']):.2%}")
        for cls,iou in zip(m['classes'],v['iou']):print(f'  {cls}: IoU={iou:.2%}')
    print('\nAutomatic labels only; separate manual evaluation still required. Test not used.')

if __name__=='__main__':main()
