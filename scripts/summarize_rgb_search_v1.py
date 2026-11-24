"""Read-only summary; no torch/GPU needed. Rank selected checkpoints, not best epochs."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--array-id',required=True,type=int)
p.add_argument('--runs-root',type=Path,default=Path('/cfs/earth/scratch/troxlflo/BA/runs'))
a=p.parse_args(); rows=[]
for task in range(12):
 d=a.runs_root/f'rgb_search_v1_{a.array_id}_{task}'
 if not (d/'history.csv').exists():
  print(f'Task {task}: no history (pending/failed/not started)');continue
 try:
  c=json.loads((d/'config.json').read_text())['config']
  with (d/'history.csv').open() as f: h=list(csv.DictReader(f))
  if not h: raise ValueError('empty history')
  best=min(h,key=lambda x:float(x['val_loss']))
  m=json.loads((d/f"metrics_epoch_{int(best['epoch']):03d}.json").read_text())
  v=m['results']['val']; cm=v['confusion_matrix']; k=m['classes'].index('impervious')
  tp=cm[k][k]; support=sum(cm[k]); predicted=sum(r[k] for r in cm)
  row=dict(task=task,epoch=int(best['epoch']),weight=c['class_weights'][3],max_lr=c['lr'],aug=c['rgb_augmentation'],impervious_iou=v['iou'][k],precision=tp/predicted if predicted else None,recall=tp/support if support else None,miou=v['mean_iou'],epochs=len(h))
  rows.append(row)
 except (KeyError,ValueError,OSError) as e: print(f'Task {task}: incomplete/unreadable: {e}')
print('\nSelected checkpoints ranked by automatic validation impervious IoU:')
for r in sorted(rows,key=lambda x:x['impervious_iou'],reverse=True):
 def pct(x): return 'NA' if x is None else f'{100*x:.2f}%'
 print(f"task={r['task']:2d} epoch={r['epoch']:2d} w={r['weight']} max_lr={r['max_lr']} aug={r['aug']:4s} impervious IoU={pct(r['impervious_iou'])} P={pct(r['precision'])} R={pct(r['recall'])} mIoU={pct(r['miou'])} epochs={r['epochs']}")
print('Use sacct to confirm completion. Partial runs may appear. Manual evaluation and seed repetitions remain separate.')
