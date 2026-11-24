"""Rank completed matched-grid runs at their first minimum validation-loss checkpoint."""
import argparse,csv,json,math
from pathlib import Path


def search_variant(task_id):
    if not 0<=task_id<24:raise ValueError('Task must be 0..23')
    variants=[dict(impervious_weight=w,max_lr=lr,unsealed_weight=u)
              for w in (.4,.6,.8) for lr in (.001,.0005) for u in (.4,.8)]
    return ('rgb' if task_id%2==0 else 'rgb_nir'),task_id//2,variants[task_id//2]


def binary(cm):
    if len(cm)!=6 or any(len(r)!=6 for r in cm):raise ValueError('Expected 6x6 confusion matrix')
    groups=({0,1,2,5},{3,4})
    b=[[sum(cm[i][j] for i in a for j in z) for z in groups] for a in groups]
    total=sum(map(sum,b));ious=[]
    if total<=0:raise ValueError('Empty confusion matrix')
    for k in (0,1):
        union=sum(b[k])+sum(r[k] for r in b)-b[k][k]
        if union<=0:raise ValueError('Missing binary class')
        ious.append(b[k][k]/union)
    return dict(binary_accuracy=(b[0][0]+b[1][1])/total,binary_miou=sum(ious)/2,sealed_iou=ious[1])


def read_run(run,task):
    if not (run/'completion.json').is_file():return None,'incomplete/missing'
    done=json.loads((run/'completion.json').read_text())
    if done.get('complete') is not True:return None,'paused/incomplete'
    cfg=json.loads((run/'config.json').read_text())['config']
    modality,variant_id,variant=search_variant(task)
    if (cfg['experiment']!='paired_search_gravel_v2' or cfg['modality']!=modality
        or cfg['search_task']!=task or cfg['search_variant_id']!=variant_id
        or cfg['search_variant']!=variant or done['search_task']!=task
        or done['modality']!=modality or done['search_variant']!=variant
        or done['overlay_metadata_sha256']!=cfg['overlay_metadata_sha256']):
        raise ValueError('Run configuration mismatch')
    with (run/'history.csv').open() as f:history=list(csv.DictReader(f))
    if not history or int(history[-1]['epoch'])!=done['last_epoch']:raise ValueError('History/completion mismatch')
    if any(not math.isfinite(float(r['val_loss'])) for r in history):raise ValueError('Nonfinite validation loss')
    best=min(history,key=lambda r:float(r['val_loss']));epoch=int(best['epoch'])
    if not (run/'best_checkpoint.pth').is_file():raise ValueError('Missing checkpoint')
    result=json.loads((run/f'metrics_epoch_{epoch:03d}.json').read_text())
    if result['epoch']!=epoch:raise ValueError('Metric epoch mismatch')
    v=result['results']['val'];score=binary(v['confusion_matrix'])
    return dict(task=task,modality=modality,variant_id=variant_id,epoch=epoch,
                **variant,**score,unsealed6_iou=v['iou'][5],six_class_miou=v['mean_iou'],
                overlay_hash=cfg['overlay_metadata_sha256']),None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--array-id',type=int,required=True)
    p.add_argument('--runs-dir',type=Path,default=Path('/cfs/earth/scratch/troxlflo/BA/runs'))
    a=p.parse_args();results=[]
    for task in range(24):
        run=a.runs_dir/f'paired_search_gravel_v2_{a.array_id}_{task}'
        try:
            row,reason=read_run(run,task)
            if row is None:print(f'task {task:2}: {reason}; not ranked')
            else:results.append(row)
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            print(f'task {task:2}: inconsistent result, not ranked ({e})')
    if len({r['overlay_hash'] for r in results})>1:raise ValueError('Runs used different labels')
    for modality in ('rgb','rgb_nir'):
        print(f'\n{modality.upper()}: automatic binary mIoU ranking, min-loss checkpoints')
        for r in sorted((r for r in results if r['modality']==modality),key=lambda r:(-r['binary_miou'],r['task'])):
            print(f"task={r['task']:2} variant={r['variant_id']:2} epoch={r['epoch']:2} impw={r['impervious_weight']} unsealedw={r['unsealed_weight']} lr={r['max_lr']} binary mIoU={r['binary_miou']:.2%} accuracy={r['binary_accuracy']:.2%} sealed IoU={r['sealed_iou']:.2%} unsealed6 IoU={r['unsealed6_iou']:.2%} six-class mIoU={r['six_class_miou']:.2%}")
    print('\nConfirm completion with sacct. Only completed runs ranked. Manual evaluation and seed repetitions remain separate. No test data used.')

if __name__=='__main__':main()
