"""Report best grid parameters per modality on the manual validation development reference."""
import argparse,json
from pathlib import Path
from summarize_paired_search_gravel_v2 import read_run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--array-id',type=int,required=True)
    p.add_argument('--root',type=Path,default=Path('/cfs/earth/scratch/troxlflo/BA'))
    a=p.parse_args();results=[];fingerprints=set()
    for task in range(24):
        run=a.root/'runs'/f'paired_search_gravel_v2_{a.array_id}_{task}'
        qa=a.root/'data/qa'/f'manual_paired_search_v2_{a.array_id}_{task}'
        try:
            automatic,reason=read_run(run,task)
            if automatic is None:print(f'task {task}: {reason}; not ranked');continue
            m=json.loads((qa/'metadata.json').read_text());r=json.loads((qa/'results.json').read_text())
            if (m.get('complete') is not True or m['task']!=task or m['epoch']!=automatic['epoch']
                or m['modality']!=automatic['modality'] or m['variant']!={k:automatic[k] for k in ('impervious_weight','unsealed_weight','max_lr')}
                or m['height_filter_m']!=[-.2,.3]):raise ValueError('Evaluation mismatch')
            if r['val']['binary_accuracy'] is None:raise ValueError('No manual validation points')
            fingerprints.add((m['reference_metadata_sha256'],m['reference_points_sha256'],r['val']['n']))
            results.append((automatic,r))
        except (OSError,ValueError,KeyError,TypeError) as e:print(f'task {task}: manual result missing/inconsistent; not ranked ({type(e).__name__})')
    if len(fingerprints)>1:raise ValueError('Manual reference/mask differs across tasks')
    for modality in ('rgb','rgb_nir'):
        subset=sorted((z for z in results if z[0]['modality']==modality),key=lambda z:(-z[1]['val']['binary_accuracy'],-(z[1]['val']['binary_miou'] or 0),z[0]['task']))
        print(f'\n{modality.upper()}: MANUAL VAL binary accuracy ranking ({len(subset)}/12 completed)')
        for rank,(cfg,r) in enumerate(subset,1):
            v=r['val'];t=r['train'];rec=t['gravel_recall']
            print(f"{rank:2}. task={cfg['task']:2} epoch={cfg['epoch']:2} impw={cfg['impervious_weight']} unsealedw={cfg['unsealed_weight']} lr={cfg['max_lr']} VAL binary={v['binary_accuracy']:.2%} binary mIoU={v['binary_miou']:.2%} TRAIN gravel recall="+(f'{rec:.2%}' if rec is not None else 'N/A'))
        if subset:
            cfg,r=subset[0];label='BEST IN COMPLETE GRID' if len(subset)==12 else 'PROVISIONAL BEST (GRID INCOMPLETE)'
            print(f"{label}: task {cfg['task']}, impervious weight {cfg['impervious_weight']}, unsealed weight {cfg['unsealed_weight']}, max_lr {cfg['max_lr']}")
    print('\nManual validation used for selection: development result, not independent test accuracy. Gravel references are training-only; seed stability not established.')

if __name__=='__main__':main()
