"""Score a completed search checkpoint on the frozen ground-filtered manual pilot."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
import train_pointnet_paired_search_gravel_v2 as training
from pointnet2_aerial_optimized import PointNet2AerialSSG


def require(ok,msg):
    if not ok:raise ValueError(msg)


def scores(y,p):
    cm=np.bincount(y*6+p,minlength=36).reshape(6,6)
    groups=({0,1,2,5},{3,4})
    b=np.array([[sum(int(cm[i,j]) for i in x for j in z) for z in groups] for x in groups],dtype=np.int64)
    total=int(b.sum());ious=[]
    for k in (0,1):
        union=int(b[k].sum()+b[:,k].sum()-b[k,k]);ious.append(float(b[k,k]/union) if union else None)
    actual=cm.sum(1);predicted=cm.sum(0)
    return dict(n=total,agreement=float(np.trace(cm)/total) if total else None,
                binary_accuracy=float(np.trace(b)/total) if total else None,
                binary_miou=sum(ious)/2 if all(v is not None for v in ious) else None,
                binary_iou=ious,binary_confusion_matrix=b.tolist(),confusion_matrix=cm.tolist(),
                gravel_n=int(actual[5]),gravel_recall=float(cm[5,5]/actual[5]) if actual[5] else None,
                impervious_recall=float(cm[3,3]/actual[3]) if actual[3] else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['run-dir','manual-reference-evaluation','output-dir']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve()
    require(torch.cuda.is_available(),'Submit GPU job');torch.set_num_threads(4)
    require(not out.exists(),'Output exists')
    h=training.file_digest;run=a.run_dir.resolve()
    done=json.loads((run/'completion.json').read_text());cfg=json.loads((run/'config.json').read_text())['config']
    require(done.get('complete') is True and cfg['experiment']=='paired_search_gravel_v2','Incomplete/wrong search run')
    modality,variant_id,variant=training.search_variant(cfg['search_task'])
    require(cfg['modality']==modality and cfg['search_variant']==variant,'Task/config differs')
    cp=run/'best_checkpoint.pth';saved=torch.load(cp,map_location='cpu')
    require(saved['config']==cfg,'Checkpoint/config differs')
    with (run/'history.csv').open() as f:history=list(csv.DictReader(f))
    epoch=int(min(history,key=lambda r:float(r['val_loss']))['epoch'])
    require(saved['epoch']==epoch,'Checkpoint is not min-loss selection')
    hashes=json.loads((run/'source_hashes.json').read_text())
    for file,key in [(Path(training.__file__),'train_pointnet_paired_search_gravel_v2_source.py'),
                     (training.REPO/'src/PointnetPP/lidar_dataloader.py','lidar_dataloader_source.py'),
                     (training.REPO/'src/PointnetPP/pointnet2_aerial_optimized.py','pointnet2_aerial_optimized_source.py')]:
        require(h(file)==hashes[key],f'Source changed: {key}')
    data=Path(cfg['data_dir']);nir_dir=Path(saved['metadata'].get('nir_export',{}).get('source_dir',''))
    # NIR directory is only used by the RGB+NIR task; RGB receives no NIR features.
    if modality=='rgb_nir':
        nir_dir=Path(cfg['nir_dir']);nir_meta=json.loads((nir_dir/'metadata.json').read_text())
        require(h(nir_dir/'metadata.json')==cfg['nir_metadata_sha256'],'NIR provenance changed')
        require(h(data/'metadata.json')==nir_meta['source_metadata_sha256'],'Feature metadata changed')
    reference=a.manual_reference_evaluation.resolve();rmeta_path=reference/'metadata.json';rpoints=reference/'comparison_points.csv'
    rmeta=json.loads(rmeta_path.read_text())
    require(rmeta.get('complete') is True and rmeta['height_filter_m']==[-.2,.3],'Wrong frozen manual reference')
    require(rmeta['classes']==training.CLASS_NAMES,'Reference classes differ')
    for protected in [run,data,reference]+([nir_dir] if modality=='rgb_nir' else []):
        protected=protected.resolve();require(out!=protected and out not in protected.parents and protected not in out.parents,'Output overlaps input')
    selected=rmeta['selected_tiles'];require(len(selected)==12,'Expected twelve reference tiles')
    inputs=[];truth=np.full((12,16384),-1,np.int64);arrays={}
    for r in selected:
        split=r['split'];require(split in ('train','val'),'Test reference forbidden')
        if split not in arrays:
            # RGB source export metadata is checked via the NIR manifest for NIR tasks;
            # for all tasks source feature hashes are recorded in the training NIR export.
            nir_reference=Path('/cfs/earth/scratch/troxlflo/BA/data/processed/nir_v1_1145813')
            nm=json.loads((nir_reference/'metadata.json').read_text())
            require(h(nir_reference/'metadata.json')==cfg['nir_metadata_sha256'],'Input provenance differs')
            for file,expected in [(data/f'{split}_features.npy',nm['splits'][split]['source_features_sha256']),
                                  (data/f'{split}_tiles.csv',nm['splits'][split]['tiles_sha256'])]:
                require(h(file)==expected,'Source data changed')
            f=np.load(data/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
            with (data/f'{split}_tiles.csv').open() as stream:tiles=list(csv.DictReader(stream))
            n=None
            if modality=='rgb_nir':
                require(h(nir_dir/f'{split}_nir.npy')==nir_meta['splits'][split]['nir_sha256'],'NIR sidecar changed')
                n=np.load(nir_dir/f'{split}_nir.npy',mmap_mode='r',allow_pickle=False)
            arrays[split]=(f,n,tiles)
        f,n,tiles=arrays[split];idx=r['array_index'];t=tiles[idx]
        require(int(t['array_index'])==idx and float(t['xmin'])==r['xmin'] and float(t['ymin'])==r['ymin'],'Manual tile differs')
        x=f[idx].copy();require(x.shape==(16384,10) and np.isfinite(x).all(),'Invalid features')
        inputs.append((x,n[idx].copy() if n is not None else None))
    indices={r['gebiet_id']:i for i,r in enumerate(selected)};seen=np.zeros(truth.shape,bool)
    with rpoints.open(newline='') as f:
        for row in csv.DictReader(f):
            require(row['gebiet_id'] in indices,'Unknown area');i=indices[row['gebiet_id']];j=int(row['sample_point_index']);r=selected[i]
            require(0<=j<16384 and not seen[i,j],'Duplicate/invalid point')
            require(row['split']==r['split'] and int(row['array_index'])==r['array_index'],'Point identity differs')
            x=inputs[i][0][j]
            require(abs(float(row['x_lv95'])-(r['xmin']+float(x[0])))<1e-6 and abs(float(row['y_lv95'])-(r['ymin']+float(x[1])))<1e-6,'Point coordinates differ')
            require(abs(float(row['height_agl_m'])-float(x[2]))<1e-6,'Point height differs')
            if row['included']=='1':
                require(row['manual_class'] in ('low_vegetation','impervious','unsealed_surface') and np.float32(-.2)<=x[2]<=np.float32(.3),'Wrong inclusion mask')
                truth[i,j]=training.CLASS_NAMES.index(row['manual_class'])
            else:require(row['included']=='0','Invalid inclusion flag')
            seen[i,j]=True
    require(seen.all(),'Missing reference points')
    model=PointNet2AerialSSG(num_classes=6,input_channels=cfg['model_input_channels'],use_xyz=True,dropout=cfg['dropout']).cuda()
    model.load_state_dict(saved['model_state_dict'],strict=True);model.eval();batch=[]
    for x,n in inputs:
        t=torch.from_numpy(x.copy())
        if modality=='rgb_nir':t=torch.cat([t,torch.from_numpy(n.astype(np.float32)).unsqueeze(1)/cfg['nir_divisor']],dim=1)
        t,_=training.ScaleLidarAttributes()(t,None);batch.append(t)
    with torch.no_grad():
        logits=model(torch.stack(batch).cuda());require(bool(torch.isfinite(logits).all()),'Invalid logits')
        pred=logits.argmax(1).cpu().numpy()
    results={}
    for group in ['all','train','val']+['gebiet_'+r['gebiet_id'] for r in selected]:
        ids=[i for i,r in enumerate(selected) if group=='all' or group==r['split'] or group=='gebiet_'+r['gebiet_id']]
        if not ids:continue
        y=truth[ids];keep=y>=0;results[group]=scores(y[keep],pred[ids][keep])
    out.mkdir(parents=True,exist_ok=False)
    np.save(out/'manual_tile_predictions.npy',pred.astype(np.uint8))
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    provenance=dict(complete=True,task=cfg['search_task'],modality=modality,variant_id=variant_id,variant=variant,
        epoch=epoch,checkpoint_sha256=h(cp),reference_metadata_sha256=h(rmeta_path),reference_points_sha256=h(rpoints),
        height_filter_m=[-.2,.3],classes=training.CLASS_NAMES,selected_tiles=selected,test_used=False,
        note='Repeated manual validation used for model selection; not independent test accuracy. Gravel references only in training areas.')
    (out/'metadata.json').write_text(json.dumps(provenance,indent=2)+'\n')
    for group in ('train','val'):
        r=results[group];binary=r['binary_accuracy'];rec=r['gravel_recall']
        print(f"{group}: binary="+(f'{binary:.2%}' if binary is not None else 'N/A')+'; gravel recall='+(f'{rec:.2%}' if rec is not None else 'N/A'))
    print(f'MANUAL SEARCH EVALUATION COMPLETE: {out}',flush=True)

if __name__=='__main__':main()
