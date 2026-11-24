"""Frozen six-class validation diagnosis; export deliberately selected error examples."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
import torch
import train_pointnet_rgb_unsealed6_v1 as training
from pointnet2_aerial_optimized import PointNet2AerialSSG


def require(ok, msg):
    if not ok: raise ValueError(msg)


def select_examples(stats):
    selected = {}
    for field, reason in [('fn','missed_reference'), ('fp','additional_predictions'), ('tp','correct_reference')]:
        candidates = sorted(stats, key=lambda row: (-row[field],row['array_index']))
        for row in [r for r in candidates if r[field] > 0][:2]:
            selected.setdefault(row['array_index'], []).append(reason)
    return selected


def status(truth,pred):
    if truth==5: return 'unsealed_correct' if pred==5 else 'unsealed_missed'
    return 'unsealed_additional' if pred==5 else 'other'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['data-dir','overlay-dir','checkpoint','output-dir']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();require(torch.cuda.is_available(),'GPU job required')
    out=a.output_dir.resolve();require(not out.exists(),'Output exists')
    for protected in [a.data_dir.resolve(),a.overlay_dir.resolve(),a.checkpoint.resolve().parent]:
        require(out!=protected and out not in protected.parents and protected not in out.parents,'Output overlaps input')
    saved=torch.load(a.checkpoint,map_location='cpu');cfg=saved['config']
    require(cfg['experiment']=='rgb_unsealed6_v1' and saved['epoch']==38,'Expected pilot checkpoint epoch 38')
    require(Path(cfg['data_dir']).resolve()==a.data_dir.resolve() and Path(cfg['overlay_dir']).resolve()==a.overlay_dir.resolve(),'Input paths differ from training')
    require(cfg['attribute_scaling']==training.ATTRIBUTE_SCALING,'Scaling differs')
    h=training.file_digest
    hashes=json.loads((a.checkpoint.parent/'source_hashes.json').read_text())
    for path,key in [(Path(training.__file__),'train_pointnet_rgb_unsealed6_v1_source.py'),(training.REPO/'src/PointnetPP/pointnet2_aerial_optimized.py','pointnet2_aerial_optimized_source.py')]:
        require(h(path)==hashes[key],f'Source differs: {key}')
    checkpoint_hash=h(a.checkpoint)
    require(h(a.overlay_dir/'overlay_metadata.json')==cfg['overlay_metadata_sha256'],'Overlay metadata changed')
    overlay=json.loads((a.overlay_dir/'overlay_metadata.json').read_text());checks=overlay['splits']['val']
    for path,key in [(a.overlay_dir/'val_labels.npy','output_labels_sha256'),(a.data_dir/'val_labels.npy','source_labels_sha256'),(a.data_dir/'val_tiles.csv','manifest_sha256')]:
        require(h(path)==checks[key],f'Input changed: {path}')
    features=np.load(a.data_dir/'val_features.npy',mmap_mode='r',allow_pickle=False)
    labels=np.load(a.overlay_dir/'val_labels.npy',mmap_mode='r',allow_pickle=False)
    old=np.load(a.data_dir/'val_labels.npy',mmap_mode='r',allow_pickle=False)
    with (a.data_dir/'val_tiles.csv').open() as f:tiles=list(csv.DictReader(f))
    require(features.shape==(len(tiles),16384,10) and labels.shape==features.shape[:2],'Wrong shape')
    require([int(t['array_index']) for t in tiles]==list(range(len(tiles))),'Manifest order differs')
    model=PointNet2AerialSSG(num_classes=6,input_channels=7,use_xyz=True,dropout=cfg['dropout']).cuda()
    model.load_state_dict(saved['model_state_dict'],strict=True);model.eval()
    transform=training.ScaleLidarAttributes();predictions=np.empty(labels.shape,np.int8);stats=[];cm=np.zeros((6,6),np.int64)
    with torch.no_grad():
        for start in range(0,len(tiles),24):
            stop=min(start+24,len(tiles))
            batch=[]
            for i in range(start,stop):
                x=torch.from_numpy(features[i].copy());x,_=transform(x,None);batch.append(x)
            logits=model(torch.stack(batch).cuda());require(bool(torch.isfinite(logits).all()),'Invalid logits')
            pred=logits.argmax(1).cpu().numpy();predictions[start:stop]=pred
            truth=np.asarray(labels[start:stop]);cm+=np.bincount((truth*6+pred).ravel(),minlength=36).reshape(6,6)
            print(f'Validation {stop}/{len(tiles)}',flush=True)
    for i in range(len(tiles)):
        y=labels[i];q=predictions[i]
        stats.append(dict(array_index=i,reference_unsealed=int((y==5).sum()),predicted_unsealed=int((q==5).sum()),tp=int(((y==5)&(q==5)).sum()),fn=int(((y==5)&(q!=5)).sum()),fp=int(((y!=5)&(q==5)).sum())))
    selected=select_examples(stats);out.mkdir(parents=True,exist_ok=False)
    with (out/'tile_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    names=training.CLASS_NAMES
    with (out/'qgis_points.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['array_index','sample_point_index','x_lv95','y_lv95','height_agl_m','original_class','reference_class','predicted_class','diagnosis','selection_reason'])
        for i,reasons in selected.items():
            t=tiles[i];xmin,ymin=float(t['xmin']),float(t['ymin'])
            for j in range(features.shape[1]):
                truth,pred=int(labels[i,j]),int(predictions[i,j]);pt=features[i,j]
                w.writerow([i,j,xmin+float(pt[0]),ymin+float(pt[1]),float(pt[2]),names[int(old[i,j])],names[truth],names[pred],status(truth,pred),'|'.join(reasons)])
    geoms=[]
    for i,reasons in selected.items():
        t=tiles[i];x,y=float(t['xmin']),float(t['ymin'])
        geoms.append(dict(type='Feature',properties=dict(stats[i],selection_reason='|'.join(reasons)),geometry=dict(type='Polygon',coordinates=[[[x,y],[x+25,y],[x+25,y+25],[x,y+25],[x,y]]])))
    (out/'qgis_tiles.geojson').write_text(json.dumps(dict(type='FeatureCollection',crs=dict(type='name',properties=dict(name='urn:ogc:def:crs:EPSG::2056')),features=geoms)))
    tp=int(cm[5,5]);actual=int(cm[5].sum());predicted=int(cm[:,5].sum());union=actual+predicted-tp
    result=dict(confusion_matrix=cm.tolist(),classes=names,unsealed=dict(reference=actual,predicted=predicted,tp=tp,recall=tp/actual if actual else None,precision=tp/predicted if predicted else None,iou=tp/union if union else None))
    (out/'results.json').write_text(json.dumps(result,indent=2))
    shutil.copyfile(Path(__file__),out/'export_source.py')
    require(h(a.checkpoint)==checkpoint_hash,'Checkpoint changed')
    (out/'metadata.json').write_text(json.dumps(dict(complete=True,checkpoint_sha256=checkpoint_hash,checkpoint_epoch=saved['epoch'],selected_tiles={str(i):r for i,r in selected.items()},selection='Two highest FN, FP and TP validation tiles, deduplicated; deliberately nonrepresentative examples',crs='EPSG:2056',sample_repetitions_retained=True,test_used=False,arguments={k:str(v) for k,v in vars(a).items()}),indent=2))
    print(json.dumps(result['unsealed'],indent=2),flush=True)
    print(f'EXPORT COMPLETE: {len(selected)} selected tiles; {out}',flush=True)
if __name__=='__main__':main()
