"""Paired six-class model diagnosis on manual vegetation, hard surface and gravel polygons."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import train_pointnet_paired_gravel_v2 as training
from pointnet2_aerial_optimized import PointNet2AerialSSG
from manual_geometry_v1 import read_gpkg, inside_geom, require

NAMES=training.CLASS_NAMES

def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def metrics(y,p):
    cm=np.bincount(y*6+p,minlength=36).reshape(6,6)
    actual,pred=cm.sum(1),cm.sum(0);tp=cm.diagonal();union=actual+pred-tp
    result=dict(n=int(cm.sum()),agreement=float(tp.sum()/cm.sum()) if cm.sum() else None,
                confusion_matrix=cm.tolist(),classes={})
    for k in (2,3,5):
        # Conditional precision/IoU: only the three scored reference classes are covered.
        result['classes'][NAMES[k]]=dict(reference=int(actual[k]),predicted=int(pred[k]),tp=int(tp[k]),
            recall=float(tp[k]/actual[k]) if actual[k] else None,
            precision=float(tp[k]/pred[k]) if pred[k] else None,
            iou=float(tp[k]/union[k]) if union[k] else None,
            f1=float(2*tp[k]/(actual[k]+pred[k])) if actual[k]+pred[k] else None)
    unsealed={0,1,2,5};sealed={3,4}
    b=np.array([[sum(int(cm[i,j]) for i in x for j in y) for y in (unsealed,sealed)] for x in (unsealed,sealed)],dtype=np.int64)
    result['binary_confusion_matrix']=b.tolist()
    result['binary_accuracy']=float(np.trace(b)/b.sum()) if b.sum() else None
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['data-dir','nir-dir','reference','clean-reference','rgb-run','nir-run','output-dir','previous-evaluation']:
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();require(not out.exists(),'Output exists')
    require(torch.cuda.is_available(),'Submit GPU job');torch.set_num_threads(4)
    for protected in [a.data_dir,a.nir_dir,a.reference.parent,a.clean_reference.parent,a.rgb_run,a.nir_run,a.previous_evaluation]:
        protected=protected.resolve()
        require(out!=protected and out not in protected.parents and protected not in out.parents,'Output overlaps input')
    h=training.file_digest
    metadata=json.loads((a.data_dir/'metadata.json').read_text())
    require(metadata.get('complete') is True and metadata['num_features']==10 and metadata['crs']=='EPSG:2056','Wrong RGB data')
    nir_meta=json.loads((a.nir_dir/'metadata.json').read_text())
    require(nir_meta.get('complete') is True and nir_meta.get('test_processed') is False,'Wrong NIR export')
    require(h(a.data_dir/'metadata.json')==nir_meta['source_metadata_sha256'],'RGB metadata changed')
    references=read_gpkg(a.clean_reference,'referenz_eindeutig')
    areas=read_gpkg(a.clean_reference,'untersuchungsquadrate')
    raw=read_gpkg(a.reference,'garten_referenz_pilot_v1__manuelle_referenz')
    gravel=[(r,g) for r,g in raw if (r.get('bemerkung') or '').strip().lower()=='kiesweg']
    require(len(gravel)==5 and all(r['klasse']=='unsealed_surface' for r,g in gravel),'Expected five updated gravel polygons')
    require({str(r['gebiet_id']) for r,g in gravel}=={'7','8'},'Unexpected gravel areas')
    # Preserve the existing cleaned reference, and add only the explicitly amended polygons.
    references=references+gravel
    require(len(areas)==12,'Expected twelve manual tiles')
    manifests={s:rows(a.data_dir/f'{s}_tiles.csv') for s in ('train','val')}
    arrays={};selected=[];inputs=[];nir_values=[];truths=[];reasons=[];unfiltered_truths=[]
    for info,geom in sorted(areas,key=lambda item:int(item[0]['gebiet_id'])):
        gid=str(info['gebiet_id']);coords=np.concatenate([ring for poly in geom for ring in poly])
        lo,hi=coords.min(0),coords.max(0)
        require(np.allclose(hi-lo,[25,25]),'Wrong manual tile size')
        hits=[(s,r) for s,tt in manifests.items() for r in tt if float(r['xmin'])==lo[0] and float(r['ymin'])==lo[1]]
        require(len(hits)==1,f'Area {gid} not uniquely in train/val; test is never loaded')
        split,row=hits[0];idx=int(row['array_index'])
        if split not in arrays:
            require([int(r['array_index']) for r in manifests[split]]==list(range(len(manifests[split]))),'Manifest order mismatch')
            for path,expected in [(a.data_dir/f'{split}_features.npy',nir_meta['splits'][split]['source_features_sha256']),
                                  (a.data_dir/f'{split}_tiles.csv',nir_meta['splits'][split]['tiles_sha256']),
                                  (a.nir_dir/f'{split}_nir.npy',nir_meta['splits'][split]['nir_sha256'])]:
                require(h(path)==expected,f'Input checksum changed: {path}')
            ff=np.load(a.data_dir/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
            nn=np.load(a.nir_dir/f'{split}_nir.npy',mmap_mode='r',allow_pickle=False)
            require(ff.shape==(len(manifests[split]),16384,10) and ff.dtype==np.float32,'Wrong features')
            require(nn.shape==ff.shape[:2] and nn.dtype==np.uint16,'Wrong NIR sidecar')
            arrays[split]=(ff,nn)
        ff,nn=arrays[split];f=ff[idx].copy();n=nn[idx].copy()
        require(np.isfinite(f).all() and ((f[:,:2]>=0)&(f[:,:2]<25)).all(),'Invalid input')
        x=f[:,0].astype(np.float64)+lo[0];y=f[:,1].astype(np.float64)+lo[1]
        masks=np.zeros((16384,6),bool);edge=np.zeros(16384,bool)
        for r,g in references:
            if str(r['gebiet_id'])!=gid:continue
            require(r['klasse'] in NAMES,'Unknown manual class')
            hit,b=inside_geom(x,y,g);masks[:,NAMES.index(r['klasse'])]|=hit;edge|=b
        count=masks.sum(1);truth=np.full(16384,-1,np.int64)
        one=count==1;truth[one]=masks[one].argmax(1)
        reason=np.full(16384,'outside_selected_manual_classes',dtype='U40')
        reason[np.isin(truth,[2,3,5])]='included'
        reason[count>1]='multiple_manual_classes';reason[edge]='polygon_boundary'
        truth[reason!='included']=-1
        unfiltered_truths.append(truth.copy())
        ground=np.isfinite(f[:,2])&(f[:,2]>=-.2)&(f[:,2]<=.3)
        reason[(truth>=0)&~ground]='height_outside_ground_range'
        truth[~ground]=-1
        selected.append(dict(gebiet_id=gid,split=split,array_index=idx,xmin=float(lo[0]),ymin=float(lo[1])))
        inputs.append(f);nir_values.append(n);truths.append(truth);reasons.append(reason)
        print(f'Gebiet {gid}: {split}; evaluated={(truth>=0).sum()}; gravel={(truth==5).sum()}',flush=True)
    features=np.stack(inputs);nir=np.stack(nir_values);truth=np.stack(truths)
    require((truth==5).any(),'No sampled gravel points')
    # Previous predictions cover all sampled points, including previously excluded ones.
    # Validate every identity/coordinate/reference before applying the new shared mask.
    previous_meta_path=a.previous_evaluation/'metadata.json'
    previous_points_path=a.previous_evaluation/'comparison_points.csv'
    previous_meta=json.loads(previous_meta_path.read_text())
    require(previous_meta.get('complete') is True,'Incomplete previous evaluation')
    require(previous_meta['reference_sha256']==h(a.reference) and previous_meta['clean_reference_sha256']==h(a.clean_reference),'Previous manual reference differs')
    require(previous_meta['selected_tiles']==selected,'Manual tile selection differs')
    require(previous_meta['models']['rgb']['epoch']==38 and previous_meta['models']['rgb_nir']['epoch']==43,'Wrong previous models')
    prior_truth=np.stack(unfiltered_truths)
    predictions={name:np.full(truth.shape,-1,np.int64) for name in ('rgb_v1','rgb_nir_v1')}
    seen=np.zeros(truth.shape,bool);gid_to_index={r['gebiet_id']:i for i,r in enumerate(selected)}
    with previous_points_path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            require(row['gebiet_id'] in gid_to_index,'Unknown previous area')
            i=gid_to_index[row['gebiet_id']];j=int(row['sample_point_index']);r=selected[i]
            require(0<=j<16384 and not seen[i,j],'Duplicate/invalid previous point index')
            require(row['split']==r['split'] and int(row['array_index'])==r['array_index'],'Previous point tile differs')
            require(abs(float(row['x_lv95'])-(r['xmin']+float(features[i,j,0])))<1e-6 and abs(float(row['y_lv95'])-(r['ymin']+float(features[i,j,1])))<1e-6,'Previous point XY differs')
            expected=int(prior_truth[i,j])
            require(row['included']==str(int(expected>=0)) and row['manual_class']==(NAMES[expected] if expected>=0 else ''),'Previous inclusion/reference differs')
            for name,column in [('rgb_v1','rgb_predicted_class'),('rgb_nir_v1','rgb_nir_predicted_class')]:
                require(row[column] in NAMES,'Invalid previous predicted class')
                predictions[name][i,j]=NAMES.index(row[column])
            seen[i,j]=True
    require(seen.all(),'Previous points missing')
    provenance={name+'_v1':m for name,m in previous_meta['models'].items()}
    overlay_hash=None
    for name,run,experiment,epoch,channels in [('rgb',a.rgb_run,'paired_gravel_v2',29,7),('rgb_nir',a.nir_run,'paired_gravel_v2',36,8)]:
        cp=run/'best_checkpoint.pth';saved=torch.load(cp,map_location='cpu');cfg=saved['config']
        require(saved['epoch']==epoch and cfg['experiment']==experiment,'Wrong checkpoint')
        require(Path(cfg['data_dir']).resolve()==a.data_dir.resolve(),'Wrong checkpoint data')
        require(cfg['attribute_scaling']==training.ATTRIBUTE_SCALING and cfg['num_classes']==6,'Wrong model settings')
        hashes=json.loads((run/'source_hashes.json').read_text())
        for filename in ['lidar_dataloader.py','pointnet2_aerial_optimized.py']:
            require(h(training.REPO/'src/PointnetPP'/filename)==hashes[filename.replace('.py','_source.py')],'Model/dataloader source changed')
        require(cfg['modality']==name and cfg['model_input_channels']==channels,'Wrong model modality')
        require(h(Path(training.__file__))==hashes['train_pointnet_paired_gravel_v2_source.py'],'Paired trainer source changed')
        current_overlay_hash=h(Path(cfg['overlay_dir'])/'overlay_metadata.json')
        require(current_overlay_hash==cfg['overlay_metadata_sha256'],'Training overlay metadata changed')
        if overlay_hash is None:overlay_hash=current_overlay_hash
        require(current_overlay_hash==overlay_hash,'Models used different labels')
        done=json.loads((run/'completion.json').read_text())
        require(done.get('complete') is True,'Incomplete training run')
        history=rows(run/'history.csv')
        require(int(min(history,key=lambda r:float(r['val_loss']))['epoch'])==epoch,'Checkpoint selection differs')
        if name=='rgb_nir':
            require(Path(cfg['nir_dir']).resolve()==a.nir_dir.resolve() and h(a.nir_dir/'metadata.json')==cfg['nir_metadata_sha256'],'NIR provenance changed')
            require(float(cfg['nir_divisor'])==float(nir_meta['recommended_training_divisor']),'Divisor differs')
        model=PointNet2AerialSSG(num_classes=6,input_channels=channels,use_xyz=True,dropout=cfg['dropout']).cuda()
        model.load_state_dict(saved['model_state_dict'],strict=True);model.eval()
        batch=[]
        for i,f in enumerate(features):
            x=torch.from_numpy(f.copy())
            if name=='rgb_nir':x=torch.cat([x,torch.from_numpy(nir[i].astype(np.float32)).unsqueeze(1)/cfg['nir_divisor']],dim=1)
            x,_=training.ScaleLidarAttributes()(x,None);batch.append(x)
        with torch.no_grad():
            logits=model(torch.stack(batch).cuda())
            require(bool(torch.isfinite(logits).all()),'Invalid logits')
            predictions[name]=logits.argmax(1).cpu().numpy()
        provenance[name]=dict(epoch=epoch,checkpoint=str(cp),sha256=h(cp),config=cfg)
        del model,logits;torch.cuda.empty_cache()
    out.mkdir(parents=True,exist_ok=False);results={};flat=[]
    for group in ['all','train','val']+['gebiet_'+r['gebiet_id'] for r in selected]:
        ids=[i for i,r in enumerate(selected) if group=='all' or group==r['split'] or group=='gebiet_'+r['gebiet_id']]
        if not ids:continue
        y=truth[ids];keep=y>=0;results[group]={}
        for name,pred in predictions.items():
            m=metrics(y[keep],pred[ids][keep]);results[group][name]=m
            for cls,values in m['classes'].items():flat.append(dict(group=group,model=name,n=m['n'],agreement=m['agreement'],binary_accuracy=m['binary_accuracy'],class_name=cls,**values))
            if group in ('train','val'):
                score=m['agreement'];g=m['classes']['unsealed_surface'];rec=g['recall']
                agreement=f'{score:.2%}' if score is not None else 'N/A'
                binary=f"{m['binary_accuracy']:.2%}" if m['binary_accuracy'] is not None else 'N/A'
                print(f"{group} / {name}: n={m['n']}; agreement={agreement}; binary={binary}; gravel n={g['reference']}; gravel recall="+(f'{rec:.2%}' if rec is not None else 'N/A'),flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    with (out/'comparison_points.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['gebiet_id','split','array_index','sample_point_index','x_lv95','y_lv95','height_agl_m','included','exclusion_reason','manual_class','rgb_predicted_class','rgb_nir_predicted_class','previous_rgb_predicted_class','previous_rgb_nir_predicted_class'])
        for i,r in enumerate(selected):
            for j in range(16384):
                t=int(truth[i,j]);pt=features[i,j]
                w.writerow([r['gebiet_id'],r['split'],r['array_index'],j,r['xmin']+float(pt[0]),r['ymin']+float(pt[1]),float(pt[2]),int(t>=0),reasons[i][j],NAMES[t] if t>=0 else '',NAMES[predictions['rgb'][i,j]],NAMES[predictions['rgb_nir'][i,j]],NAMES[predictions['rgb_v1'][i,j]],NAMES[predictions['rgb_nir_v1'][i,j]]])
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    (out/'metadata.json').write_text(json.dumps(dict(complete=True,classes=NAMES,scored_reference_classes=[NAMES[k] for k in (2,3,5)],selected_tiles=selected,models=provenance,reference_sha256=h(a.reference),clean_reference_sha256=h(a.clean_reference),gravel_polygon_ids=[r['fid'] for r,g in gravel],geometry_rule='Existing cleaned reference plus five updated raw gravel polygons; same-class overlaps unioned; cross-class overlaps and boundaries excluded',confusion_order='rows=manual, columns=prediction',test_used=False,height_filter_m=[-.2,.3],previous_evaluation_metadata_sha256=h(previous_meta_path),previous_predictions_sha256=h(previous_points_path),binary_mapping=dict(unsealed=[NAMES[k] for k in (0,1,2,5)],sealed=[NAMES[k] for k in (3,4)]),limitations=['Development diagnosis; training and validation reported separately, not independent test accuracy.','Gravel polygons are in training areas 7 and 8; no manual gravel recall available on validation areas.','Precision/IoU conditional on scored low vegetation, impervious and gravel reference points; false positives outside this subset are not counted.','All six predicted classes retained; no six-class macro score.','Original cleaned reference reused; updated raw labels other than the five gravel polygons are not reinterpreted.','Repeated sampled entries retained; ground height filter [-0.2,0.3] applied identically to all four models; no visibility filter or significance estimates.', 'Does not evaluate the new Kiesplatz polygons used for training; original manual areas only.', 'Old-model predictions reused from previous evaluation, not inferred again; raw point identities and reference masks verified before filtering.']),indent=2)+'\n')
    for src in [Path(__file__),Path(__file__).with_name('manual_geometry_v1.py')]:
        (out/src.name).write_bytes(src.read_bytes())
    print(f'MANUAL PAIRED GRAVEL V2 EVALUATION COMPLETE: {out}',flush=True)

if __name__=='__main__':main()
