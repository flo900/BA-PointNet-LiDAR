"""Extend the existing six-class overlay on training gravel only. No feature or test writes."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import manual_geometry_v1 as geometry_utils
from manual_geometry_v1 import read_gpkg,inside_geom,require

NAMES=['water','tree_canopy','low_vegetation','impervious','buildings','unsealed_surface']

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source-dir','previous-overlay','reference','output-dir']:
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();src=a.source_dir.resolve();prev=a.previous_overlay.resolve();out=a.output_dir.resolve()
    require(not out.exists(),'Output already exists')
    for protected in [src,prev,a.reference.resolve().parent]:
        require(out!=protected and out not in protected.parents and protected not in out.parents,'Output overlaps input')
    meta=json.loads((src/'metadata.json').read_text())
    require(meta.get('complete') is True and meta['num_features']==10 and meta['num_classes']==5 and meta['crs']=='EPSG:2056','Expected original RGB dataset')
    previous=json.loads((prev/'overlay_metadata.json').read_text())
    require(previous.get('complete') is True and Path(previous['source_dir']).resolve()==src,'Wrong previous overlay')
    require([previous['classes'][str(i)] for i in range(6)]==NAMES,'Class order differs')
    reference_hash=digest(a.reference);previous_meta_hash=digest(prev/'overlay_metadata.json')
    polygons=read_gpkg(a.reference,'Kiesplatz');safe=[];excluded=[]
    for r,g in polygons:
        require(r['Klasse']=='unsealed_surface','Unexpected reference class')
        quality=(r.get('Beurteilung') or '').strip().lower()
        require(quality in ('sicher','naja'),'Unknown assessment')
        if quality!='sicher':excluded.append(r['fid']);continue
        coords=np.concatenate([ring for poly in g for ring in poly])
        require(np.isfinite(coords).all(),'Invalid coordinates')
        safe.append((r['fid'],g,coords.min(0),coords.max(0)))
    require(len(safe)>0,'No safe polygons')
    report=dict(complete=False,kind='label_overlay_not_standalone_dataset',version='gravel_labels_v2',
                classes=dict(enumerate(NAMES)),source_dir=str(src),previous_overlay_dir=str(prev),
                previous_overlay_metadata_sha256=previous_meta_hash,reference_sha256=reference_hash,
                accepted_polygon_ids=[r[0] for r in safe],excluded_polygon_ids=excluded,
                rule='TRAIN only; safe Kiesplatz polygon interior; finite -0.2 <= height_agl <= 0.3; previous label 2 or 3 ->5; polygon boundaries excluded; other labels preserved',
                validation_policy='byte-identical copy of previous overlay',test_used=False,splits={})
    # Verify all label inputs before creating any output.
    for split in ('train','val'):
        checks=previous['splits'][split]
        for path,key in [(src/f'{split}_labels.npy','source_labels_sha256'),
                         (prev/f'{split}_labels.npy','output_labels_sha256'),
                         (src/f'{split}_tiles.csv','manifest_sha256')]:
            require(digest(path)==checks[key],f'Previous overlay/input changed: {path}')
    out.mkdir(parents=True,exist_ok=False)
    (out/'overlay_metadata.json').write_text(json.dumps(report,indent=2)+'\n')
    original=np.load(src/'train_labels.npy',mmap_mode='r',allow_pickle=False)
    old=np.load(prev/'train_labels.npy',mmap_mode='r',allow_pickle=False)
    features=np.load(src/'train_features.npy',mmap_mode='r',allow_pickle=False)
    with (src/'train_tiles.csv').open(newline='') as f:tiles=list(csv.DictReader(f))
    require(features.shape==(len(tiles),16384,10) and features.dtype==np.float32,'Unexpected features')
    require(original.shape==old.shape==features.shape[:2] and old.dtype==original.dtype==np.int64,'Unexpected labels')
    require([int(t['array_index']) for t in tiles]==list(range(len(tiles))),'Tile order differs')
    target=np.lib.format.open_memmap(out/'train_labels.npy',mode='w+',dtype=np.int64,shape=old.shape)
    counts=np.zeros(6,np.int64);transitions=np.zeros(6,np.int64);added=0;changed_tiles=0;cumulative=0;cumtiles=0
    with (out/'additional_label_changes.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['array_index','sample_point_index','x_lv95','y_lv95','height_agl_m','previous_label','new_label'])
        for i,t in enumerate(tiles):
            labels=old[i].copy();require(np.isin(labels,range(6)).all(),'Invalid previous labels')
            x0,y0=float(t['xmin']),float(t['ymin']);mask=np.zeros(16384,bool)
            candidates=[g for fid,g,lo,hi in safe if x0<hi[0] and x0+25>lo[0] and y0<hi[1] and y0+25>lo[1]]
            if candidates:
                ftr=features[i];xy=ftr[:,:2].astype(np.float64)
                require(np.isfinite(xy).all() and ((xy>=0)&(xy<25)).all(),'Invalid XY')
                height=ftr[:,2];ground=np.isfinite(height)&(height>=-.2)&(height<=.3)
                inside=np.zeros(16384,bool);boundary=inside.copy()
                for g in candidates:
                    hit,edge=inside_geom(xy[:,0]+x0,xy[:,1]+y0,g);inside|=hit;boundary|=edge
                mask=inside&~boundary&ground&np.isin(labels,[2,3])
                for j in np.flatnonzero(mask):w.writerow([i,int(j),x0+xy[j,0],y0+xy[j,1],float(height[j]),int(labels[j]),5])
            transitions+=np.bincount(labels[mask],minlength=6);labels[mask]=5;target[i]=labels
            require(np.array_equal(target[i],labels),'Write verification failed')
            require(np.array_equal(labels[~mask],old[i][~mask]),'Unexpected changes')
            cumulative_mask=labels!=original[i]
            require(((labels[cumulative_mask]==5)&np.isin(original[i][cumulative_mask],[2,3])).all(),'Unexpected cumulative transition')
            added+=int(mask.sum());changed_tiles+=int(mask.any());cumulative+=int(cumulative_mask.sum());cumtiles+=int(cumulative_mask.any())
            counts+=np.bincount(labels,minlength=6)
    target.flush();del target
    # Read the persisted array and independently verify added transition count.
    saved=np.load(out/'train_labels.npy',mmap_mode='r',allow_pickle=False)
    actual_added=sum(int((saved[i]!=old[i]).sum()) for i in range(len(old)))
    require(actual_added==added,'Persisted added count differs')
    report['splits']['train']=dict(changed_entries=cumulative,changed_tiles=cumtiles,class_counts=counts.tolist(),
        source_labels_sha256=digest(src/'train_labels.npy'),output_labels_sha256=digest(out/'train_labels.npy'),
        manifest_sha256=digest(src/'train_tiles.csv'),source_features_sha256=digest(src/'train_features.npy'),
        additional_changed_entries=added,additional_changed_tiles=changed_tiles,additional_from_class_counts=transitions.tolist())
    shutil.copyfile(prev/'val_labels.npy',out/'val_labels.npy')
    require(digest(out/'val_labels.npy')==previous['splits']['val']['output_labels_sha256'],'Validation labels differ')
    report['splits']['val']=dict(previous['splits']['val'],additional_changed_entries=0,additional_changed_tiles=0)
    for split in ('train','val'):
        require(digest(prev/f'{split}_labels.npy')==previous['splits'][split]['output_labels_sha256'],'Previous overlay changed')
        require(digest(src/f'{split}_labels.npy')==previous['splits'][split]['source_labels_sha256'],'Original labels changed')
    require(digest(a.reference)==reference_hash and digest(prev/'overlay_metadata.json')==previous_meta_hash,'Provenance input changed')
    shutil.copyfile(a.reference,out/'gravel_reference_used.gpkg')
    for file in [Path(__file__),Path(geometry_utils.__file__)]:shutil.copyfile(file,out/file.name)
    report['complete']=True;(out/'overlay_metadata.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'TRAIN: {added:,} additional entries relabelled in {changed_tiles} tiles',flush=True)
    print('Additional old classes:',dict(zip(NAMES,map(int,transitions))),flush=True)
    print(f'Cumulative original-to-overlay changes: {cumulative:,}',flush=True)
    print('VAL: byte-identical to v1; TEST: not loaded; no training performed',flush=True)
    print(f'GRAVEL LABEL OVERLAY COMPLETE: {out}',flush=True)

if __name__=='__main__':main()
