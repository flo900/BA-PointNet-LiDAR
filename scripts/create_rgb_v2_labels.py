"""Create isolated RGB v2 label-correction pilot; never trains or overwrites inputs."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

NAMES=['water','tree_canopy','low_vegetation','impervious','buildings']
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save_rows(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source-dir','diagnosis-dir','reference','output-dir']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();src=a.source_dir.resolve();out=a.output_dir.resolve()
    require(not out.exists(),'Output exists; choose new path')
    for x in [src,a.diagnosis_dir.resolve(),a.reference.resolve().parent]:
        require(out!=x and x not in out.parents and out not in x.parents,'Output overlaps input directory')
    meta=json.loads((src/'metadata.json').read_text());ev=json.loads((a.diagnosis_dir/'metadata.json').read_text())
    require(meta.get('complete') and meta['num_features']==10,'Expected complete RGB dataset')
    require([meta['classes'][str(i)] for i in range(5)]==NAMES,'Unexpected classes')
    require(ev.get('complete') and digest(a.reference)==ev['reference_sha256'],'Reference differs from diagnosis')
    tiles=rows(src/'train_tiles.csv');features=np.load(src/'train_features.npy',mmap_mode='r',allow_pickle=False);old=np.load(src/'train_labels.npy',mmap_mode='r',allow_pickle=False)
    require(features.shape==(len(tiles),16384,10) and old.shape==(len(tiles),16384),'Unexpected array dimensions')
    require([int(r['array_index']) for r in tiles]==list(range(len(tiles))),'Invalid manifest order')
    index={(float(r['xmin']),float(r['ymin'])):int(r['array_index']) for r in tiles}
    selected={str(r['gebiet_id']):r for r in ev['selected_tiles'] if r['split']=='train'}
    require(len(selected)==9,'Expected nine original training areas')
    changes=[];seen=set()
    for r in rows(a.diagnosis_dir/'comparison_points.csv'):
        if r['split']!='train' or r['included']!='1':continue
        oldname,newname=r['automatic_class'],r['manual_class']
        if oldname not in NAMES[2:4] or newname not in NAMES[2:4] or oldname==newname:continue
        h=float(r['height_agl_m'])
        if not np.isfinite(h) or not -.25<=h<=.25:continue
        gid=str(r['gebiet_id']);require(gid in selected,'Unknown training area')
        area=selected[gid];i=index[(float(area['xmin']),float(area['ymin']))];j=int(r['sample_point_index'])
        require(i==int(area['array_index']) and 0<=j<16384,'Index mismatch')
        require((i,j) not in seen,'Duplicate sampled entry');seen.add((i,j))
        require(int(old[i,j])==NAMES.index(oldname),'Original label mismatch')
        require(abs(float(features[i,j,2])-h)<1e-7,'Height mismatch')
        require(abs(float(features[i,j,0])+float(area['xmin'])-float(r['x_lv95']))<1e-6 and abs(float(features[i,j,1])+float(area['ymin'])-float(r['y_lv95']))<1e-6,'Coordinate mismatch')
        changes.append(dict(gebiet_id=gid,array_index=i,sample_point_index=j,old_label=NAMES.index(oldname),new_label=NAMES.index(newname),old_class=oldname,new_class=newname,height_agl_m=h))
    require(len(changes)==9617,f'Expected 9617 corrections under agreed rule; found {len(changes)}')
    out.mkdir(parents=True,exist_ok=False)
    result=json.loads(json.dumps(meta));result.update(complete=False,source_dir=str(src),source_metadata=meta)
    (out/'metadata.json').write_text(json.dumps(result,indent=2)+'\n')
    hashes={}
    for split in ['train','val','test']:
        for suffix in ['features.npy','labels.npy','tiles.csv']:
            name=f'{split}_{suffix}';print('Kopiere',name,flush=True)
            before=digest(src/name);shutil.copyfile(src/name,out/name)
            require(digest(out/name)==before,'Copy mismatch: '+name);hashes[name]=before
    new=np.load(out/'train_labels.npy',mmap_mode='r+',allow_pickle=False)
    for r in changes:new[r['array_index'],r['sample_point_index']]=r['new_label']
    new.flush()
    changed_tiles={r['array_index'] for r in changes};verified=0;counts=np.zeros(5,np.int64)
    for i in range(len(tiles)):
        expected=old[i].copy()
        if i in changed_tiles:
            for r in changes:
                if r['array_index']==i:expected[r['sample_point_index']]=r['new_label']
        require(np.array_equal(new[i],expected),'Unexpected label change')
        verified+=int((new[i]!=old[i]).sum());cc=np.bincount(new[i],minlength=5);counts+=cc
        if i in changed_tiles:
            for k,n in enumerate(NAMES):
                if 'sampled_'+n in tiles[i]:tiles[i]['sampled_'+n]=str(int(cc[k]))
    require(verified==len(changes),'Correction count mismatch')
    del new
    save_rows(out/'train_tiles.csv',tiles)
    if (src/'split_tiles.csv').exists():
        alltiles=rows(src/'split_tiles.csv')
        for row in alltiles:
            if row['split']=='train':
                updated=tiles[int(row['array_index'])]
                for n in NAMES:
                    if 'sampled_'+n in row:row['sampled_'+n]=updated['sampled_'+n]
        save_rows(out/'split_tiles.csv',alltiles)
    for name,h in hashes.items():
        if name not in ['train_labels.npy','train_tiles.csv']:require(digest(out/name)==h,'Protected output changed: '+name)
    save_rows(out/'label_changes.csv',changes)
    shutil.copyfile(a.reference,out/'manual_reference_used.gpkg');shutil.copyfile(Path(__file__),out/'creation_source.py')
    result['class_counts']['train']=counts.tolist()
    result['label_correction']=dict(version='rgb_v2_labels_v1',changed_sample_entries=verified,changed_train_tiles=len(changed_tiles),height_range_m=[-.25,.25],allowed_original_and_manual_classes=NAMES[2:4],diagnosis_dir=str(a.diagnosis_dir.resolve()),reference_sha256=digest(a.reference),comparison_csv_sha256=digest(a.diagnosis_dir/'comparison_points.csv'),source_sha256=hashes,train_labels_sha256=digest(out/'train_labels.npy'),features_val_test_unchanged=True,rule_note='Manual safe polygons, original training split only. Height is a protective pilot rule, not proof of correctness. Repetitions retained. Original per-tile unsampled counts and nested source_metadata describe original labels; sampled class counts updated. No training, no oversampling.')
    result['complete']=True;(out/'metadata.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'DATENSATZ ERSTELLT: {verified} Labelkorrekturen in {len(changed_tiles)} Training-Tiles',flush=True)
    print('Features sowie Val/Test unveraendert. Noch kein Training.');print(out)
if __name__=='__main__':main()
