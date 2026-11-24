"""Frozen-model diagnosis against manual open-surface reference; no training."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "PointnetPP"))
from pointnet2_aerial_optimized import PointNet2AerialSSG

NAMES = ["water", "tree_canopy", "low_vegetation", "impervious", "buildings"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def predict(checkpoint, metadata, data_dir, features, channels, epoch):
    # Trusted local checkpoints only. No optimiser, backward pass or training.
    saved = torch.load(checkpoint, map_location="cpu")
    require(saved["epoch"] == epoch and saved["config"]["batch_size"] == 24,
            f"Unexpected checkpoint epoch/batch: {checkpoint}")
    require(saved["metadata"] == metadata and
            Path(saved["config"]["data_dir"]).resolve() == data_dir.resolve(),
            "Checkpoint/data mismatch")
    if channels == 7:
        require(saved["config"].get("experiment") == "rgb_v1", "Not RGB-v1 checkpoint")
        hashes = json.loads((checkpoint.parent / "source_hashes.json").read_text())
        require(digest(REPO / "src/PointnetPP/pointnet2_aerial_optimized.py") ==
                hashes["pointnet2_aerial_optimized_source.py"], "RGB model source changed")
    model = PointNet2AerialSSG(num_classes=5, input_channels=channels,
                             use_xyz=True, dropout=saved["config"]["dropout"])
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.cuda().eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(features), 2):
            points = torch.from_numpy(features[start:start+2].copy()).cuda()
            logits = model(points)
            require(tuple(logits.shape) == (len(points), 5, 16384) and
                    bool(torch.isfinite(logits).all()), "Invalid model output")
            chunks.append(logits.argmax(1).cpu().numpy().astype(np.uint8))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(chunks)



import sqlite3
import struct

def decode_geom(blob):
    """Read standard 2D polygon/multipolygon GeoPackage WKB, no GIS dependency."""
    require(blob[:2] == b'GP', 'Invalid GeoPackage geometry')
    env=(blob[3]>>1)&7
    offset=8+{0:0,1:32,2:48,3:48,4:64}[env]
    def read(pos):
        order='<' if blob[pos]==1 else '>'
        kind=struct.unpack_from(order+'I',blob,pos+1)[0];pos+=5
        require(kind in (3,6), 'Expected 2D Polygon/MultiPolygon')
        n=struct.unpack_from(order+'I',blob,pos)[0];pos+=4
        if kind==3:
            rings=[]
            for _ in range(n):
                m=struct.unpack_from(order+'I',blob,pos)[0];pos+=4
                rings.append(np.frombuffer(blob,dtype=order+'f8',count=m*2,offset=pos).reshape(m,2).copy());pos+=m*16
            return [rings],pos
        polygons=[]
        for _ in range(n):
            parts,pos=read(pos);polygons.extend(parts)
        return polygons,pos
    polygons,end=read(offset)
    require(end==len(blob),'Unexpected geometry payload')
    return polygons


def inside_ring(x,y,ring):
    inside=np.zeros(len(x),dtype=bool);boundary=inside.copy()
    for a,b in zip(ring[:-1],ring[1:]):
        dx,dy=b-a;length2=dx*dx+dy*dy
        if length2==0:continue
        t=np.clip(((x-a[0])*dx+(y-a[1])*dy)/length2,0,1)
        boundary |= (x-a[0]-t*dx)**2+(y-a[1]-t*dy)**2 <= 1e-12
        if dy!=0:
            crossing=((a[1]>y)!=(b[1]>y))
            inside ^= crossing & (x < a[0]+(y-a[1])*dx/dy)
    return inside,boundary


def inside_geom(x,y,polygons):
    total=np.zeros(len(x),bool);edge=total.copy()
    for rings in polygons:
        if not rings:continue
        hit,b=inside_ring(x,y,rings[0]);edge|=b
        for ring in rings[1:]:
            hole,b=inside_ring(x,y,ring);hit &= ~hole;edge|=b
        total|=hit
    return total,edge


def read_gpkg(path,layer):
    with sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True) as c:
        c.row_factory=sqlite3.Row
        col,crs=c.execute('SELECT column_name,srs_id FROM gpkg_geometry_columns WHERE table_name=?',(layer,)).fetchone()
        require(crs==2056 and col.isidentifier(),'Invalid reference CRS/column')
        return [(dict(r),decode_geom(r[col])) for r in c.execute('SELECT * FROM '+layer)]


def matrix_result(y,p):
    cm=np.bincount(y*5+p,minlength=25).reshape(5,5)
    return dict(n=int(cm.sum()),accuracy=float(np.trace(cm)/cm.sum()) if cm.sum() else None,
                confusion_matrix=cm.tolist(),
                recall={NAMES[k]:float(cm[k,k]/cm[k].sum()) if cm[k].sum() else None for k in (2,3)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('reference','baseline-data','rgb-data','baseline-checkpoint','rgb-checkpoint','output-dir'):
        parser.add_argument('--'+k,required=True,type=Path)
    a=parser.parse_args();require(not a.output_dir.exists(),'Output already exists')
    for protected in (a.baseline_data,a.rgb_data,a.baseline_checkpoint.parent,a.rgb_checkpoint.parent,a.reference.parent):
        out=a.output_dir.resolve();protected=protected.resolve()
        require(out!=protected and protected not in out.parents and out not in protected.parents,'Output overlaps protected input')
    require(torch.cuda.is_available(),'Submit GPU job');torch.set_num_threads(4)
    metas=[json.loads((p/'metadata.json').read_text()) for p in (a.baseline_data,a.rgb_data)]
    for m,n in zip(metas,(7,10)):
        require(m['complete'] and m['num_features']==n and m['points_per_tile']==16384 and m['crs']=='EPSG:2056','Invalid metadata')
        require([m['classes'][str(i)] for i in range(5)]==NAMES,'Classes differ')
    require(metas[0]['spatial_split']==metas[1]['spatial_split'],'Split differs')
    tables={};arrays={}
    for split in ('train','val','test'):
        tt=[read_rows(d/f'{split}_tiles.csv') for d in (a.baseline_data,a.rgb_data)]
        require(tt[0]==tt[1],'Baseline/RGB tile manifests differ');tables[split]=tt[0]
    areas=read_gpkg(a.reference,'untersuchungsquadrate');refs=read_gpkg(a.reference,'referenz_eindeutig')
    require(len(areas)==12,'Expected 12 areas')
    selected=[];inputs=[[],[]];labels=[];manual=[];reasons=[]
    for info,geom in sorted(areas,key=lambda z:int(z[0]['gebiet_id'])):
        gid=str(info['gebiet_id']);coords=np.concatenate([ring for poly in geom for ring in poly])
        xmin,ymin=coords.min(0);xmax,ymax=coords.max(0)
        require(np.allclose([xmax-xmin,ymax-ymin],[25,25]),'Unexpected area size')
        hits=[(s,r) for s,tt in tables.items() for r in tt if float(r['xmin'])==xmin and float(r['ymin'])==ymin]
        require(len(hits)==1,f'Area {gid}: expected exactly one dataset tile')
        split,row=hits[0];require(split in ('train','val'),'Unexpected test tile in development pilot')
        idx=int(row['array_index']);ff=[];ll=[]
        for k,d in enumerate((a.baseline_data,a.rgb_data)):
            key=(k,split)
            if key not in arrays:
                arrays[key]=(np.load(d/f'{split}_features.npy',mmap_mode='r',allow_pickle=False),np.load(d/f'{split}_labels.npy',mmap_mode='r',allow_pickle=False))
            f,l=arrays[key];require(f.shape==(len(tables[split]),16384,(7,10)[k]) and f.dtype==np.float32,'Invalid feature array')
            require(l.shape==(len(tables[split]),16384) and l.dtype==np.int64,'Invalid label array')
            ff.append(f[idx].copy());ll.append(l[idx].copy())
        require(np.array_equal(ff[0],ff[1][:,:7]) and np.array_equal(ll[0],ll[1]),'Point/label alignment differs')
        require(np.isfinite(ff[1]).all() and np.isin(ll[0],range(5)).all(),'Invalid values')
        require(((ff[0][:,:2]>=0)&(ff[0][:,:2]<25)).all(),'Invalid XY')
        x=ff[0][:,0].astype(np.float64)+xmin;y=ff[0][:,1].astype(np.float64)+ymin
        truth=np.full(16384,-1,dtype=np.int64);edge=np.zeros(16384,bool);matches=np.zeros(16384,int)
        for p,g in refs:
            if str(p['gebiet_id'])!=gid or p['klasse'] not in ('low_vegetation','impervious'):continue
            hit,b=inside_geom(x,y,g);edge|=b;matches+=hit;truth[hit]=NAMES.index(p['klasse'])
        reason=np.full(16384,'outside_selected_manual_classes',dtype='U40')
        reason[truth>=0]='included';reason[edge]='polygon_boundary';reason[matches>1]='multiple_manual_classes'
        truth[reason!='included']=-1
        selected.append(dict(gebiet_id=gid,split=split,array_index=idx,xmin=xmin,ymin=ymin))
        for k in range(2):inputs[k].append(ff[k])
        labels.append(ll[0]);manual.append(truth);reasons.append(reason)
        print(f'Gebiet {gid}: {split}, index={idx}, auswertbar={int((truth>=0).sum())}/16384',flush=True)
    inputs=[np.stack(f) for f in inputs];labels=np.stack(labels);manual=np.stack(manual)
    require((manual>=0).any(),'No eligible points')
    preds=[predict(cp,m,d,f,ch,ep) for cp,m,d,f,ch,ep in zip((a.baseline_checkpoint,a.rgb_checkpoint),metas,(a.baseline_data,a.rgb_data),inputs,(4,7),(43,48))]
    a.output_dir.mkdir(parents=True,exist_ok=False)
    results={};metrics=[]
    for group in ['all','train','val']+[f'gebiet_{r["gebiet_id"]}' for r in selected]:
        ids=[i for i,r in enumerate(selected) if group=='all' or r['split']==group or group==f'gebiet_{r["gebiet_id"]}']
        if not ids:continue
        truth=manual[ids];keep=truth>=0
        result={name:matrix_result(truth[keep],p[ids][keep]) for name,p in zip(('automatic_labels','baseline','rgb'),[labels]+preds)}
        result['paired_rgb_gain_points']=int(((preds[1][ids]==truth)&(preds[0][ids]!=truth)&keep).sum())
        result['paired_baseline_gain_points']=int(((preds[0][ids]==truth)&(preds[1][ids]!=truth)&keep).sum())
        results[group]=result
        for name in ('automatic_labels','baseline','rgb'):
            r=result[name];metrics.append(dict(group=group,method=name,n=r['n'],accuracy=r['accuracy'],recall_low_vegetation=r['recall']['low_vegetation'],recall_impervious=r['recall']['impervious']))
    with (a.output_dir/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    with (a.output_dir/'comparison_points.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['gebiet_id','split','sample_point_index','x_lv95','y_lv95','height_agl_m','included','exclusion_reason','manual_class','automatic_class','baseline_predicted_class','rgb_predicted_class'])
        for i,r in enumerate(selected):
            for j in range(16384):
                t=int(manual[i,j]);w.writerow([r['gebiet_id'],r['split'],j,r['xmin']+float(inputs[0][i,j,0]),r['ymin']+float(inputs[0][i,j,1]),float(inputs[0][i,j,2]),int(t>=0),reasons[i][j],NAMES[t] if t>=0 else '',NAMES[labels[i,j]],NAMES[preds[0][i,j]],NAMES[preds[1][i,j]]])
    (a.output_dir/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    (a.output_dir/'metadata.json').write_text(json.dumps(dict(complete=True,selected_tiles=selected,classes=NAMES,confusion_order='rows=manual,columns=prediction',baseline_epoch=43,rgb_epoch=48,reference_sha256=digest(a.reference),baseline_sha256=digest(a.baseline_checkpoint),rgb_sha256=digest(a.rgb_checkpoint),included=int((manual>=0).sum()),total_sampled_entries=int(manual.size),limitations=['Targeted train/val development pilot, not independent test accuracy.','Reference conditioned on low_vegetation/impervious; all five predicted classes retained. No five-class macro metrics.','No height/visibility filter. Manual open-surface polygons can still contain elevated objects or temporal changes (LiDAR 2024/image 2025).','Repeated sampled entries included. Uncertainty and significance not estimated.','No deduplication or change to model inputs.'],source_script_sha256=digest(Path(__file__))),indent=2)+'\n')
    (a.output_dir/'evaluation_source.py').write_bytes(Path(__file__).read_bytes())
    lines=['MANUELLE REFERENZ: OFFENE GARTENFLAECHEN (DIAGNOSE)']
    for r in metrics:
        if r['group'] in ('all','train','val'):
            lines.append(f"{r['group']} / {r['method']}: n={r['n']}, Uebereinstimmung="+(f"{r['accuracy']:.2%}" if r['accuracy'] is not None else 'nicht auswertbar'))
    lines+=['Keine unabhaengige Testgenauigkeit. Keine Hoehenfilterung. Wiederholungen enthalten.','AUSWERTUNG ERFOLGREICH',str(a.output_dir)]
    text='\n'.join(lines)+'\n';(a.output_dir/'summary.txt').write_text(text);print(text)

if __name__=='__main__':main()
