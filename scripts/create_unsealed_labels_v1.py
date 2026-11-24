"""Create a train/val label overlay. Features and original labels remain untouched."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
import geopandas as gpd
import numpy as np
from shapely.geometry import box,Point
from shapely.ops import unary_union
from shapely.prepared import prep
try:
    from shapely import intersects_xy
except ImportError:
    intersects_xy=None
NAMES=['water','tree_canopy','low_vegetation','impervious','buildings','unsealed_surface']
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def inside(g,x,y):
    if intersects_xy is not None:return intersects_xy(g,x,y)
    pg=prep(g)
    return np.array([pg.covers(Point(float(a),float(b))) for a,b in zip(x,y)],bool)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source-dir','buffer','output-dir']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--layer',default='buffered');a=p.parse_args()
    src=a.source_dir.resolve();out=a.output_dir.resolve()
    require(not out.exists(),'Output exists')
    require(src!=out and src not in out.parents and out not in src.parents,'Overlapping source/output')
    require(a.buffer.resolve()!=out and out not in a.buffer.resolve().parents,'Output contains input buffer')
    meta=json.loads((src/'metadata.json').read_text())
    require(meta['num_features']==10 and meta['num_classes']==5,'Expected original five-class RGB dataset')
    require([meta['classes'][str(i)] for i in range(5)]==NAMES[:5],'Unexpected class order')
    buffer_hash=digest(a.buffer)
    roads=gpd.read_file(a.buffer,layer=a.layer)
    require(roads.crs is not None and roads.crs.to_epsg()==2056,'Expected EPSG:2056')
    roads=roads[(roads.BELAGSART=='Natur') & (roads.KUNSTBAUTE=='Keine')].copy()
    require(len(roads)>0 and roads.geometry.notna().all() and not roads.is_empty.any() and roads.is_valid.all(),'Invalid/empty nature buffers')
    g=unary_union(roads.geometry);pg=prep(g)
    out.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,kind='label_overlay_not_standalone_dataset',classes=dict(enumerate(NAMES)),source_dir=str(src),buffer_sha256=buffer_hash,layer=a.layer,rule='Natur, Keine; existing label 3; -0.2 <= height_agl <= 0.3; polygon covers XY',splits={},test_used=False)
    (out/'overlay_metadata.json').write_text(json.dumps(report,indent=2))
    with (out/'label_changes.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['split','array_index','sample_point_index','x_lv95','y_lv95','height_agl_m','old_label','new_label'])
        for split in ['train','val']:
            with (src/f'{split}_tiles.csv').open() as stream:tiles=list(csv.DictReader(stream))
            x=np.load(src/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
            old=np.load(src/f'{split}_labels.npy',mmap_mode='r',allow_pickle=False)
            require(x.shape==(len(tiles),16384,10) and old.shape==x.shape[:2] and old.dtype==np.int64,'Unexpected arrays')
            require([int(t['array_index']) for t in tiles]==list(range(len(tiles))),'Manifest order differs')
            src_hash=digest(src/f'{split}_labels.npy')
            new=np.lib.format.open_memmap(out/f'{split}_labels.npy',mode='w+',dtype=old.dtype,shape=old.shape)
            counts=np.zeros(6,np.int64);changed=0;changed_tiles=0
            for i,t in enumerate(tiles):
                labels=old[i].copy();require(bool(((labels>=0)&(labels<5)).all()),'Unexpected original labels')
                xmin,ymin=float(t['xmin']),float(t['ymin']);mask=np.zeros(len(labels),bool)
                if pg.intersects(box(xmin,ymin,xmin+25,ymin+25)):
                    h=x[i,:,2];candidate=(labels==3)&np.isfinite(h)&(h>=-.2)&(h<=.3)
                    idx=np.flatnonzero(candidate)
                    xx=x[i,idx,0].astype(np.float64)+xmin;yy=x[i,idx,1].astype(np.float64)+ymin
                    chosen=idx[inside(g,xx,yy)];mask[chosen]=True
                    for j in chosen:writer.writerow([split,i,int(j),float(x[i,j,0])+xmin,float(x[i,j,1])+ymin,float(h[j]),3,5])
                labels[mask]=5;new[i]=labels
                require(np.array_equal(labels[~mask],old[i][~mask]),'Unexpected changes')
                changed+=int(mask.sum());changed_tiles+=int(mask.any());counts+=np.bincount(labels,minlength=6)
            new.flush();del new
            require(digest(src/f'{split}_labels.npy')==src_hash,'Source changed during operation')
            report['splits'][split]=dict(changed_entries=changed,changed_tiles=changed_tiles,class_counts=counts.tolist(),source_labels_sha256=src_hash,output_labels_sha256=digest(out/f'{split}_labels.npy'),manifest_sha256=digest(src/f'{split}_tiles.csv'))
            print(f'{split}: {changed:,} entries relabelled in {changed_tiles} tiles',flush=True)
    require(digest(a.buffer)==buffer_hash,'Buffer changed')
    shutil.copyfile(a.buffer,out/'buffer_used.gpkg');shutil.copyfile(Path(__file__),out/'creation_source.py')
    report['complete']=True;(out/'overlay_metadata.json').write_text(json.dumps(report,indent=2))
    print('OVERLAY COMPLETE; no training or test processing. Original RGB features remain in source dataset.');print(out)
if __name__=='__main__':main()
