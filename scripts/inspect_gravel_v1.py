"""Read-only gravel polygon diagnosis. Never opens test feature/label arrays."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from manual_geometry_v1 import read_gpkg,inside_geom,require

NAMES=['water','tree_canopy','low_vegetation','impervious','buildings','unsealed_surface']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--overlay-dir',type=Path,required=True)
    a=p.parse_args()
    polygons=read_gpkg(a.reference,'Kiesplatz')
    require(len(polygons)>0,'No polygons')
    prepared=[]
    for r,g in polygons:
        require(r['Klasse']=='unsealed_surface','Unexpected class')
        coords=np.concatenate([ring for poly in g for ring in poly])
        require(np.isfinite(coords).all(),'Invalid geometry coordinates')
        quality=(r.get('Beurteilung') or '').strip().lower()
        require(quality in ('sicher','naja'),'Unknown assessment; inspect before use')
        prepared.append((r,g,coords.min(0),coords.max(0)))
    for split in ('train','val','test'):
        with (a.data_dir/f'{split}_tiles.csv').open(newline='') as f:tiles=list(csv.DictReader(f))
        require([int(r['array_index']) for r in tiles]==list(range(len(tiles))),'Tile ordering differs')
        candidates={}
        for r,g,lo,hi in prepared:
            candidates[r['fid']]=[t for t in tiles if float(t['xmin'])<hi[0] and float(t['xmin'])+25>lo[0] and float(t['ymin'])<hi[1] and float(t['ymin'])+25>lo[1]]
        print(f'\n{split.upper()}',flush=True)
        if split=='test':
            for r,g,lo,hi in prepared:
                print(f"  FID {r['fid']} ({r['Beurteilung']}): {len(candidates[r['fid']])} bounding-box candidate tiles; no points loaded")
            continue
        features=np.load(a.data_dir/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
        original=np.load(a.data_dir/f'{split}_labels.npy',mmap_mode='r',allow_pickle=False)
        overlay=np.load(a.overlay_dir/f'{split}_labels.npy',mmap_mode='r',allow_pickle=False)
        require(features.shape==(len(tiles),16384,10) and features.dtype==np.float32,'Unexpected features')
        require(overlay.shape==original.shape==features.shape[:2],'Labels not aligned')
        totals={r['fid']:dict(tiles=0,all=0,ground=0,boundary=0,excluded_height=0,
                            original=np.zeros(5,np.int64),current=np.zeros(6,np.int64)) for r,g,lo,hi in prepared}
        union_count=0;union_tiles=0
        candidate_ids={r['fid']:{int(t['array_index']) for t in candidates[r['fid']]} for r,g,lo,hi in prepared}
        for idx in sorted(set().union(*candidate_ids.values())):
            t=tiles[idx];f=features[idx]
            xy=f[:,:2].astype(np.float64)
            require(np.isfinite(xy).all() and ((xy>=0)&(xy<25)).all(),'Unexpected XY')
            x=xy[:,0]+float(t['xmin']);y=xy[:,1]+float(t['ymin'])
            near=np.isfinite(f[:,2])&(f[:,2]>=-.2)&(f[:,2]<=.3)
            safe_union=np.zeros(len(f),bool)
            for r,g,lo,hi in prepared:
                fid=r['fid']
                if idx not in candidate_ids[fid]:continue
                hit,edge=inside_geom(x,y,g);inside=hit&~edge;keep=inside&near
                s=totals[fid];s['tiles']+=int(inside.any());s['all']+=int(inside.sum())
                s['ground']+=int(keep.sum());s['boundary']+=int(edge.sum());s['excluded_height']+=int((inside&~near).sum())
                require(np.isin(original[idx,keep],range(5)).all() and np.isin(overlay[idx,keep],range(6)).all(),'Invalid labels')
                s['original']+=np.bincount(original[idx,keep],minlength=5)
                s['current']+=np.bincount(overlay[idx,keep],minlength=6)
                if r['Beurteilung'].strip().lower()=='sicher':safe_union|=keep
            union_count+=int(safe_union.sum());union_tiles+=int(safe_union.any())
        for r,g,lo,hi in prepared:
            s=totals[r['fid']]
            print(f"  FID {r['fid']} ({r['Beurteilung']}): tiles={s['tiles']}; all heights={s['all']}; ground={s['ground']}; height excluded={s['excluded_height']}; boundary excluded={s['boundary']}")
            print('    Original:',dict(zip(NAMES[:5],map(int,s['original']))))
            print('    Current overlay:',dict(zip(NAMES,map(int,s['current']))))
        print(f'SAFE POLYGON UNION: {union_count} ground sampled entries in {union_tiles} tiles; polygon overlaps counted once',flush=True)
    print('\nREAD-ONLY CHECK COMPLETE. No labels changed. Sample repetitions retained. Ground filter [-0.20,0.30] m; invalid heights excluded. Test reports bounding-box candidates only.',flush=True)

if __name__=='__main__':main()
