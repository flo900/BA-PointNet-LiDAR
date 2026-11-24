"""Freeze manual test-point masks. No model, training, label edits or predictions."""
import argparse,csv,hashlib,json,sqlite3
from pathlib import Path
import numpy as np
from manual_geometry_test_v1 import read_gpkg,inside_geom,require

NAMES=['water','tree_canopy','low_vegetation','impervious','buildings','unsealed_surface']
def h(p):
 d=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
 return d.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--reference',type=Path,required=True);p.add_argument('--data-dir',type=Path,required=True)
 p.add_argument('--nir-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
 a=p.parse_args();out=a.output_dir.resolve();require(not out.exists(),'Output exists')
 expected=json.loads(Path(__file__).with_name('test_reference_contract_v1.json').read_text())
 require(h(a.reference)==expected['reference_sha256'],'Reference differs from reviewed file')
 with sqlite3.connect('file:'+str(a.reference.resolve())+'?mode=ro',uri=True) as c:
  layers=list(c.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'"));require(len(layers)==1,'Expected one layer')
 refs=read_gpkg(a.reference,layers[0][0]);groups=sorted({r['gebiet_id'] for r,g in refs},key=int)
 require(len(groups)==20,'Expected twenty areas')
 require(all(r['klasse'] in NAMES+['nicht zugeordnet'] for r,g in refs),'Unknown class')
 meta=json.loads((a.data_dir/'metadata.json').read_text());require(meta['split_sizes']['test']==896,'Unexpected split')
 with (a.data_dir/'test_tiles.csv').open() as f:tiles=list(csv.DictReader(f))
 features=np.load(a.data_dir/'test_features.npy',mmap_mode='r',allow_pickle=False)
 require(features.shape==(896,16384,10) and features.dtype==np.float32,'Wrong test feature array')
 # Bind current test inputs to the original RGB export verification.
 verify=meta['verification']['test'];require(h(a.data_dir/'test_tiles.csv')==verify['test_tiles.csv_sha256'],'Test manifest changed')
 lookup={(float(t['xmin']),float(t['ymin'])):t for t in tiles}
 masks=[];selections=[];seen=set()
 for gid in groups:
  parts=[(r,g) for r,g in refs if r['gebiet_id']==gid]
  xy=np.vstack([ring for r,g in parts for poly in g for ring in poly]);lo=xy.min(0);hi=xy.max(0)
  centre=(lo+hi)/2;origin=tuple(float(np.floor(v/25)*25) for v in centre)
  require(origin in lookup,f'Area {gid}: inferred tile is not in TEST manifest; do not substitute TRAIN/VAL')
  require(origin not in seen,'Two areas assigned to same tile; review IDs');seen.add(origin)
  row=lookup[origin];idx=int(row['array_index']);f=features[idx].copy()
  require(np.isfinite(f).all(),'Nonfinite source features')
  require(((f[:,:2]>=0)&(f[:,:2]<25)).all(),'Unexpected local coordinates')
  x=origin[0]+f[:,0].astype(np.float64);y=origin[1]+f[:,1].astype(np.float64)
  votes=np.zeros((16384,6),bool);unknown=np.zeros(16384,bool);boundary=unknown.copy()
  for r,g in refs:
   hit,edge=inside_geom(x,y,g);boundary|=edge
   if r['klasse']=='nicht zugeordnet':unknown|=hit
   else:votes[:,NAMES.index(r['klasse'])]|=hit
  conflict=votes.sum(1)>1;assigned=votes.sum(1)==1
  ground=(f[:,2]>=np.float32(-.2))&(f[:,2]<=np.float32(.3))
  cls=votes.argmax(1)
  included=assigned&~unknown&~boundary&~conflict
  truth=np.full(16384,-1,np.int8);truth[included]=cls[included]
  require(included.any(),f'Area {gid}: no evaluable points')
  masks.append(truth)
  counts={name:int(np.sum(included&(cls==k))) for k,name in enumerate(NAMES)}
  outside=max(origin[0]-lo[0],origin[1]-lo[1],hi[0]-origin[0]-25,hi[1]-origin[1]-25,0)
  require(outside<10,f'Area {gid} extends too far outside inferred tile; review before proceeding')
  selections.append({'gebiet_id':gid,'split':'test','array_index':idx,'xmin':origin[0],'ymin':origin[1],
   'inference_rule':'bbox centre selects containing 25 m tile; must exist in test manifest',
   'polygon_overshoot_m':float(outside),'source_tile_sha256':hashlib.sha256(f.tobytes()).hexdigest(),
   'n_scored':int(included.sum()),'class_counts':counts,'unknown_points':int(unknown.sum()),
   'conflict_points':int(conflict.sum()),'boundary_points':int(boundary.sum()),
   'height_excluded_assigned':0,
   'assigned_points_outside_previous_ground_range':int((assigned&~ground).sum()),
   'ground_counts_before_exclusions':{name:int(np.sum(votes[:,k]&ground)) for k,name in enumerate(NAMES)}})
  print(f"Gebiet {gid}: TEST tile {idx}; scored={included.sum()}; classes={counts}",flush=True)
 for protected in [a.data_dir,a.reference.parent,a.nir_dir]:
  protected=protected.resolve();require(out!=protected and out not in protected.parents and protected not in out.parents,'Output overlaps inputs')
 out.mkdir(parents=True,exist_ok=False)
 np.savez_compressed(out/'manual_test_masks.npz',labels=np.stack(masks),indices=np.array([r['array_index'] for r in selections],dtype=np.int64))
 report={'complete':True,'reference':str(a.reference),'reference_sha256':h(a.reference),'classes':NAMES,
  'mask_version':'all_classes_v2','primary_scored_classes':NAMES,'height_filter_m':None,
  'unknown_rule':'nicht zugeordnet excluded; unknown masks override scored classes','overlap_rule':'different classes excluded; same class union; boundaries excluded',
  'beurteilung_rule':'Class-labelled polygons retained even if beurteilung is blank; no certainty value imputed',
  'height_scope':'All six manually mapped classes scored without height filtering; ground counts are diagnostic only',
  'selected_tiles':selections,'total_scored':sum(r['n_scored'] for r in selections),
  'source_test_features_sha256':h(a.data_dir/'test_features.npy'),'source_test_tiles_sha256':h(a.data_dir/'test_tiles.csv'),
  'mask_sha256':h(out/'manual_test_masks.npz'),'nir_test_sidecar_exists':(a.nir_dir/'test_nir.npy').is_file(),
  'training_performed':False,'inference_performed':False,
  'note':'Must review tile assignments and counts before model inference; sampled repetitions retained; not representative of whole region'}
 (out/'reference_report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('REFERENCE PREPARATION COMPLETE:',out,flush=True)
if __name__=='__main__':main()
