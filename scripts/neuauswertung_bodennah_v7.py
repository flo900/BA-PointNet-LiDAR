"""Re-score 53 saved predictions, v7 references, fixed AGL [-0.20,0.50] m.
No training/inference; reference classes canopy/buildings/unknown excluded.
"""
import argparse
import csv
import ctypes as ct
import ctypes.util
import hashlib
import json
import sqlite3
from pathlib import Path
import numpy as np
from manual_geometry_neubewertung_v5 import read_gpkg, inside_geom
from auswertung_metriken_v5 import NAMES, BINARY, digest, require, write_json, evaluate, csv_rows

BASE = Path('/cfs/earth/scratch/troxlflo/BA/data')
REF_SHA = 'b6c8d97d0cbf8d642077f08ea099d3bcff3f00183b3c683e469f2b8b6038bc43'
INDICES = [122,540,616,222,199,868,729,844,154,377,581,768,594,741,703,488,662,856,739,605]
AREAS = list(range(13,31)) + [32,33]
EXCLUDED = {'tree_canopy', 'buildings', 'nicht zugeordnet'}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('x', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
        w.writeheader()
        w.writerows(rows)


def validate_geometries(refs):
    # Existing Rasterio loads GDAL; no osgeo, Shapely or automatic repairs.
    try:
        import rasterio
    except ImportError:
        pass
    paths = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                    if 'libgdal' in line and line.split()[-1].startswith('/')})
    if not paths:
        found = ct.util.find_library('gdal')
        if found: paths = [found]
    require(len(paths) == 1, 'Native GDAL not uniquely available')
    lib = ct.CDLL(paths[0])
    lib.OGR_G_CreateFromWkb.argtypes = [ct.c_void_p,ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_int]
    lib.OGR_G_CreateFromWkb.restype = ct.c_int
    lib.OGR_G_IsValid.argtypes = [ct.c_void_p]
    lib.OGR_G_IsValid.restype = ct.c_int
    lib.OGR_G_DestroyGeometry.argtypes = [ct.c_void_p]
    lib.OGR_G_DestroyGeometry.restype = None
    for attr, geom in refs:
        blob = attr['__geometry_blob']
        env = (blob[3] >> 1) & 7
        wkb = blob[8 + {0:0,1:32,2:48,3:48,4:64}[env]:]
        buf = ct.create_string_buffer(wkb)
        g = ct.c_void_p()
        require(lib.OGR_G_CreateFromWkb(buf,None,ct.byref(g),len(wkb)) == 0 and g.value,
                'Cannot read geometry FID '+str(attr['fid']))
        try:
            require(lib.OGR_G_IsValid(g) == 1,
                    'Invalid geometry FID '+str(attr['fid'])+'; no automatic repair')
        finally:
            lib.OGR_G_DestroyGeometry(g)


def build_masks(refs, features, selections):
    truth, spatial, reasons, diagnostics = [], [], [], []
    for t in selections:
        f = features[t['array_index']].copy()
        require(hashlib.sha256(f.tobytes()).hexdigest() == t['source_tile_sha256'],
                'Selected source tile changed')
        x, y = t['xmin']+f[:,0].astype(float), t['ymin']+f[:,1].astype(float)
        votes = np.zeros((len(f),6),bool)
        excluded = np.zeros(len(f),bool)
        edge = excluded.copy()
        for attr, geom in refs:
            hit, boundary = inside_geom(x,y,geom)
            edge |= boundary
            if attr['klasse'] in EXCLUDED:
                excluded |= hit
            if attr['klasse'] in NAMES:
                votes[:,NAMES.index(attr['klasse'])] |= hit
        count = votes.sum(1)
        # Excluded/unknown polygons veto a scored polygon in any overlap.
        reason = np.full(len(f), 'no_reference', dtype='<U24')
        reason[count > 1] = 'class_conflict'
        reason[excluded] = 'excluded_reference'
        reason[edge] = 'polygon_boundary'
        valid_ref = (count == 1) & ~excluded & ~edge
        spatial_labels = np.full(len(f),-1,np.int8)
        spatial_labels[valid_ref] = votes.argmax(1)[valid_ref]
        height = f[:,2]
        finite = np.isfinite(height)
        ground = finite & (height >= -0.20) & (height <= 0.50)
        reason[valid_ref & ~finite] = 'invalid_height'
        reason[valid_ref & finite & ~ground] = 'outside_height_range'
        keep = valid_ref & ground
        reason[keep] = 'scored'
        labels = np.where(keep,spatial_labels,-1).astype(np.int8)
        row = dict(gebiet_id=t['gebiet_id'],array_index=t['array_index'],
                   sampled_entries=len(f),height_mask_entries=int(ground.sum()),
                   valid_reference_before_height=int(valid_ref.sum()),n_scored=int(keep.sum()),
                   scored_fraction_of_sample=float(keep.mean()),
                   status='scored' if keep.any() else 'not_evaluable')
        for value in ['no_reference','class_conflict','excluded_reference','polygon_boundary',
                      'invalid_height','outside_height_range']:
            row[value] = int((reason == value).sum())
        for k,name in enumerate(NAMES):
            row['reference_'+name] = int((labels == k).sum())
        require(row['n_scored'] + sum(row[v] for v in ['no_reference','class_conflict',
            'excluded_reference','polygon_boundary','invalid_height','outside_height_range']) == len(f),
            'Exclusion accounting differs')
        print(f"Gebiet {t['gebiet_id']}: bewertet={keep.sum()}; bodennah={ground.sum()}",flush=True)
        truth.append(labels); spatial.append(spatial_labels); reasons.append(reason); diagnostics.append(row)
    return np.stack(truth),np.stack(spatial),np.stack(reasons),diagnostics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=BASE/'qa/manuelle_testreferenz_v7/manuelle_referenz_testgebiet_v7.gpkg')
    p.add_argument('--data-dir',type=Path,default=BASE/'processed/waedenswil_pointnet_split_B_rgb_v1')
    p.add_argument('--previous-evaluation',type=Path,default=BASE/'qa/manual_test_models_v1_1179804')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args(); out=a.output_dir.resolve()
    require(not out.exists(),'Output exists; use a new directory')
    for source in [a.reference.parent,a.data_dir,a.previous_evaluation]:
        source=source.resolve()
        require(out != source and source not in out.parents and out not in source.parents,'Output overlaps input')
    require(digest(a.reference)==REF_SHA,'Reference differs from reviewed v7')
    report_path=a.previous_evaluation/'evaluation_report.json'
    previous=json.loads(report_path.read_text())
    require(previous['complete'] and previous['ok']==53 and previous['errors']==0,'Previous evaluation incomplete')
    manifest_path=a.previous_evaluation/'evaluation_contract.json'
    require(digest(manifest_path)==previous['manifest_sha256'],'Previous manifest changed')
    models=json.loads(manifest_path.read_text())['models']
    require(len(models)==53 and len({m['run'] for m in models})==53,'Expected 53 models')
    selections=previous['selections']
    indices=np.array([t['array_index'] for t in selections],dtype=np.int64)
    require(indices.tolist()==INDICES and [int(t['gebiet_id']) for t in selections]==AREAS,'Frozen tiles differ')
    fp=a.data_dir/'test_features.npy'; tp=a.data_dir/'test_tiles.csv'
    require(digest(fp)==previous['test_contract']['source_test_features_sha256'],'Features changed')
    require(digest(tp)==previous['test_contract']['source_test_tiles_sha256'],'Tile manifest changed')
    with tp.open() as f: tiles=list(csv.DictReader(f))
    for t in selections:
        r=tiles[t['array_index']]
        require(int(r['array_index'])==t['array_index'] and float(r['xmin'])==t['xmin'] and
                float(r['ymin'])==t['ymin'],'Tile origin changed')
        require(int(r['sampled_missing_height'])==0,'Missing-height provenance in selected tile; review before scoring')
    features=np.load(fp,mmap_mode='r',allow_pickle=False)
    require(features.shape==(896,16384,10) and features.dtype==np.float32,'Wrong TEST features')
    with sqlite3.connect('file:'+str(a.reference.resolve())+'?mode=ro',uri=True) as c:
        layers=c.execute("select table_name from gpkg_contents where data_type='features'").fetchall()
        require(len(layers)==1,'Expected one layer')
        layer=layers[0][0]
        geom_col=c.execute('select column_name from gpkg_geometry_columns where table_name=?',(layer,)).fetchone()[0]
    refs=read_gpkg(a.reference,layer)
    require(len(refs)==228,'Polygon count differs')
    require({int(r['gebiet_id']) for r,g in refs}==set(AREAS),'Reference area IDs differ')
    require(all(r['klasse'] in NAMES+['nicht zugeordnet'] for r,g in refs),'Unknown reference class')
    for attr,geom in refs: attr['__geometry_blob']=attr[geom_col]
    validate_geometries(refs)
    truth,spatial,reasons,diagnostics=build_masks(refs,features,selections)
    require((truth>=0).any(),'No scored points in any tile')
    # Validate all source predictions before writing outputs.
    loaded=[]; old_truth=None
    for item in models:
        run=item['run']; old=json.loads((a.previous_evaluation/(run+'.json')).read_text())
        require(old['status']=='ok' and old['checkpoint_sha256']==item['checkpoint_sha256'],'Model identity differs')
        path=a.previous_evaluation/(run+'_predictions.npz')
        require(digest(path)==old['prediction_file_sha256'],'Prediction file changed: '+run)
        with np.load(path,allow_pickle=False) as d:
            pred=d['predictions'].copy(); labels=d['labels'].copy(); ix=d['indices'].copy()
        require(np.array_equal(ix,indices) and pred.shape==truth.shape==labels.shape,'Prediction layout differs')
        require(pred.dtype.kind in 'iu' and ((pred>=0)&(pred<item['num_classes'])).all(),'Invalid prediction IDs')
        if old_truth is None: old_truth=labels
        require(np.array_equal(old_truth,labels),'Original reference masks differ')
        loaded.append((item,pred,path))
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'manual_test_masks_v7_bodennah.npz',labels=truth,
                        indices=indices,spatial_labels=spatial,exclusion_reason=reasons)
    write_csv(out/'bewertungsumfang_je_tile.csv',diagnostics)
    summary=[]; rows=[]; class_rows=[]; tile_rows=[]; results=[]
    for item,pred,path in loaded:
        metrics=evaluate(truth,pred,item['num_classes'])
        per_tile=[dict(gebiet_id=t['gebiet_id'],array_index=t['array_index'],
                      metrics=evaluate(truth[i],pred[i],item['num_classes'])) for i,t in enumerate(selections)]
        result=dict(status='ok',run=item['run'],epoch=item['selected_epoch'],features=item['features'],
                    num_classes=item['num_classes'],training_labels=item['training_labels'],config=item['config'],
                    checkpoint_sha256=item['checkpoint_sha256'],metrics=metrics,per_tile=per_tile,
                    prediction_source=str(path),prediction_source_sha256=digest(path))
        valid_tiles=[t['metrics']['binary']['accuracy'] for t in per_tile if t['metrics']['binary']['n']>0]
        result['mean_tile_binary_accuracy']=float(np.mean(valid_tiles))
        dest=out/(item['run']+'_predictions.npz')
        np.savez_compressed(dest,predictions=pred,labels=truth,indices=indices)
        result['prediction_file_sha256']=digest(dest)
        write_json(out/(item['run']+'.json'),result)
        rows.extend(csv_rows(result))
        b=metrics['binary']
        summary.append(dict(modell=item['run'],n=b['n'],binary_accuracy=b['accuracy'],binary_miou=b['mean_iou'],
                            mean_tile_binary_accuracy=result['mean_tile_binary_accuracy'],evaluated_tiles=len(valid_tiles)))
        for group,m in [('all',metrics)]+[('gebiet_'+str(t['gebiet_id']),t['metrics']) for t in per_tile]:
            for name,values in m['binary']['classes'].items():
                class_rows.append(dict(modell=item['run'],gebiet=group,klasse=name,**values))
            tile_rows.append(dict(modell=item['run'],gebiet=group,n=m['binary']['n'],
                                  binary_accuracy=m['binary']['accuracy'],binary_miou=m['binary']['mean_iou']))
        for suffix,cm,names in [('binaer',b['confusion_matrix'],['Unversiegelt','Versiegelt']),
                               ('referenzklassen',metrics['diagnostic_six_by_six_confusion_matrix'],NAMES)]:
            with (out/(item['run']+'_konfusionsmatrix_'+suffix+'.csv')).open('x',newline='',encoding='utf-8-sig') as f:
                w=csv.writer(f,delimiter=';'); w.writerow(['Referenz / Vorhersage']+names)
                w.writerows([[name]+r for name,r in zip(names,cm)])
        results.append(dict(run=item['run'],status='ok'))
        print(f"{len(results)}/53 {item['run']}: binary={b['accuracy']:.4%}",flush=True)
    write_csv(out/'binaerer_modellvergleich_v7.csv',summary)
    write_csv(out/'binaere_klassenkennzahlen_v7.csv',class_rows)
    write_csv(out/'binaer_je_tile_v7.csv',tile_rows)
    with (out/'model_comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_json(out/'evaluation_report.json',dict(complete=True,models=53,ok=53,errors=0,
        reference_version='manual_test_v7_bodennah',reference=str(a.reference),reference_sha256=REF_SHA,
        height_filter=dict(min_m=-0.20,max_m=0.50,inclusive=True,feature_column=2),
        excluded_reference_classes=sorted(EXCLUDED),prediction_class_filter=False,
        selections=selections,reference_diagnostics=diagnostics,total_scored=int((truth>=0).sum()),
        previous_evaluation=str(a.previous_evaluation),previous_report_sha256=digest(report_path),
        feature_sha256=digest(fp),tile_manifest_sha256=digest(tp),geometry_repairs=[],
        training_performed=False,inference_performed=False,predictions_reused=True,results=results,
        caveat='Near-ground height mask, not LAS ground classification. Repeated samples retained. '
               'Reference revised after predictions were viewed; report possible interpretation bias. '
               'Scores describe a changed reference and point subset, not improved models. '
               'Binary mapping unchanged: predictions buildings/impervious sealed; others unsealed.'))
    print(f'COMPLETE: 53/53; {out}',flush=True)

if __name__=='__main__': main()
