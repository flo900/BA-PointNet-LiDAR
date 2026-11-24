"""Re-score saved predictions on corrected manual references. No training/inference."""
import argparse
import csv
import json
import sqlite3
from pathlib import Path
import numpy as np
from manual_geometry_neubewertung_v5 import read_gpkg, inside_geom
from auswertung_metriken_v5 import NAMES, BINARY, digest, require, write_json, evaluate, csv_rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
        w.writeheader(); w.writerows(rows)


def build_masks(refs, features, selections):
    masks, diagnostics = [], []
    for t in selections:
        f = features[t['array_index']].copy()
        require(digest_array(f) == t['source_tile_sha256'], 'Selected source tile changed')
        x = t['xmin'] + f[:, 0].astype(np.float64)
        y = t['ymin'] + f[:, 1].astype(np.float64)
        votes = np.zeros((16384, 6), bool)
        unknown = np.zeros(16384, bool); boundary = unknown.copy()
        # Spatial membership is authoritative; no new tile inference from edited polygon bboxes.
        for attr, geom in refs:
            hit, edge = inside_geom(x, y, geom)
            boundary |= edge
            if attr['klasse'] == 'nicht zugeordnet':
                unknown |= hit
            else:
                votes[:, NAMES.index(attr['klasse'])] |= hit
        conflicts = votes.sum(1) > 1
        keep = (votes.sum(1) == 1) & ~unknown & ~boundary
        labels = np.full(16384, -1, np.int8)
        labels[keep] = votes.argmax(1)[keep]
        require(keep.any(), 'Area has no scored points: '+str(t['gebiet_id']))
        masks.append(labels)
        diag = dict(gebiet_id=t['gebiet_id'], array_index=t['array_index'],
            n_scored=int(keep.sum()), unknown_points=int(unknown.sum()),
            conflict_points=int(conflicts.sum()), boundary_points=int(boundary.sum()),
            class_counts={name:int((labels == k).sum()) for k,name in enumerate(NAMES)})
        diagnostics.append(diag)
        print(f"Gebiet {t['gebiet_id']}: scored={keep.sum()}; classes={diag['class_counts']}", flush=True)
    return np.stack(masks), diagnostics


def digest_array(a):
    import hashlib
    return hashlib.sha256(a.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['reference','data-dir','previous-evaluation','output-dir']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); out = a.output_dir.resolve()
    require(not out.exists(), 'Output already exists; use a new job directory')
    for protected in [a.previous_evaluation, a.data_dir, a.reference.parent]:
        protected = protected.resolve()
        require(out != protected and protected not in out.parents and out not in protected.parents, 'Output overlaps input')
    contract = json.loads(Path(__file__).with_name('neuauswertung_v5_contract.json').read_text())
    require(digest(a.reference) == contract['reference_sha256'], 'Wrong reviewed v5 reference')
    previous_report_path = a.previous_evaluation/'evaluation_report.json'
    require(digest(previous_report_path) == contract['previous_report_sha256'], 'Wrong previous evaluation report')
    previous = json.loads(previous_report_path.read_text())
    require(previous['complete'] and previous['ok'] == 53 and previous['errors'] == 0, 'Previous evaluation incomplete')
    old_contract_path = a.previous_evaluation/'evaluation_contract.json'
    require(digest(old_contract_path) == previous['manifest_sha256'], 'Previous model manifest changed')
    models = json.loads(old_contract_path.read_text())['models']
    require(len(models) == 53 and len({m['run'] for m in models}) == 53, 'Expected 53 unique models')
    selections = previous['selections']
    indices = np.array([t['array_index'] for t in selections], dtype=np.int64)
    require(len(indices) == 20 and len(set(indices.tolist())) == 20, 'Expected 20 frozen TEST tiles')
    features_path = a.data_dir/'test_features.npy'
    require(digest(features_path) == previous['test_contract']['source_test_features_sha256'], 'TEST features changed')
    tiles_path = a.data_dir/'test_tiles.csv'
    require(digest(tiles_path) == previous['test_contract']['source_test_tiles_sha256'], 'TEST tile manifest changed')
    with tiles_path.open() as f:
        tiles = list(csv.DictReader(f))
    for t in selections:
        row = tiles[t['array_index']]
        require(int(row['array_index']) == t['array_index'] and float(row['xmin']) == t['xmin']
                and float(row['ymin']) == t['ymin'], 'Frozen tile origin differs')
    features = np.load(features_path, mmap_mode='r', allow_pickle=False)
    require(features.shape == (896,16384,10) and features.dtype == np.float32, 'Wrong TEST features')
    with sqlite3.connect('file:'+str(a.reference.resolve())+'?mode=ro', uri=True) as c:
        layers = c.execute("select table_name from gpkg_contents where data_type='features'").fetchall()
    require(len(layers) == 1, 'Expected one reference layer')
    refs = read_gpkg(a.reference, layers[0][0])
    require(len(refs) == contract['features'], 'Unexpected polygon count')
    require({str(r['gebiet_id']) for r,g in refs} == {str(t['gebiet_id']) for t in selections}, 'Area IDs differ')
    require(all(r['klasse'] in NAMES+['nicht zugeordnet'] for r,g in refs), 'Unknown reference class')
    truth, diagnostics = build_masks(refs, features, selections)
    updated_selections = [dict(t, **d) for t,d in zip(selections, diagnostics)]
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/'manual_test_masks_v5.npz', labels=truth, indices=indices)
    results = []; old_truth = None; changes = None
    comparisons = []; class_rows = []; all_rows = []
    for item in models:
        run = item['run']
        old = json.loads((a.previous_evaluation/(run+'.json')).read_text())
        require(old['status'] == 'ok' and old['checkpoint_sha256'] == item['checkpoint_sha256'], 'Previous model identity differs')
        pred_path = a.previous_evaluation/(run+'_predictions.npz')
        require(digest(pred_path) == old['prediction_file_sha256'], 'Saved prediction file changed: '+run)
        with np.load(pred_path, allow_pickle=False) as data:
            pred, labels, saved_indices = data['predictions'].copy(), data['labels'].copy(), data['indices'].copy()
        require(np.array_equal(saved_indices, indices), 'Prediction tile order differs')
        require(pred.shape == truth.shape == labels.shape and pred.dtype.kind in 'iu', 'Prediction shape/type differs')
        require(((pred >= 0) & (pred < item['num_classes'])).all(), 'Prediction class out of range')
        if old_truth is None:
            old_truth = labels.copy()
            changes = []
            for i,t in enumerate(selections):
                old_keep, new_keep = old_truth[i]>=0, truth[i]>=0
                common = old_keep & new_keep
                changes.append(dict(gebiet_id=t['gebiet_id'], old_scored=int(old_keep.sum()),
                    new_scored=int(new_keep.sum()), newly_scored=int((new_keep & ~old_keep).sum()),
                    now_excluded=int((old_keep & ~new_keep).sum()), both_scored=int(common.sum()),
                    class_changed=int((old_truth[i][common] != truth[i][common]).sum()),
                    binary_class_changed=int((BINARY[old_truth[i][common]] != BINARY[truth[i][common]]).sum())))
            require(int((old_truth>=0).sum()) == previous['test_contract']['total_scored'], 'Old reference count differs')
            write_csv(out/'referenz_aenderungen.csv', changes)
        require(np.array_equal(labels, old_truth), 'Old reference masks differ between models')
        metrics = evaluate(truth, pred, item['num_classes'])
        per_tile = [dict(gebiet_id=t['gebiet_id'], array_index=t['array_index'],
                    metrics=evaluate(truth[i], pred[i], item['num_classes'])) for i,t in enumerate(selections)]
        result = dict(status='ok', run=run, epoch=item['selected_epoch'], features=item['features'],
            num_classes=item['num_classes'], training_labels=item['training_labels'], config=item['config'],
            checkpoint_sha256=item['checkpoint_sha256'], metrics=metrics, per_tile=per_tile,
            prediction_source=str(pred_path), prediction_source_sha256=digest(pred_path),
            mean_tile_binary_accuracy=float(np.mean([t['metrics']['binary']['accuracy'] for t in per_tile])))
        np.savez_compressed(out/(run+'_predictions.npz'), predictions=pred, labels=truth, indices=indices)
        result['prediction_file_sha256'] = digest(out/(run+'_predictions.npz'))
        write_json(out/(run+'.json'), result)
        all_rows.extend(csv_rows(result))
        b = metrics['binary']
        with (out/(run+'_konfusionsmatrix_binaer.csv')).open('w', newline='', encoding='utf-8-sig') as f:
            w=csv.writer(f, delimiter=';')
            w.writerow(['Referenz / Vorhersage','Unversiegelt','Versiegelt'])
            for name,row in zip(['Unversiegelt','Versiegelt'], b['confusion_matrix']):
                w.writerow([name]+row)
        comparisons.append(dict(modell=run,accuracy_alt=old['metrics']['binary']['accuracy'],
            accuracy_v5=b['accuracy'], differenz_prozentpunkte=100*(b['accuracy']-old['metrics']['binary']['accuracy']),
            miou_v5=b['mean_iou'],macro_f1_v5=float(np.mean([v['f1'] for v in b['classes'].values() if v['f1'] is not None]))))
        for group,m in [('all',metrics)]+[('gebiet_'+str(t['gebiet_id']), t['metrics']) for t in per_tile]:
            for name,values in m['binary']['classes'].items():
                class_rows.append(dict(modell=run,gebiet=group,klasse=name,**values))
        results.append(dict(run=run,status='ok'))
        print(f"{len(results)}/53 {run}: binary={b['accuracy']:.4%}", flush=True)
    # Compatible comma-separated input for the existing display script and comparison workbook.
    with (out/'model_comparison.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    write_csv(out/'binaerer_modellvergleich_v5.csv', comparisons)
    write_csv(out/'binaere_klassenkennzahlen_v5.csv', class_rows)
    write_json(out/'reference_report_v5.json', dict(reference=str(a.reference),reference_sha256=digest(a.reference),
        feature_count=len(refs), selected_tiles=diagnostics, total_scored=int((truth>=0).sum()),
        height_filter=None, mapping='Frozen original 20 TEST tiles; spatial polygon membership, not edited area bbox centres',
        area_attribute_note=contract['gebiet_note'], geometry_repairs=[587,591], changes=changes))
    write_json(out/'evaluation_report.json', dict(complete=True,models=53,ok=53,errors=0,
        reference_version='manual_test_v5', reference_sha256=digest(a.reference),
        previous_evaluation=str(a.previous_evaluation),previous_report_sha256=digest(previous_report_path),
        selections=updated_selections,reference_diagnostics=diagnostics,total_scored=int((truth>=0).sum()),
        training_performed=False,inference_performed=False,predictions_reused=True,height_filter=None,
        test_contract=contract,results=results,
        caveat='Reference revised after original test results were available; report this transparently. Score differences are reference changes, not improved models.'))
    print(f'COMPLETE: 53/53 re-scored on v5; {out}', flush=True)


if __name__ == '__main__':
    main()
