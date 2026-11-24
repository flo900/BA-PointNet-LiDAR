"""Read-only evaluation of 53 frozen checkpoints on 20 frozen manual TEST masks."""
import argparse
import csv
import hashlib
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np

NAMES = ['water', 'tree_canopy', 'low_vegetation', 'impervious', 'buildings', 'unsealed_surface']
BINARY = np.array([0, 0, 0, 1, 1, 0], dtype=np.int64)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def confusion(y, p, n):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    require(y.shape == p.shape and ((y >= 0) & (y < n)).all()
            and ((p >= 0) & (p < n)).all(), 'Invalid metric inputs')
    return np.bincount(y * n + p, minlength=n*n).reshape(n, n)


def from_cm(cm, names, mean_ids=None):
    actual, predicted = cm.sum(1), cm.sum(0)
    tp = cm.diagonal()
    classes = {}
    for k, name in enumerate(names):
        union = int(actual[k] + predicted[k] - tp[k])
        den = int(actual[k] + predicted[k])
        classes[name] = dict(reference=int(actual[k]), predicted=int(predicted[k]), tp=int(tp[k]),
            recall=float(tp[k]/actual[k]) if actual[k] else None,
            precision=float(tp[k]/predicted[k]) if predicted[k] else None,
            iou=float(tp[k]/union) if union else None,
            f1=float(2*tp[k]/den) if den else None)
    ids = list(range(len(names))) if mean_ids is None else mean_ids
    ious = [classes[names[k]]['iou'] for k in ids if classes[names[k]]['iou'] is not None]
    return dict(n=int(cm.sum()), accuracy=float(tp.sum()/cm.sum()) if cm.sum() else None,
                mean_iou=float(np.mean(ious)) if ious else None,
                mean_iou_classes=[names[k] for k in ids if classes[names[k]]['iou'] is not None],
                confusion_matrix=cm.tolist(), classes=classes)


def evaluate(y, p, num_classes):
    keep = y >= 0
    yy, pp = y[keep].astype(np.int64), p[keep].astype(np.int64)
    full = confusion(yy, pp, 6)
    common = confusion(yy[yy < 5], pp[yy < 5], 6)
    binary = confusion(BINARY[yy], BINARY[pp], 2)
    gravel = full[5]
    return dict(binary=from_cm(binary, ['unsealed', 'sealed']),
        common_five_reference=from_cm(common, NAMES, list(range(5))),
        six_class_reference=from_cm(full, NAMES) if num_classes == 6 else None,
        diagnostic_six_by_six_confusion_matrix=full.tolist(),
        gravel=dict(n=int(gravel.sum()),
            recall=float(gravel[5]/gravel.sum()) if num_classes == 6 and gravel.sum() else None,
            prediction_counts={name: int(gravel[k]) for k, name in enumerate(NAMES)},
            dedicated_class_available=num_classes == 6))


def transform_inputs(rgb, nir, item):
    nf, cfg = item['features'], item['config']
    require(nf in (7, 10, 11), 'Unsupported feature count')
    x = rgb[..., :7].copy() if nf == 7 else rgb.copy()
    require(np.isfinite(x).all(), 'Nonfinite input')
    if nf == 11:
        require(float(cfg['nir_divisor']) == 5913 and not cfg.get('nir_clipping'), 'Unexpected NIR scaling')
        x = np.concatenate([x, nir.astype(np.float32)[..., None]/np.float32(5913)], axis=-1)
    scaling = cfg.get('attribute_scaling')
    if scaling is not None:
        require(scaling['version'] == 'las_format6_fixed_scaling_v1' and scaling['clipping'] is False,
                'Unsupported attribute scaling')
        constants = [scaling[k] for k in ['intensity_divisor', 'return_num_divisor', 'num_returns_divisor', 'scan_angle_divisor']]
        require(constants == [65535., 15., 15., 30000.], 'Unexpected attribute divisors')
        attrs = x[..., 3:7]
        require(((attrs >= [0, 0, 0, -30000]) & (attrs <= [65535, 15, 15, 30000])).all(),
                'LAS attributes outside documented bounds')
        x[..., 3:7] = attrs / np.array(constants, dtype=np.float32)
    require(x.shape[-1] == nf and np.isfinite(x).all(), 'Invalid transformed input')
    return np.ascontiguousarray(x, dtype=np.float32)


def load_inputs(args, contract):
    report_path = args.reference_dir / 'reference_report.json'
    mask_path = args.reference_dir / 'manual_test_masks.npz'
    report = json.loads(report_path.read_text())
    require(report['complete'] is True and report['mask_version'] == 'all_classes_v2'
            and report['height_filter_m'] is None and report['classes'] == NAMES
            and report['primary_scored_classes'] == NAMES, 'Wrong reference preparation')
    for k in ['reference_sha256', 'source_test_features_sha256', 'source_test_tiles_sha256', 'mask_sha256']:
        require(report[k] == contract[k], 'Reference contract mismatch: '+k)
    require(digest(mask_path) == contract['mask_sha256'], 'Reference masks changed')
    with np.load(mask_path, allow_pickle=False) as a:
        y, indices = a['labels'].copy(), a['indices'].copy()
    selections = report['selected_tiles']
    require(y.shape == (20, 16384) and y.dtype == np.int8, 'Wrong reference shape/type')
    require(indices.shape == (20,) and len(set(indices.tolist())) == 20
            and ((indices >= 0) & (indices < 896)).all(), 'Wrong test indices')
    require([int(t['gebiet_id']) for t in selections] == contract['gebiet_ids'], 'Area IDs changed')
    require(indices.tolist() == [t['array_index'] for t in selections], 'Reference tile order changed')
    require(((y >= -1) & (y < 6)).all() and int((y >= 0).sum()) == contract['total_scored'], 'Mask counts changed')
    features_path, tiles_path = args.data_dir/'test_features.npy', args.data_dir/'test_tiles.csv'
    require(digest(features_path) == contract['source_test_features_sha256'], 'RGB TEST points changed')
    require(digest(tiles_path) == contract['source_test_tiles_sha256'], 'RGB TEST manifest changed')
    with tiles_path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 896 and [int(t['array_index']) for t in rows] == list(range(896)), 'Wrong test manifest order')
    features = np.load(features_path, mmap_mode='r', allow_pickle=False)
    require(features.shape == (896, 16384, 10) and features.dtype == np.float32, 'Wrong RGB TEST array')
    rgb = features[indices].copy()
    for i, t in enumerate(selections):
        row = rows[int(indices[i])]
        require(float(row['xmin']) == t['xmin'] and float(row['ymin']) == t['ymin'], 'Tile origin differs')
        require(hashlib.sha256(rgb[i].tobytes()).hexdigest() == t['source_tile_sha256'], 'Selected points changed')
        require(int((y[i] >= 0).sum()) == t['n_scored'], 'Tile reference count changed')
        require([int((y[i] == k).sum()) for k in range(6)] == [t['class_counts'][n] for n in NAMES], 'Class counts changed')
    nir_meta = json.loads((args.nir_dir/'metadata.json').read_text())
    require(nir_meta['complete'] is True and nir_meta['test_processed'] is True
            and nir_meta['divisor_fitted_on_test'] is False and nir_meta['recommended_training_divisor'] == 5913,
            'Wrong NIR TEST metadata')
    ntest = nir_meta['splits']['test']
    require(ntest['source_features_sha256'] == contract['source_test_features_sha256']
            and ntest['tiles_sha256'] == contract['source_test_tiles_sha256'], 'NIR TEST alignment differs')
    require(ntest['nir_sha256'] == contract['nir_sha256']
            and digest(args.nir_dir/'test_nir.npy') == contract['nir_sha256'], 'NIR TEST values changed')
    nir = np.load(args.nir_dir/'test_nir.npy', mmap_mode='r', allow_pickle=False)
    require(nir.shape == (896, 16384) and nir.dtype == np.uint16, 'Wrong NIR TEST array')
    # The original LiDAR models see exactly their original seven features.
    lidar = np.load(args.lidar_dir/'test_features.npy', mmap_mode='r', allow_pickle=False)
    require(lidar.shape == (896, 16384, 7) and lidar.dtype == np.float32, 'Wrong LiDAR TEST array')
    with (args.lidar_dir/'test_tiles.csv').open(newline='') as f:
        lidar_rows = list(csv.DictReader(f))
    require(len(lidar_rows) == 896, 'Wrong LiDAR manifest size')
    for i, idx in enumerate(indices):
        row, original = rows[int(idx)], lidar_rows[int(idx)]
        require(int(original['array_index']) == int(idx)
                and float(original['xmin']) == float(row['xmin'])
                and float(original['ymin']) == float(row['ymin']), 'LiDAR/RGB tile origins differ')
        require(np.array_equal(lidar[int(idx)], rgb[i, :, :7]), 'LiDAR/RGB point identity/order differs')
    require(np.isfinite(rgb).all() and ((rgb[..., :2] >= 0) & (rgb[..., :2] < 25)).all()
            and ((rgb[..., 7:10] >= 0) & (rgb[..., 7:10] <= 1)).all(), 'Invalid raw RGB inputs')
    return rgb, nir[indices].copy(), y, indices, selections, nir_meta


def evaluate_model(item, args, model_class, torch, rgb, nir, y, indices, selections, nir_meta, out):
    run = args.root/'runs'/item['run']
    cp = run/'best_checkpoint.pth'
    require(digest(cp) == item['checkpoint_sha256'], 'Checkpoint differs from passed CPU audit')
    require(digest(run/'config.json') == item['config_sha256'], 'Run configuration changed')
    saved = torch.load(cp, map_location='cpu')
    require(int(saved['epoch']) == item['selected_epoch'] and saved['config'] == item['config'], 'Checkpoint epoch/config changed')
    cfg = saved['config']
    if item['features'] == 11:
        require(cfg['nir_metadata_sha256'] == nir_meta['training_metadata_sha256'], 'NIR training provenance differs')
    x = transform_inputs(rgb, nir, item)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    model = model_class(num_classes=item['num_classes'], input_channels=item['features']-3,
                        use_xyz=True, dropout=cfg['dropout'])
    model.load_state_dict(saved['model_state_dict'], strict=True)
    del saved
    model = model.cuda().eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(x), args.batch_size):
            batch = torch.from_numpy(x[start:start+args.batch_size]).cuda()
            logits = model(batch)
            require(tuple(logits.shape) == (len(batch), item['num_classes'], 16384)
                    and bool(torch.isfinite(logits).all()), 'Unexpected/nonfinite logits')
            predictions.append(logits.argmax(1).cpu().numpy().astype(np.int8))
    pred = np.concatenate(predictions)
    del model, batch, logits
    torch.cuda.empty_cache()
    tile_results = [dict(gebiet_id=t['gebiet_id'], array_index=t['array_index'],
                         metrics=evaluate(y[i], pred[i], item['num_classes'])) for i,t in enumerate(selections)]
    result = dict(status='ok', run=item['run'], epoch=item['selected_epoch'], features=item['features'],
        num_classes=item['num_classes'], training_labels=item['training_labels'], config=cfg,
        checkpoint_sha256=item['checkpoint_sha256'], metrics=evaluate(y, pred, item['num_classes']),
        per_tile=tile_results,
        mean_tile_binary_accuracy=float(np.mean([t['metrics']['binary']['accuracy'] for t in tile_results])))
    np.savez_compressed(out/(item['run']+'_predictions.npz'), predictions=pred, labels=y, indices=indices)
    result['prediction_file_sha256'] = digest(out/(item['run']+'_predictions.npz'))
    return result


def csv_rows(result):
    groups = [('all', result['metrics'])] + [('gebiet_'+str(t['gebiet_id']), t['metrics']) for t in result['per_tile']]
    for group, m in groups:
        six = m['six_class_reference']
        yield dict(run=result['run'], epoch=result['epoch'], features=result['features'],
            num_classes=result['num_classes'], training_labels=result['training_labels'], group=group,
            n=m['binary']['n'], binary_accuracy=m['binary']['accuracy'], binary_miou=m['binary']['mean_iou'],
            sealed_iou=m['binary']['classes']['sealed']['iou'],
            sealed_precision=m['binary']['classes']['sealed']['precision'], sealed_recall=m['binary']['classes']['sealed']['recall'],
            common5_n=m['common_five_reference']['n'], common5_accuracy=m['common_five_reference']['accuracy'],
            common5_miou=m['common_five_reference']['mean_iou'],
            six_class_accuracy=six['accuracy'] if six else None, six_class_miou=six['mean_iou'] if six else None,
            gravel_n=m['gravel']['n'], gravel_recall=m['gravel']['recall'],
            gravel_precision=six['classes']['unsealed_surface']['precision'] if six else None,
            gravel_iou=six['classes']['unsealed_surface']['iou'] if six else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path(__file__).with_name('manual_test_modelle_manifest_v1.json'))
    p.add_argument('--repo', type=Path, default=Path('/net/home/troxlflo/BA/Projektarbeit-2'))
    p.add_argument('--root', type=Path, default=Path('/cfs/earth/scratch/troxlflo/BA'))
    for name in ['reference-dir', 'data-dir', 'lidar-dir', 'nir-dir', 'output-dir']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=4)
    args = p.parse_args()
    require(1 <= args.batch_size <= 24, 'Invalid batch size')
    out = args.output_dir.resolve()
    require(not out.exists(), 'Output exists; use a new job directory')
    for protected in [args.root/'runs', args.data_dir, args.lidar_dir, args.nir_dir, args.reference_dir]:
        protected = protected.resolve()
        require(out != protected and protected not in out.parents and out not in protected.parents, 'Output overlaps protected input')
    manifest = json.loads(args.manifest.read_text())
    require(len(manifest['models']) == 53 and len({m['run'] for m in manifest['models']}) == 53, 'Expected 53 models')
    rgb, nir, y, indices, selections, nir_meta = load_inputs(args, manifest['test_contract'])
    import torch
    require(torch.cuda.is_available(), 'GPU required; submit the SLURM job')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    source = args.repo/'src/PointnetPP/pointnet2_aerial_optimized.py'
    require(digest(source) == manifest['model_source_sha256'], 'Model architecture source changed')
    sys.path.insert(0, str(source.parent))
    from pointnet2_aerial_optimized import PointNet2AerialSSG
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'evaluation_contract.json', manifest)
    results = []
    for item in manifest['models']:
        try:
            result = evaluate_model(item, args, PointNet2AerialSSG, torch, rgb, nir, y, indices, selections, nir_meta, out)
            print(f"{len(results)+1}/53 {item['run']}: binary={result['metrics']['binary']['accuracy']:.4%}", flush=True)
        except Exception as error:
            result = dict(status='error', run=item['run'], error=repr(error), traceback=traceback.format_exc())
            print(f"{len(results)+1}/53 {item['run']}: ERROR {error}", flush=True)
            torch.cuda.empty_cache()
        results.append(result)
        write_json(out/(item['run']+'.json'), result)
    rows = [row for result in results if result['status'] == 'ok' for row in csv_rows(result)]
    if rows:
        with (out/'model_comparison.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = dict(complete=all(r['status']=='ok' for r in results), models=53,
        ok=sum(r['status']=='ok' for r in results), errors=sum(r['status']!='ok' for r in results),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), batch_size=args.batch_size,
        manifest_sha256=digest(args.manifest), evaluator_sha256=digest(__file__),
        reference_report_sha256=digest(args.reference_dir/'reference_report.json'),
        nir_metadata_sha256=digest(args.nir_dir/'metadata.json'), selections=selections,
        test_contract=manifest['test_contract'], training_performed=False, inference_performed=True,
        automatic_test_labels_loaded=False, height_filter=None,
        scoring='All models see full tiles; only frozen manually labelled points are scored. Sample repetitions retained.',
        comparison='Binary on all labelled points; common five-class reference excludes gravel for every model. Class-6 predictions on this subset remain errors.',
        caveats=['Purposefully selected 20 tiles, not representative regional accuracy.',
                 'All 53 results descriptive; no new checkpoint or hyperparameter selection on TEST.',
                 'Earlier baseline models already evaluated on automatic TEST labels.',
                 '2D manual surface polygons may disagree with lower returns, vehicles, occlusion or temporal changes.',
                 'Water evidence comes from one tile; do not overstate generalization.',
                 'NIR band identity/date and exact alignment remain unconfirmed.'],
        results=[dict(run=r['run'], status=r['status']) for r in results])
    write_json(out/'evaluation_report.json', summary)
    print(f"COMPLETE: {summary['ok']}/53 OK; {out}", flush=True)
    if not summary['complete']:
        sys.exit(2)


if __name__ == '__main__':
    main()
