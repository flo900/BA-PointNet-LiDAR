"""Read-only CPU audit of previously selected BA checkpoints; no inference/training."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_checkpoint(item, torch, model_class, root):
    run = root / 'runs' / item['run']
    checkpoint = run / 'best_checkpoint.pth'
    result = {'run': item['run'], 'checkpoint': str(checkpoint), 'expected_epoch': item['selected_epoch'],
              'errors': [], 'warnings': [], 'status': 'unchecked'}
    try:
        if not checkpoint.is_file():
            raise FileNotFoundError(str(checkpoint))
        result['checkpoint_sha256'] = digest(checkpoint)
        # Only the user's own previously created checkpoint files are loaded.
        # Legacy torch 1.12 uses this format; no arbitrary user paths from archives.
        saved = torch.load(checkpoint, map_location='cpu')
        result['epoch'] = int(saved['epoch'])
        if result['epoch'] != item['selected_epoch']:
            result['errors'].append('Checkpoint epoch differs from selected history/summary epoch')
        config = saved['config']
        expected = item['config']
        changed = [k for k in set(config) | set(expected) if config.get(k) != expected.get(k) or (k in config) != (k in expected)]
        result['config_differences'] = sorted(changed)
        if changed:
            result['errors'].append('Checkpoint config differs from archived run config')
        current_config = run / 'config.json'
        result['current_config_sha256'] = digest(current_config)
        if result['current_config_sha256'] != item['config_sha256']:
            result['errors'].append('Run config file changed since supplied metadata archive')
        known = sorted({x['sha256'] for x in item['checkpoint_evidence'] if x.get('sha256')})
        result['previous_checkpoint_hashes'] = known
        if known and result['checkpoint_sha256'] not in known:
            result['errors'].append('Checkpoint hash differs from all previously evaluated hashes')
        if len(known) > 1:
            result['warnings'].append('Multiple historical weight hashes recorded; review source evaluations')
        state = saved['model_state_dict']
        result['state_shapes'] = {k: list(v.shape) for k, v in state.items()}
        if any(k.startswith('module.') for k in state):
            raise ValueError('Unexpected module. prefix; do not silently rewrite keys')
        model = model_class(num_classes=item['num_classes'], input_channels=item['features'] - 3,
                            use_xyz=True, dropout=config['dropout'])
        model.load_state_dict(state, strict=True)
        result['strict_architecture_load'] = True
        result['output_shape'] = list(state['fc_layer.4.weight'].shape)
        result['num_classes'] = item['num_classes']
        result['num_features'] = item['features']
        result['training_labels'] = item['training_labels']
        result['attribute_scaling'] = config.get('attribute_scaling')
        result['nir_divisor'] = config.get('nir_divisor')
        # Check the data version metadata, without reading point arrays or labels.
        result['input_metadata_checks'] = []
        for directory_key, hash_key in [('overlay_dir', 'overlay_metadata_sha256'), ('nir_dir', 'nir_metadata_sha256')]:
            if not config.get(directory_key):
                continue
            metadata_name = 'overlay_metadata.json' if directory_key == 'overlay_dir' else 'metadata.json'
            metadata = Path(config[directory_key]) / metadata_name
            actual = digest(metadata)
            check = {'kind': directory_key, 'path': str(metadata), 'sha256': actual,
                     'expected_sha256': config.get(hash_key)}
            if check['expected_sha256'] and actual != check['expected_sha256']:
                result['errors'].append(directory_key + ': metadata hash differs')
            result['input_metadata_checks'].append(check)
        result['status'] = 'ok' if not result['errors'] else 'mismatch'
        del model, saved, state
    except Exception as error:
        result['status'] = 'error'
        result['errors'].append(type(error).__name__ + ': ' + str(error))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('checkpoint_pruefmanifest_v1.json'))
    parser.add_argument('--repo', type=Path, default=Path('/net/home/troxlflo/BA/Projektarbeit-2'))
    parser.add_argument('--root', type=Path, default=Path('/cfs/earth/scratch/troxlflo/BA'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    out = args.output_dir.resolve()
    root = args.root.resolve()
    if out == root / 'runs' or (root / 'runs') in out.parents:
        parser.error('Output must not be inside runs')
    if out.exists():
        parser.error('Output already exists; use a new output directory')
    out.mkdir(parents=True)
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(args.repo / 'src' / 'PointnetPP'))
    try:
        from pointnet2_aerial_optimized import PointNet2AerialSSG
    except Exception as error:
        (out / 'environment_error.json').write_text(json.dumps({'error': repr(error), 'torch': torch.__version__}, indent=2))
        raise
    model_path = args.repo / 'src' / 'PointnetPP' / 'pointnet2_aerial_optimized.py'
    actual_source = digest(model_path)
    if actual_source != manifest['model_source_sha256']:
        raise RuntimeError('Model source changed since uploaded code; recheck before loading checkpoints')
    results = []
    for item in manifest['models']:
        result = inspect_checkpoint(item, torch, PointNet2AerialSSG, root)
        results.append(result)
        (out / (item['run'] + '.json')).write_text(json.dumps(result, indent=2))
        print(f"{len(results)}/{len(manifest['models'])} {item['run']}: {result['status']}", flush=True)
    report = {'complete': True, 'torch': torch.__version__, 'device': 'cpu',
              'training_performed': False, 'inference_performed': False,
              'manifest_sha256': digest(args.manifest), 'model_source_sha256': actual_source,
              'models': len(results), 'ok': sum(r['status'] == 'ok' for r in results),
              'issues': sum(r['status'] != 'ok' for r in results), 'results': results}
    (out / 'checkpoint_report.json').write_text(json.dumps(report, indent=2))
    print(f"COMPLETE: {report['ok']} OK; {report['issues']} require review; {out}", flush=True)
    if report['issues']:
        sys.exit(2)


if __name__ == '__main__':
    main()
