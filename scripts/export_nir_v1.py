"""Create raw NIR sidecars for existing RGB train/val tiles. Never processes test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import rasterio
from rasterio.windows import Window


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    source, image, out = a.source_dir.resolve(), a.image.resolve(), a.output_dir.resolve()
    require(not out.exists(), 'Output already exists; choose a new directory.')
    require(out != source and source not in out.parents and out not in source.parents,
            'Source and output must be separate.')
    meta = json.loads((source / 'metadata.json').read_text())
    require(meta.get('complete') is True and meta['num_features'] == 10,
            'Expected complete 10-feature RGB dataset.')
    require(meta['crs'] == 'EPSG:2056' and meta['tile_size_m'] == 25, 'Unexpected geometry.')
    report = dict(complete=False, source_dir=str(source), image=str(image), band=1,
                  band_status='NIR inferred from product and visual inspection; export order unconfirmed',
                  acquisition_date=None, alignment='coarsely inspected; precise alignment unconfirmed',
                  sampling='containing pixel; no interpolation', normalization='none; raw uint16 values',
                  visibility_mask=False, source_metadata_sha256=sha256(source / 'metadata.json'),
                  splits={}, test_processed=False)
    with rasterio.open(image) as src:
        require(src.crs == rasterio.crs.CRS.from_epsg(2056), 'Wrong image CRS.')
        require(src.count == 4 and src.dtypes[0] == 'uint16', 'Unexpected image bands/type.')
        require(src.transform.b == 0 and src.transform.d == 0 and src.transform.a > 0
                and src.transform.e < 0, 'Expected north-up image.')
        require(src.scales[0] == 1 and src.offsets[0] == 0, 'Unexpected scale/offset.')
        report.update(image_sha256=sha256(image), resolution=list(src.res),
                      transform=list(src.transform), bounds=list(src.bounds))
        out.mkdir(parents=True, exist_ok=False)
        (out / 'metadata.json').write_text(json.dumps(report, indent=2) + '\n')
        shutil.copyfile(__file__, out / 'export_source.py')
        train_hist = np.zeros(65536, dtype=np.int64)
        for split in ('train', 'val'):
            fpath = source / f'{split}_features.npy'
            cpath = source / f'{split}_tiles.csv'
            features = np.load(fpath, mmap_mode='r', allow_pickle=False)
            with cpath.open(newline='') as f:
                rows = list(csv.DictReader(f))
            require(features.ndim == 3 and features.shape[1:] == (16384, 10)
                    and features.dtype == np.float32, 'Unexpected feature array.')
            require(len(rows) == len(features) == meta['split_sizes'][split], 'Tile count mismatch.')
            require([int(r['array_index']) for r in rows] == list(range(len(rows))), 'Tile ordering mismatch.')
            require(all(r['split'] == split for r in rows), 'Split mismatch.')
            target = np.lib.format.open_memmap(out / f'{split}_nir.npy', mode='w+',
                                               dtype=np.uint16, shape=features.shape[:2])
            hist = np.zeros(65536, dtype=np.int64)
            for i, row in enumerate(rows):
                xy = features[i, :, :2].astype(np.float64)
                require(np.isfinite(xy).all() and ((xy >= 0) & (xy < 25)).all(), 'Invalid local XY.')
                x, y = xy[:, 0] + float(row['xmin']), xy[:, 1] + float(row['ymin'])
                rr, cc = map(np.asarray, rasterio.transform.rowcol(src.transform, x, y))
                require(((rr >= 0) & (rr < src.height) & (cc >= 0) & (cc < src.width)).all(),
                        f'{split}/{i}: point outside image.')
                r0, c0 = int(rr.min()), int(cc.min())
                block = src.read(1, window=Window(c0, r0, int(cc.max())-c0+1,
                                                  int(rr.max())-r0+1), masked=True)
                values = block[rr-r0, cc-c0]
                require(not np.ma.getmaskarray(values).any(), f'{split}/{i}: masked pixel.')
                values = np.asarray(values, dtype=np.uint16)
                target[i] = values
                require(np.array_equal(target[i], values), 'Sidecar verification failed.')
                hist += np.bincount(values, minlength=65536)
                if (i+1) % 250 == 0 or i+1 == len(rows):
                    print(f'{split}: {i+1}/{len(rows)}', flush=True)
            target.flush()
            del target
            if split == 'train':
                train_hist = hist.copy()
            report['splits'][split] = dict(shape=list(features.shape[:2]),
                source_features_sha256=sha256(fpath), tiles_sha256=sha256(cpath),
                nir_sha256=sha256(out / f'{split}_nir.npy'), zeros=int(hist[0]),
                minimum=int(np.flatnonzero(hist)[0]), maximum=int(np.flatnonzero(hist)[-1]))
            shutil.copyfile(cpath, out / cpath.name)
        # Weighted by sampled train entries, including repeated points. No val fitting.
        scale = int(np.searchsorted(np.cumsum(train_hist), int(np.ceil(train_hist.sum()*0.99))))
        require(scale > 0, 'Nonpositive scale.')
        report.update(complete=True, recommended_training_divisor=scale,
                      divisor_method='99th percentile of sampled train NIR; no clipping',
                      zero_policy='zero counts reported; no automatic invalidation without nodata metadata')
        (out / 'metadata.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'COMPLETE; train-only NIR divisor: {scale}; {out}', flush=True)


if __name__ == '__main__':
    main()
