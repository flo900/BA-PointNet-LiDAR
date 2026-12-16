"""Read-only image QA; no mosaicking decisions or source edits.

Coverage uses a 10 m grid of footprint centres, NOT valid-pixel coverage.
Zero values are candidates for inspection, never automatically NoData.
"""
import argparse
import csv
import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling


def table(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
        w.writeheader()
        w.writerows(rows)


def intersection(a, b):
    r = (max(a[0], b[0]), max(a[1], b[1]),
         min(a[2], b[2]), min(a[3], b[3]))
    return r if r[0] < r[2] and r[1] < r[3] else None


def stretch(a, lo, hi):
    return (np.clip((a.astype('float32') - lo) / max(hi-lo, 1), 0, 1)*255).astype('uint8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bounds', nargs=4, type=float,
                   default=[2553000, 1185000, 2570000, 1191000])
    p.add_argument('--pairs', type=int, default=8)
    a = p.parse_args()
    if a.output.exists():
        raise RuntimeError('Output already exists; choose a new output folder.')
    a.output.mkdir(parents=True)
    bounds = tuple(a.bounds)
    files = sorted(x for x in a.input.iterdir() if x.suffix.lower() in ('.tif', '.tiff'))
    # Ausschluss des nicht lesbaren TIFFs
    files = [p for p in files if p.name != '20230527_1405_12501_0_16.tif']
    print('Ausgeschlossen: 20230527_1405_12501_0_16.tif', flush=True)
    if not files:
        raise RuntimeError('No TIFF files found')
    records, samples, errors, rectangles = [], [], [], []
    fractions = (0, 0.5, 1)

    for i, path in enumerate(files, 1):
        try:
            with rasterio.open(path) as ds:
                if ds.crs is not None and ds.crs.to_epsg() != 2056:
                    raise ValueError(f'Unexpected CRS: {ds.crs}')
                if ds.count != 4 or any(x != 'uint16' for x in ds.dtypes):
                    raise ValueError('Expected four uint16 bands')
                t = ds.transform
                if abs(t.b) > 1e-12 or abs(t.d) > 1e-12 or t.a <= 0 or t.e >= 0:
                    raise ValueError('Expected north-up axis-aligned raster')
                clip = intersection(tuple(ds.bounds), bounds)
                if clip:
                    rectangles.append((path, clip))
                records.append(dict(file=path.name, size_bytes=path.stat().st_size,
                    crs=str(ds.crs), assumed_crs='EPSG:2056' if ds.crs is None else '',
                    xmin=ds.bounds.left, ymin=ds.bounds.bottom,
                    xmax=ds.bounds.right, ymax=ds.bounds.top,
                    xres=ds.res[0], yres=ds.res[1], bands=ds.count,
                    nodata=str(ds.nodatavals), mask_flags=str(ds.mask_flag_enums),
                    color_interpretation=str(ds.colorinterp), overlaps=bool(clip)))
                w, h = min(64, ds.width), min(64, ds.height)
                for fy in fractions:
                    for fx in fractions:
                        col, row = round(fx*(ds.width-w)), round(fy*(ds.height-h))
                        data = ds.read(window=Window(col, row, w, h))
                        zeros = np.all(data == 0, axis=0)
                        rec = dict(file=path.name, col=col, row=row,
                                   sampled_pixels=w*h, all_four_zero=int(zeros.sum()),
                                   all_four_zero_pct=float(zeros.mean()*100))
                        for band in range(4):
                            rec[f'band_{band+1}_min'] = int(data[band].min())
                            rec[f'band_{band+1}_median'] = float(np.median(data[band]))
                            rec[f'band_{band+1}_max'] = int(data[band].max())
                        samples.append(rec)
        except Exception as e:
            errors.append(dict(file=path.name, error=str(e)))
        print(f'{i}/{len(files)}: {path.name}', flush=True)

    table(a.output/'dateiinventar.csv', records)
    table(a.output/'bildrand_stichproben.csv', samples)
    if errors:
        table(a.output/'lesefehler.csv', errors)
        raise RuntimeError('QA incomplete: see lesefehler.csv; no source files changed.')

    # Lightweight geometric overview. No raster pixel validity is inferred here.
    step = 10.0
    width = math.ceil((bounds[2]-bounds[0])/step)
    height = math.ceil((bounds[3]-bounds[1])/step)
    xx = bounds[0] + (np.arange(width)+0.5)*step
    yy = bounds[3] - (np.arange(height)+0.5)*step
    count = np.zeros((height, width), dtype='uint16')
    for _, r in rectangles:
        cols = np.flatnonzero((xx >= r[0]) & (xx < r[2]))
        rows = np.flatnonzero((yy >= r[1]) & (yy < r[3]))
        if len(cols) and len(rows):
            count[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1] += 1
    with rasterio.open(a.output/'mehrfachabdeckung_10m.tif', 'w', driver='GTiff',
            width=width, height=height, count=1, dtype='uint16', crs='EPSG:2056',
            transform=from_origin(bounds[0], bounds[3], step, step), compress='deflate') as dst:
        dst.write(count, 1)

    # Select large overlaps, with spatially separated sample centres where possible.
    candidates = []
    for i, (pa, ra) in enumerate(rectangles):
        for pb, rb in rectangles[i+1:]:
            r = intersection(ra, rb)
            if r and r[2]-r[0] >= 40 and r[3]-r[1] >= 40:
                candidates.append(((r[2]-r[0])*(r[3]-r[1]), pa, pb, r))
    candidates.sort(key=lambda x: (-x[0], str(x[1]), str(x[2])))
    selected = []
    for item in candidates:
        r = item[3]
        cx, cy = (r[0]+r[2])/2, (r[1]+r[3])/2
        if any((cx-x)**2+(cy-y)**2 < 500**2 for _, x, y in selected):
            continue
        selected.append((item, cx, cy))
        if len(selected) >= a.pairs:
            break

    pair_rows = []
    for number, (item, cx, cy) in enumerate(selected, 1):
        area, pa, pb, _ = item
        arrays = []
        transform = from_origin(cx-20, cy+20, 0.1, 0.1)
        with ExitStack() as stack:
            for path in (pa, pb):
                ds = stack.enter_context(rasterio.open(path))
                data = np.zeros((4, 400, 400), dtype='uint16')
                for band in range(4):
                    reproject(source=rasterio.band(ds, band+1), destination=data[band],
                        src_transform=ds.transform, src_crs=ds.crs or 'EPSG:2056',
                        dst_transform=transform, dst_crs='EPSG:2056',
                        resampling=Resampling.nearest, num_threads=1)
                arrays.append(data)
        za, zb = [np.all(d == 0, axis=0) for d in arrays]
        both = ~za & ~zb
        rec = dict(pair=number, source_a=pa.name, source_b=pb.name,
            centre_x=cx, centre_y=cy, overlap_m2=area,
            zero_a_only=int((za & ~zb).sum()), zero_b_only=int((zb & ~za).sum()),
            zero_both=int((za & zb).sum()), both_nonzero=int(both.sum()))
        panels = [[], []]
        for band in range(4):
            values = np.concatenate([d[band][~z] for d, z in zip(arrays, (za, zb))])
            lo, hi = np.percentile(values, [2, 98]) if values.size else (0, 1)
            for row, (d, z) in enumerate(zip(arrays, (za, zb))):
                panel = stretch(d[band], lo, hi)
                panel[z] = 0
                panels[row].append(panel)
            rec[f'band_{band+1}_median_abs_difference'] = (
                float(np.median(np.abs(arrays[0][band][both].astype('float64')
                    - arrays[1][band][both].astype('float64')))) if both.any() else None)
        canvas = np.concatenate([np.concatenate(row, axis=1) for row in panels], axis=0)
        image_name = f'vergleich_{number:02d}_baender_1_bis_4.png'
        with rasterio.open(a.output/image_name, 'w', driver='PNG',
                width=1600, height=800, count=1, dtype='uint8') as dst:
            dst.write(canvas, 1)
        rec['preview'] = image_name
        pair_rows.append(rec)
        print(f'Vergleichsbild {number}/{len(selected)} erstellt', flush=True)

    table(a.output/'ueberlappungsvergleiche.csv', pair_rows)
    values, counts = np.unique(count, return_counts=True)
    summary = dict(files=len(files), intersecting_files=len(rectangles), bounds=bounds,
        rasterio_version=rasterio.__version__, gdal_version=rasterio.__gdal_version__,
        assumed_crs='EPSG:2056 for sources without CRS; no source edits',
        geometric_grid_step_m=step,
        geometric_sample_counts={str(int(v)): int(n) for v, n in zip(values, counts)},
        geometric_multi_coverage_pct=float((count >= 2).mean()*100),
        pixel_checks='Nine 64x64 windows per file plus selected 40x40m overlaps; not exhaustive',
        overlap_pair_candidates=len(candidates), inspected_pairs=len(selected),
        caveat='All-four-band zero is only a candidate. NoData, NIR identity, geometric accuracy and full valid-pixel coverage are not confirmed.')
    (a.output/'pruefbericht.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(f'COMPLETE: {a.output}', flush=True)


if __name__ == '__main__':
    main()
