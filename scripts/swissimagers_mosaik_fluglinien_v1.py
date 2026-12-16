"""Select a common four-band source by distance to its associated flight line.

Original TIFFs are opened read-only. Sparse, compressed selection masks and VRTs
are written separately. All-zero vectors are treated as invalid by explicit rule.
No radiometric balancing, band reinterpretation or blending is performed.
"""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import struct
import traceback
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.shutil import copy as rio_copy
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from rasterio.windows import Window, bounds as window_bounds

BAD_TIFF = '20230527_1405_12501_0_16.tif'
PRODUCT_URL = 'https://www.swisstopo.admin.ch/de/orthobilder-swissimage-rs'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def csv_file(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
            writer.writeheader()
            writer.writerows(rows)


def read_lines(blob):
    require(blob[:2] == b'GP', 'Not GeoPackage geometry')
    env = (blob[3] >> 1) & 7
    require(env in (0, 1, 2, 3, 4), 'Unexpected GeoPackage envelope')
    start = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env]

    def parse(pos):
        order = '<' if blob[pos] == 1 else '>'
        raw = struct.unpack_from(order+'I', blob, pos+1)[0]
        base = raw & 0x1fffffff
        kind = base % 1000
        dims = (2 + bool(raw & 0x80000000) + bool(raw & 0x40000000)
                if raw & 0xe0000000 else 2 + (base//1000 in (1, 2)) + (base//1000 == 3)*2)
        require(base < 4000 and kind in (2, 5), 'Expected LineString/MultiLineString WKB')
        pos += 5
        if raw & 0x20000000:
            srid = struct.unpack_from(order+'I', blob, pos)[0]
            require(srid == 2056, 'Unexpected EWKB SRID')
            pos += 4
        n = struct.unpack_from(order+'I', blob, pos)[0]
        pos += 4
        if kind == 5:
            parts = []
            for _ in range(n):
                sub, pos = parse(pos)
                parts.extend(sub)
            return parts, pos
        coords = np.frombuffer(blob, dtype=order+'f8', count=n*dims, offset=pos)
        xy = coords.reshape(n, dims)[:, :2].copy()
        require(len(xy) >= 2 and np.isfinite(xy).all(), 'Invalid flight line')
        return [xy], pos+n*dims*8

    parts, end = parse(start)
    require(end == len(blob), 'Unexpected geometry payload')
    return parts


def read_metadata(path):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True) as c:
        for layer in ('SIRSTILE', 'BGDI_LIN'):
            row = c.execute('SELECT srs_id FROM gpkg_geometry_columns WHERE table_name=?', (layer,)).fetchone()
            require(row is not None and row[0] == 2056, 'Metadata layer/CRS missing: '+layer)
        tiles = {}
        for tid, lid, gsd in c.execute('SELECT TILE_ID,LINE_ID,GSD_REAL FROM SIRSTILE'):
            require(tid not in tiles, 'Duplicate TILE_ID: '+str(tid))
            tiles[tid] = (lid, gsd)
        lines = {}
        for lid, date, geom in c.execute('SELECT LINE_ID,FLIGHTDATE,Shape FROM BGDI_LIN'):
            require(lid not in lines, 'Duplicate LINE_ID: '+str(lid))
            lines[lid] = dict(date=date, parts=read_lines(geom))
    return tiles, lines


def squared_distance(xx, yy, parts):
    result = np.full((len(yy), len(xx)), np.inf, dtype='float64')
    x, y = xx[None, :], yy[:, None]
    for part in parts:
        for a, b in zip(part[:-1], part[1:]):
            dx, dy = b-a
            den = dx*dx+dy*dy
            if den == 0:
                d2 = (x-a[0])**2+(y-a[1])**2
            else:
                t = np.clip(((x-a[0])*dx+(y-a[1])*dy)/den, 0, 1)
                d2 = (x-a[0]-t*dx)**2+(y-a[1]-t*dy)**2
            np.minimum(result, d2, out=result)
    return result


def xml_root(width, height, transform):
    root = ET.Element('VRTDataset', rasterXSize=str(width), rasterYSize=str(height))
    ET.SubElement(root, 'SRS').text = rasterio.crs.CRS.from_epsg(2056).to_wkt()
    ET.SubElement(root, 'GeoTransform').text = ','.join(str(v) for v in transform.to_gdal())
    return root


def xml_source(parent, path, band, width, height, use_mask=False):
    src = ET.SubElement(parent, 'ComplexSource' if use_mask else 'SimpleSource')
    ET.SubElement(src, 'SourceFilename', relativeToVRT='0').text = str(path.resolve())
    ET.SubElement(src, 'SourceBand').text = str(band)
    for tag in ('SrcRect', 'DstRect'):
        ET.SubElement(src, tag, xOff='0', yOff='0', xSize=str(width), ySize=str(height))
    if use_mask:
        ET.SubElement(src, 'UseMaskBand').text = 'true'


def add_mask(root, path, width, height):
    parent = ET.SubElement(root, 'MaskBand')
    band = ET.SubElement(parent, 'VRTRasterBand', dataType='Byte')
    xml_source(band, path, 1, width, height)


def write_vrt(path, sources, width, height, transform, mask, masked_sources=False):
    root = xml_root(width, height, transform)
    for k in range(1, 5):
        band = ET.SubElement(root, 'VRTRasterBand', dataType='UInt16', band=str(k))
        # Avoid inheriting misleading RGB colour tags as spectral identities.
        ET.SubElement(band, 'ColorInterp').text = 'Undefined'
        for source in sources:
            xml_source(band, source, k, width, height, masked_sources)
    add_mask(root, mask, width, height)
    ET.ElementTree(root).write(path, encoding='UTF-8', xml_declaration=True)


def overlaps(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def build(input_dir, metadata, out, bounds, res=0.1, block=1024):
    require(not out.exists(), 'Output exists; choose a new directory')
    require(metadata.is_file(), 'Missing metadata GPKG')
    tiles, lines = read_metadata(metadata)
    files = sorted(p for p in input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in ('.tif', '.tiff') and p.name != BAD_TIFF)
    require(files and len(files) < 65535, 'Invalid number of sources')
    xmin, ymin, xmax, ymax = bounds
    require(xmin < xmax and ymin < ymax and res > 0, 'Invalid extent/resolution')
    width, height = round((xmax-xmin)/res), round((ymax-ymin)/res)
    require(abs(width*res-(xmax-xmin)) < 1e-6 and abs(height*res-(ymax-ymin)) < 1e-6,
            'Bounds do not align with output resolution')
    transform = from_origin(xmin, ymax, res, res)
    records = []
    for path in files:
        require(path.stem in tiles, 'No metadata match: '+path.name)
        lid, gsd = tiles[path.stem]
        require(lid in lines, 'No flight line: '+str(lid))
        with rasterio.open(path) as ds:
            require(ds.crs is None or ds.crs.to_epsg() == 2056, 'Unexpected source CRS')
            require(ds.count == 4 and all(t == 'uint16' for t in ds.dtypes), 'Expected four uint16 bands')
            require(all(v is None for v in ds.nodatavals), 'Intrinsic NoData requires separate review')
            require(not any(c.name == 'alpha' for c in ds.colorinterp), 'Alpha source requires separate review')
            require(abs(ds.transform.b) < 1e-12 and abs(ds.transform.d) < 1e-12
                    and ds.transform.a > 0 and ds.transform.e < 0, 'Unexpected source transformation')
            require(all(abs(r-res) < 1e-8 for r in ds.res), 'Unexpected source resolution')
            require(gsd is not None and abs(gsd-res) < 1e-8, 'Metadata GSD differs')
            if not overlaps(tuple(ds.bounds), bounds):
                continue
            stat = path.stat()
            centre_x = (ds.bounds.left+ds.bounds.right)/2
            centre_y = (ds.bounds.bottom+ds.bounds.top)/2
            centre_distance = math.sqrt(float(squared_distance(np.array([centre_x]),
                np.array([centre_y]), lines[lid]['parts'])[0, 0]))
            tfw_candidates = [p for p in input_dir.iterdir()
                              if p.stem.lower() == path.stem.lower() and p.suffix.lower() == '.tfw']
            require(len(tfw_candidates) == 1, 'Expected one TFW for '+path.name)
            records.append(dict(source_id=len(records)+1, path=str(path.resolve()), file=path.name,
                line_id=lid, date=lines[lid]['date'], bounds=list(ds.bounds),
                size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                tfw_path=str(tfw_candidates[0].resolve()), tfw_sha256=digest(tfw_candidates[0]),
                original_crs=str(ds.crs), centre_to_line_m=centre_distance))
    require(records, 'No intersecting sources')
    out.mkdir(parents=True)
    for sub in ('aligned', 'masks', 'sources'):
        (out/sub).mkdir()
    manifest = dict(status='RUNNING', method='nearest associated finite flight-line geometry among valid sources',
        excluded=[BAD_TIFF], metadata_path=str(metadata.resolve()), metadata_sha256=digest(metadata),
        bounds=list(bounds), resolution_m=res, width=width, height=height,
        invalid_rule='All four output-sampled band values equal zero; not individual band zeros',
        tie_break='Ascending TIFF filename; equal distances within 1e-9 square metres retain first source',
        resampling='nearest neighbour onto common output grid; no spectral blending',
        crs='EPSG:2056; assigned for sources lacking a CRS, per product documentation',
        line_interpretation='BGDI_LIN treated as flight-strip centre lines, supported by visual overlay; heuristic, not viewing-angle measurement',
        band_semantics='Original band order retained; names not assigned by this script',
        references=[PRODUCT_URL], rasterio_version=rasterio.__version__, gdal_version=rasterio.__gdal_version__,
        sources=records)
    save_json(out/'manifest.json', manifest)
    profile = dict(driver='GTiff', width=width, height=height, crs='EPSG:2056', transform=transform,
        tiled=True, blockxsize=block, blockysize=block, compress='deflate', zlevel=1,
        BIGTIFF='YES', SPARSE_OK='TRUE')
    usage = np.zeros(len(records)+1, dtype='int64')
    uncovered = multiple = total = 0
    fallback = 0
    checks = []
    masked_vrts = []
    nblocks = math.ceil(width/block)*math.ceil(height/block)
    print(f'Sources: {len(records)}; grid: {width} x {height}; blocks: {nblocks}', flush=True)
    with rasterio.Env(GDAL_CACHEMAX=512*1024*1024), ExitStack() as stack:
        readers, masks = {}, {}
        for r in records:
            sid = r['source_id']
            src = stack.enter_context(rasterio.open(r['path']))
            aligned_path = out/'aligned'/f'source_{sid:03d}.vrt'
            with WarpedVRT(src, src_crs=src.crs or 'EPSG:2056', crs='EPSG:2056',
                    transform=transform, width=width, height=height,
                    src_nodata=None, nodata=None, resampling=Resampling.nearest,
                    warp_mem_limit=64) as aligned:
                rio_copy(aligned, aligned_path, driver='VRT')
            readers[sid] = stack.enter_context(rasterio.open(aligned_path))
            mask_path = out/'masks'/f'source_{sid:03d}.tif'
            masks[sid] = stack.enter_context(rasterio.open(mask_path, 'w', count=1, dtype='uint8', **profile))
            wrapped = out/'sources'/f'source_{sid:03d}.vrt'
            write_vrt(wrapped, [aligned_path], width, height, transform, mask_path)
            masked_vrts.append(wrapped)
        index = stack.enter_context(rasterio.open(out/'quellenindex.tif', 'w', count=2, dtype='uint16', **profile))
        index.set_band_description(1, 'Selected source ID; 0 = no valid source')
        index.set_band_description(2, 'Number of valid source images')
        coverage = stack.enter_context(rasterio.open(out/'gueltigkeitsmaske.tif', 'w', count=1, dtype='uint8', **profile))
        done = 0
        for row in range(0, height, block):
            h = min(block, height-row)
            yy = ymax-(row+np.arange(h)+0.5)*res
            for col in range(0, width, block):
                w = min(block, width-col)
                xx = xmin+(col+np.arange(w)+0.5)*res
                win = Window(col, row, w, h)
                wb = window_bounds(win, transform)
                candidates = [r for r in records if overlaps(r['bounds'], wb)]
                best = np.full((h, w), np.inf)
                nearest_geometric = np.full((h, w), np.inf)
                chosen = np.zeros((h, w), dtype='uint16')
                nvalid = np.zeros_like(chosen)
                line_distances = {}
                sample_expected = None
                sample_local = (h//2, w//2)
                for r in candidates:
                    lid, sid = r['line_id'], r['source_id']
                    if lid not in line_distances:
                        line_distances[lid] = squared_distance(xx, yy, lines[lid]['parts'])
                    d2 = line_distances[lid]
                    # Geometric comparison is restricted to this source footprint.
                    b = r['bounds']
                    footprint = ((yy[:, None] > b[1]) & (yy[:, None] <= b[3])
                                 & (xx[None, :] >= b[0]) & (xx[None, :] < b[2]))
                    np.minimum(nearest_geometric, np.where(footprint, d2, np.inf), out=nearest_geometric)
                    data = readers[sid].read(window=win)
                    valid = np.any(data != 0, axis=0) & footprint
                    nvalid += valid.astype('uint16')
                    take = valid & (d2 < best-1e-9)
                    chosen[take] = sid
                    best[take] = d2[take]
                    if take[sample_local]:
                        sample_expected = data[:, sample_local[0], sample_local[1]].tolist()
                for sid in np.unique(chosen):
                    if sid:
                        masks[int(sid)].write((chosen == sid).astype('uint8')*255, 1, window=win)
                index.write(chosen, 1, window=win)
                index.write(nvalid, 2, window=win)
                coverage.write((chosen != 0).astype('uint8')*255, 1, window=win)
                usage += np.bincount(chosen.ravel(), minlength=len(usage))
                uncovered += int((chosen == 0).sum())
                multiple += int((nvalid >= 2).sum())
                fallback += int(((chosen != 0) & (best > nearest_geometric+1e-9)).sum())
                total += w*h
                if done % max(1, nblocks//32) == 0:
                    checks.append(dict(col=col+sample_local[1], row=row+sample_local[0],
                        source_id=int(chosen[sample_local]), values=sample_expected))
                done += 1
                if done % 50 == 0 or done == nblocks:
                    print(f'Blocks {done}/{nblocks}; missing pixels so far: {uncovered}', flush=True)
    # All mask writers are closed before reading the composed dataset.
    mosaic = out/'SwissimageRS_fluglinien_v1.vrt'
    write_vrt(mosaic, masked_vrts, width, height, transform, out/'gueltigkeitsmaske.tif', True)
    with rasterio.open(mosaic) as ds:
        for check in checks:
            win = Window(check['col'], check['row'], 1, 1)
            values = ds.read(window=win)[:, 0, 0].tolist()
            valid = bool(ds.dataset_mask(window=win)[0, 0])
            require(valid == bool(check['source_id']), 'Final VRT coverage mask mismatch')
            if valid:
                require(values == check['values'], 'Final VRT differs from selected common four-band source')
            else:
                require(values == [0, 0, 0, 0], 'Uncovered pixel unexpectedly populated')
    for r in records:
        stat = Path(r['path']).stat()
        require(stat.st_size == r['size_bytes'] and stat.st_mtime_ns == r['mtime_ns'], 'Source changed during run')
        require(digest(r['tfw_path']) == r['tfw_sha256'], 'TFW changed during run')
    require(digest(metadata) == manifest['metadata_sha256'], 'Metadata changed during run')
    for r in records:
        r['selected_pixels'] = int(usage[r['source_id']])
        r['selected_area_m2'] = r['selected_pixels']*res*res
    csv_file(out/'quellenverwendung.csv', [{k:v for k,v in r.items() if k != 'bounds'} for r in records])
    csv_file(out/'kontrollpunkte.csv', checks)
    report = dict(total_pixels=total, valid_pixels=total-uncovered, missing_pixels=uncovered,
        valid_pct=100*(total-uncovered)/total, missing_area_m2=uncovered*res*res,
        multiple_valid_source_pixels=multiple, farther_line_used_because_nearer_invalid=fallback,
        verified_final_vrt_control_points=len(checks),
        coverage_definition='Every centre of the common output raster; invalid = all four sampled band values zero. Not proof of semantic or geometric correctness.',
        mosaic=str(mosaic.resolve()))
    save_json(out/'abdeckungsbericht.json', report)
    manifest['status'] = 'COMPLETE'
    manifest['coverage'] = report
    save_json(out/'manifest.json', manifest)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(f'COMPLETE: {out}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bounds', type=float, nargs=4, default=[2553000,1185000,2570000,1191000])
    p.add_argument('--resolution', type=float, default=0.1)
    p.add_argument('--block-size', type=int, default=1024)
    a = p.parse_args()
    require(a.block_size >= 16 and a.block_size % 16 == 0, 'Block size must be a multiple of 16')
    try:
        build(a.input, a.metadata, a.output, a.bounds, a.resolution, a.block_size)
    except Exception:
        if a.output.exists():
            (a.output/'FAILED.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
