"""Geometry-only surface sensitivity diagnostic; no model evaluation or training."""
import argparse
import csv
import hashlib
import json
import sqlite3
import struct
from contextlib import ExitStack
from pathlib import Path
import laspy
import numpy as np
from laspy.copc import Bounds


def surface(x, y, z, xmin, ymin, size):
    n = int(round(25 / size))
    ix = np.floor((x-xmin)/size).astype(np.int64)
    iy = np.floor((y-ymin)/size).astype(np.int64)
    ids = iy*n + ix
    maximum = np.full(n*n, -np.inf)
    np.maximum.at(maximum, ids, z)
    count = np.bincount(ids, minlength=n*n)
    return maximum[ids]-z, count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--lidar-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.output_dir.exists():
        raise RuntimeError('Output already exists; choose a new directory')
    with sqlite3.connect(f'file:{a.reference.resolve()}?mode=ro', uri=True) as c:
        col, crs = c.execute("SELECT column_name,srs_id FROM gpkg_geometry_columns WHERE table_name='untersuchungsquadrate'").fetchone()
        assert crs == 2056
        assert col.isidentifier()
        rows = c.execute(f'SELECT gebiet_id,"{col}" FROM untersuchungsquadrate').fetchall()
    areas = []
    for gid, blob in rows:
        flags = blob[3]
        assert blob[:2] == b'GP' and ((flags >> 1) & 7) in (1,2,3,4), 'Missing geometry envelope'
        xmin,xmax,ymin,ymax = struct.unpack(('<' if flags & 1 else '>')+'4d', blob[8:40])
        assert np.allclose([xmax-xmin,ymax-ymin], [25,25], rtol=0,atol=1e-6)
        areas.append((int(gid),xmin,ymin,xmax,ymax))
    assert len(areas)==12 and len({x[0] for x in areas})==12
    records=[]; sources={}
    a.output_dir.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        readers={}
        for gid,xmin,ymin,xmax,ymax in sorted(areas):
            key=f'{int(xmin)//1000}-{int(ymin)//1000}'
            if key not in readers:
                paths=list(a.lidar_dir.glob(f'*{key}*.copc.laz'))
                if len(paths)!=1:
                    raise RuntimeError(f'{key}: expected one COPC file, found {paths}')
                readers[key]=stack.enter_context(laspy.CopcReader.open(paths[0]))
                sources[key]=str(paths[0].resolve())
            pts=readers[key].query(bounds=Bounds(mins=np.array([xmin,ymin]),maxs=np.array([xmax,ymax])))
            x,y,z=map(np.asarray,(pts.x,pts.y,pts.z))
            inside=(x>=xmin)&(x<xmax)&(y>=ymin)&(y<ymax)
            # Remove standard noise classes and withheld points; never use target labels.
            noise=np.isin(np.asarray(pts.classification),[7,18])
            withheld=np.asarray(pts.withheld,dtype=bool)
            keep=inside&~noise&~withheld&np.isfinite(z)
            x,y,z=x[keep],y[keep],z[keep]
            if not len(z):raise RuntimeError(f'Area {gid}: no usable points')
            np.savez_compressed(a.output_dir/f'area_{gid:02d}_xyz.npz',x=x,y=y,z=z)
            for size in (0.25,0.5,1.0):
                dz,count=surface(x,y,z,xmin,ymin,size)
                occupied=count>0
                for tol in (0.1,0.25,0.5):
                    selected=dz<=tol+1e-8
                    records.append(dict(gebiet_id=gid,cell_m=size,tolerance_m=tol,
                        points=len(z),selected_points=int(selected.sum()),selected_percent=100*selected.mean(),
                        occupied_cells=int(occupied.sum()),total_cells=len(count),
                        singleton_cells=int((count==1).sum()),
                        excluded_noise_withheld=int((inside&(noise|withheld)).sum()),
                        dz_p50=float(np.quantile(dz,.5)),dz_p90=float(np.quantile(dz,.9))))
            print(f'Gebiet {gid:02d}: {len(z):,} Originalpunkte untersucht',flush=True)
    with (a.output_dir/'surface_diagnostic.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    meta=dict(complete=True,sources=sources,reference=str(a.reference.resolve()),
        reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),laspy=laspy.__version__,numpy=np.__version__,
        policy='full-resolution COPC, half-open 25m bounds; exclude noise classes 7/18 and withheld; cell maximum absolute Z',
        limitations=['Sparse cells may contain only ground below a crown; this is not a verified visibility mask.',
        'Maximum sensitive to remaining outliers; raster settings are candidates, not validated choices.',
        'Raw points before generated-label filtering; no model predictions or accuracy computed.',
        'No manual polygon assignment yet.'],configuration_selected=False)
    (a.output_dir/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('\nAggregiert ueber alle 12 Gebiete:',flush=True)
    for size in (.25,.5,1.):
        for tol in (.1,.25,.5):
            rr=[r for r in records if r['cell_m']==size and r['tolerance_m']==tol]
            total=sum(r['points'] for r in rr);selected=sum(r['selected_points'] for r in rr)
            print(f'Raster {size:.2f}m / Toleranz {tol:.2f}m: {selected:,}/{total:,} ({100*selected/total:.1f}%)')
    print('DIAGNOSE ERFOLGREICH; keine Konfiguration gewaehlt und keine Modellbewertung.')

if __name__=='__main__':main()
