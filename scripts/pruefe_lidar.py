"""Read-only SwissSURFACE3D QA for kilometre-aligned rectangular LV95 areas."""
import argparse
import csv
import json
import re
import shutil
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from laspy import CopcReader
from laspy.copc import Bounds

KEEP = (2, 3, 6, 9, 17, 26)


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
        w.writeheader()
        w.writerows(rows)


def polygon(x, y, n):
    return f'POLYGON (({x} {y},{x+n} {y},{x+n} {y+n},{x} {y+n},{x} {y}))'


def inspect(path, key):
    x0, y0 = (i*1000 for i in key)
    grid = np.zeros((40,40,3), dtype=np.int64)
    hist = np.zeros(256, dtype=np.int64)
    with CopcReader.open(path) as reader:
        h = reader.header
        crs = h.parse_crs()
        epsg = 'unknown'
        if crs is not None:
            horizontal = crs.sub_crs_list[0] if crs.is_compound else crs
            epsg = str(horizontal.to_epsg() or 'unknown')
        if epsg not in ('2056','unknown'):
            raise ValueError(f'Unexpected horizontal CRS {epsg}')
        required = {'X','Y','Z','classification','intensity','number_of_returns','return_number','scan_angle'}
        missing = required-set(h.point_format.dimension_names)
        if missing:
            raise ValueError(f'Missing fields {missing}')
        if not h.point_count:
            raise ValueError('Empty file')
        # Include the header extent on outer strips to detect out-of-tile points.
        for i in range(10):
            low = y0+100*i if i else min(y0,h.mins[1])
            high = y0+100*(i+1) if i<9 else max(y0+1000,h.maxs[1])+1
            bounds = Bounds(mins=np.array([min(x0,h.mins[0])-1,low-1]),
                            maxs=np.array([max(x0+1000,h.maxs[0])+1,high+1]))
            pts = reader.query(bounds=bounds)
            x,y = np.asarray(pts.x),np.asarray(pts.y)
            sel = (y>=low)&(y<high)
            x,y = x[sel]-x0,y[sel]-y0
            c = np.asarray(pts.classification)[sel]
            hist += np.bincount(c,minlength=256)
            ok = (x>=0)&(x<1000)&(y>=0)&(y<1000)
            ids = (y[ok]//25).astype(int)*40+(x[ok]//25).astype(int)
            for j,v in enumerate((ids,ids[np.isin(c[ok],KEEP)],ids[c[ok]==2])):
                grid[:,:,j] += np.bincount(v,minlength=1600).reshape(40,40)
        if hist.sum()!=h.point_count:
            raise ValueError(f'Read {hist.sum()}, header {h.point_count}')
    return grid,hist,epsg


def summarise(aoi, grids, listed, errors, out):
    x0,y0,x1,y1 = [int(aoi[k]) for k in ('xmin','ymin','xmax','ymax')]
    if any(v%1000 for v in (x0,y0,x1,y1)) or x1<=x0 or y1<=y0:
        raise ValueError('Expected kilometre-aligned rectangle')
    whole = np.zeros(((y1-y0)//25+2,(x1-x0)//25+2,3),dtype=np.int64)
    known = np.zeros(whole.shape[:2],bool)
    cells = []
    for x in range(x0-1000,x1+1000,1000):
        for y in range(y0-1000,y1+1000,1000):
            k = x//1000,y//1000
            inside = x0<=x<x1 and y0<=y<y1
            state = 'ok' if k in grids else 'error' if k in errors else 'missing_file' if k in listed else 'not_listed'
            cells.append(dict(tile=f'{k[0]}-{k[1]}',zone='aoi' if inside else 'buffer',
                              status=state,wkt=polygon(x,y,1000)))
            if k in grids:
                xx,yy = (x-x0)//25+1,(y-y0)//25+1
                a,b = max(xx,0),max(yy,0)
                r,s = min(xx+40,whole.shape[1]),min(yy+40,whole.shape[0])
                whole[b:s,a:r] = grids[k][b-yy:s-yy,a-xx:r-xx]
                known[b:s,a:r] = True
    write(out/'kacheln_1km.csv',cells)
    chunks,counts = [],Counter()
    with (out/'tiles_25m.csv').open('w',newline='') as fp:
        w=csv.writer(fp,delimiter=';')
        w.writerow(['xmin','ymin','raw','kept','ground','status','wkt'])
        for y in range(y0,y1,100):
            for x in range(x0,x1,100):
                i,j=(x-x0)//25,(y-y0)//25
                n=int(whole[j:j+6,i:i+6,2].sum())
                full=bool(known[j:j+6,i:i+6].all())
                present=bool(known[j+1,i+1])
                chunks.append(dict(xmin=x,ymin=y,source=int(present),buffer_complete=int(full),
                                   ground_available=n,below_8=int(n<8),wkt=polygon(x,y,100)))
                for dy in range(4):
                    for dx in range(4):
                        raw,kept,g=whole[j+1+dy,i+1+dx]
                        state=('no_source' if not present else 'empty' if not kept else
                               'no_ground' if n<8 else 'below_minimum' if kept<4000 else 'eligible')
                        counts[state]+=1
                        tx,ty=x+dx*25,y+dy*25
                        w.writerow([tx,ty,*([raw,kept,g] if present else ['','','']),state,polygon(tx,ty,25)])
    write(out/'chunks_100m.csv',chunks)
    return dict(missing_aoi=[r['tile'] for r in cells if r['zone']=='aoi' and r['status']!='ok'],
                available_aoi_points=int(whole[1:-1,1:-1,0].sum()),
                available_aoi_ground=int(whole[1:-1,1:-1,2].sum()),
                chunks_with_source_incomplete_buffer=sum(r['source'] and not r['buffer_complete'] for r in chunks),
                chunks_with_source_below_8_ground=sum(r['source'] and r['below_8'] for r in chunks),
                tiles_25m=dict(counts))


def main():
    p=argparse.ArgumentParser()
    for name in ('config','urls','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    directory=Path(cfg['lidar']['directory'])
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy(args.config,out/'config.yaml')
    shutil.copy(args.urls,out/'urls.csv')
    names=[Path(u.strip()).name for u in args.urls.read_text(encoding='utf-8-sig').splitlines() if u.strip()]
    if not names or not directory.is_dir():
        raise ValueError('Input missing')
    listed,grids,errors,rows,classes={}, {}, {}, [], []
    for name in names:
        match=re.fullmatch(r'swisssurface3d_(\d{4})_(\d+)-(\d+)_2056_5728\.copc\.laz',name)
        if not match:
            raise ValueError(name)
        year,x,y=map(int,match.groups())
        if (x,y) in listed:
            raise ValueError('Duplicate tile '+name)
        listed[x,y]=(year,name)
    extras=sorted({f.name for f in directory.glob('*.copc.laz')}-set(names))
    for num,(key,(year,name)) in enumerate(listed.items(),1):
        print(f'{num}/{len(names)} {name}',flush=True)
        try:
            grid,hist,epsg=inspect(directory/name,key)
            grids[key]=grid
            raw,kept,ground=map(int,grid.sum(axis=(0,1)))
            rows.append(dict(file=name,year_id=year,epsg=epsg,points=int(hist.sum()),inside=raw,
                             outside=int(hist.sum())-raw,points_m2=raw/1e6,ground=ground,
                             ground_m2=ground/1e6,kept=kept,excluded=raw-kept))
            for code in np.flatnonzero(hist):
                classes.append(dict(file=name,las=int(code),points=int(hist[code]),keep=int(code in KEEP)))
        except Exception as exc:
            traceback.print_exc()
            errors[key]=str(exc)
    if rows:
        write(out/'dateien.csv',rows)
        write(out/'las_klassen.csv',classes)
    result=summarise(cfg['aoi'],grids,listed,errors,out)
    result.update(expected=len(names),read_ok=len(rows),errors={listed[k][1]:v for k,v in errors.items()},
                  extra_files=extras,unknown_crs=sum(r['epsg']=='unknown' for r in rows),
                  outside_nominal_tile=sum(r['outside'] for r in rows))
    txt=json.dumps(result,indent=2)
    (out/'bericht.json').write_text(txt+'\n')
    print(txt,flush=True)
    if errors:
        raise RuntimeError('Incomplete QA: see bericht.json')
    print('COMPLETE',out)


if __name__=='__main__':
    main()
