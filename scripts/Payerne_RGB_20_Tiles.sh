#!/bin/bash
#SBATCH --job-name=pa_rgb20
#SBATCH --partition=earth-3
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/pa_rgb20_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/pa_rgb20_%j.out
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin:$PATH"
cd /cfs/earth/scratch/troxlflo/BA
/cfs/earth/scratch/troxlflo/.conda/envs/ba_rgb/bin/python -u - <<'PY'
from pathlib import Path
import csv, os, zipfile, tempfile
import numpy as np
import rasterio as rio
from rasterio.windows import Window

qa=Path('data/qa')
from rasterio.transform import from_origin
from rasterio.enums import ColorInterp
from rasterio.io import MemoryFile
from contextlib import ExitStack

def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)

rgb=Path('data/raw/solothurn/SwissimageRGB')
csvfile=qa/'solothurn_test_v4_1509085/tiles.csv'
rs=qa/'payerne_rs20_1525319/Payerne_RS_20_Tiles.zip'
with csvfile.open(encoding='utf-8-sig') as stream:
    rows=list(csv.DictReader(stream,delimiter=';'))
check(len(rows)==20 and {int(r['Tile_NR']) for r in rows}==set(range(1,21)),'Tile-IDs prüfen')
files=sorted(p for p in rgb.rglob('*') if p.suffix.lower() in ('.tif','.tiff') and '2023' in p.name)
check(files,f'Keine RGB-TIFFs 2023 unter {rgb.resolve()}')
out=qa/('payerne_rgb20_'+os.environ['SLURM_JOB_ID'])
out.mkdir(exist_ok=False)
dest=out/'Payerne_RGB_20_Tiles.zip'
partial=dest.with_suffix('.part')
with rio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_CACHEMAX=256*1024**2), ExitStack() as stack:
    archive=stack.enter_context(zipfile.ZipFile(rs)) if rs.is_file() else None
    print('RGB-TIFFs:',len(files),'| Gittervergleich mit RS-Job 1525319:',bool(archive))
    sources=[]
    for p in files:
        with rio.open(p) as ds:
            check(ds.crs and ds.crs.to_epsg()==2056 and ds.count>=3 and
                  ds.dtypes[:3]==('uint8',)*3 and
                  np.allclose([ds.transform.a,ds.transform.b,ds.transform.d,ds.transform.e],[.1,0,0,-.1]),
                  f'Unerwartetes Bildformat: {p}')
            sources.append((p,ds.bounds))
    with tempfile.TemporaryDirectory(dir=str(out)) as tmp, zipfile.ZipFile(partial,'x') as z:
        for r in rows:
            i=int(r['Tile_NR'])
            x,y=float(r['xmin']),float(r['ymin'])
            tr=from_origin(x-50,y+75,.1,.1)
            if archive:
                with MemoryFile(archive.read(f'Payerne_RS_Tile_{i:02d}.tif')) as mem, mem.open() as ref:
                    check(ref.crs.to_epsg()==2056 and ref.shape==(1250,1250) and
                          ref.transform.almost_equals(tr),f'Tile {i}: abweichendes RS-Gitter')
            data=np.zeros((3,1250,1250),dtype='uint8')
            mask=np.zeros((1250,1250),dtype='uint8')
            for p,b in sources:
                if b.right<=x-50 or b.left>=x+75 or b.top<=y-50 or b.bottom>=y+75:
                    continue
                with rio.open(p) as src:
                    dx,dy=(~tr)*(b.left,b.top)
                    check(abs(dx-round(dx))<1e-5 and abs(dy-round(dy))<1e-5,f'Pixelversatz: {p}')
                    dx,dy=round(dx),round(dy)
                    l,t=max(0,dx),max(0,dy)
                    right,bottom=min(1250,dx+src.width),min(1250,dy+src.height)
                    if right<=l or bottom<=t: continue
                    w=Window(l-dx,t-dy,right-l,bottom-t)
                    m=src.dataset_mask(window=w)>0
                    region=mask[t:bottom,l:right]
                    check(not np.any(m & (region>0)),f'Doppelte Abdeckung: {p}')
                    order=[ColorInterp.red,ColorInterp.green,ColorInterp.blue]
                    bands=[src.colorinterp.index(c)+1 for c in order] if all(c in src.colorinterp for c in order) else [1,2,3]
                    block=data[:,t:bottom,l:right]
                    block[:,m]=src.read(bands,window=w)[:,m]
                    region[m]=255
                    print(f'{i:02d} Quelle: {p.name}')
            check(mask[500:750,500:750].all(),f'Tile {i}: Lücke im Testtile')
            path=Path(tmp)/f'Payerne_RGB_Tile_{i:02d}.tif'
            with rio.open(path,'w',driver='GTiff',crs='EPSG:2056',transform=tr,
                          width=1250,height=1250,count=3,dtype='uint8',
                          compress='deflate',predictor=2,tiled=True,photometric='RGB') as ds:
                ds.write(data)
                ds.write_mask(mask)
            check(not Path(str(path)+'.msk').exists(),'Externe Maske statt interner Maske')
            with rio.open(path) as test:
                check(test.crs.to_epsg()==2056 and test.transform.almost_equals(tr) and
                      np.array_equal(test.read(),data) and np.array_equal(test.dataset_mask(),mask),
                      f'Kontrolle fehlgeschlagen: Tile {i}')
            z.write(path,path.name)
            print(f'Tile {i:02d}: Kern vollständig, fehlende Pufferpixel: {mask.size-np.count_nonzero(mask)}')
            path.unlink()
with zipfile.ZipFile(partial) as z:
    check(len(z.namelist())==20 and z.testzip() is None,'ZIP-Prüfung')
partial.rename(dest)
print(f'FERTIG: {dest.resolve()} ({dest.stat().st_size/1e6:.1f} MB)')
PY
