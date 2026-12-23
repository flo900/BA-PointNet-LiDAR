#!/bin/bash
#SBATCH --job-name=pa_rs20
#SBATCH --partition=earth-3
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/pa_rs20_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/pa_rs20_%j.out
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
vrt=Path('data/intermediate/solothurn/swissimagers_fluglinien_v1_1439253/SwissimageRS_fluglinien_v1.vrt')
csvfile=qa/'solothurn_test_v4_1509085/tiles.csv'
def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)
check(vrt.is_file(),f'VRT fehlt: {vrt}')
with csvfile.open(encoding='utf-8-sig') as stream:
    rows=list(csv.DictReader(stream,delimiter=';'))
check(len(rows)==20 and {int(r['Tile_NR']) for r in rows}==set(range(1,21)),'Tile-IDs prüfen')
out=qa/('payerne_rs20_'+os.environ['SLURM_JOB_ID'])
out.mkdir(exist_ok=False)
dest=out/'Payerne_RS_20_Tiles.zip'
partial=dest.with_suffix('.part')
with rio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_CACHEMAX=256*1024**2), rio.open(vrt) as src:
    print('Raster:',src.crs,src.res,src.count,src.dtypes,src.bounds)
    check(src.crs.to_epsg()==2056 and np.allclose([src.transform.a,src.transform.b],[0.1,0]) and
          np.allclose([src.transform.d,src.transform.e],[0,-0.1]),'Erwartet LV95, 10 cm, nordorientiert')
    check(src.count==4 and set(src.dtypes)=={'uint16'},'Erwartet vier UInt16-Bänder')
    with tempfile.TemporaryDirectory(dir=str(out)) as tmp, zipfile.ZipFile(partial,'x') as z:
        for r in rows:
            i=int(r['Tile_NR'])
            x,y=float(r['xmin']),float(r['ymin'])
            col,row=(~src.transform)*(x-50,y+75)
            # Nächstes Pixelgitter, keine Interpolation. Puffer ausserhalb als NoData.
            left,top=round(col),round(row)
            size=1250
            target=Window(left,top,size,size)
            tr=src.window_transform(target)
            w=target.intersection(Window(0,0,src.width,src.height))
            dx,dy=int(w.col_off-left),int(w.row_off-top)
            region=np.s_[dy:dy+int(w.height),dx:dx+int(w.width)]
            data=np.zeros((4,size,size),dtype='uint16')
            mask=np.zeros((size,size),dtype='uint8')
            data[:,region[0],region[1]]=src.read(window=w)
            mask[region]=src.dataset_mask(window=w)
            core=mask[500:750,500:750]
            check(core.any(),f'Tile {i}: keine gültigen Bilddaten im Kern')
            path=Path(tmp)/f'Payerne_RS_Tile_{i:02d}.tif'
            with rio.open(path,'w',driver='GTiff',crs=src.crs,transform=tr,
                          width=size,height=size,count=4,dtype='uint16',
                          compress='deflate',predictor=2,tiled=True,photometric='MINISBLACK') as ds:
                ds.write(data)
                ds.write_mask(mask)
                for j,desc in enumerate(src.descriptions,1):
                    if desc: ds.set_band_description(j,desc)
            check(not Path(str(path)+'.msk').exists(),'Externe Maske statt interner Maske')
            with rio.open(path) as test:
                check(test.crs==src.crs and test.transform.almost_equals(tr) and
                      np.array_equal(test.read(),data) and np.array_equal(test.dataset_mask(),mask),
                      f'Kontrolle fehlgeschlagen: Tile {i}')
            z.write(path,path.name)
            print(f'Tile {i:02d}: gültige Pixel im Kern {np.count_nonzero(core)}/{core.size}, ausserhalb VRT {size**2-int(w.width*w.height)}')
            path.unlink()
with zipfile.ZipFile(partial) as z:
    check(len(z.namelist())==20 and z.testzip() is None,'ZIP-Prüfung')
partial.rename(dest)
print(f'FERTIG: {dest.resolve()} ({dest.stat().st_size/1e6:.1f} MB)')
PY
