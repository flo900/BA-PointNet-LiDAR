"""Small synthetic integration test for the GDAL/Rasterio environment in use."""
from pathlib import Path
from contextlib import redirect_stdout
import io
import sqlite3
import struct
import tempfile

import numpy as np
import rasterio
from rasterio.transform import from_origin

from swissimagers_mosaik_fluglinien_v1 import build, BAD_TIFF


def main():
    with tempfile.TemporaryDirectory(prefix='swissimagers_selftest_') as tmp:
        root = Path(tmp)
        src = root/'input'
        src.mkdir()
        meta = root/'metadata.gpkg'
        x0, y0 = 2553000.0, 1185000.0
        transform = from_origin(x0, y0+8, .1, .1)
        a = np.stack([np.full((80,80), v, dtype='uint16') for v in [100,200,300,400]])
        b = np.stack([np.full((80,80), v, dtype='uint16') for v in [1000,2000,3000,4000]])
        c = np.stack([np.full((80,80), v, dtype='uint16') for v in [11,22,33,44]])
        a[:,8:16,8:16] = 0
        a[0,20:24,20:24] = 0
        for data in (a,b,c):
            data[:,72:,72:] = 0
        for name, data in [('A',a),('B',b),('C',c)]:
            with rasterio.open(src/(name+'.tif'), 'w', driver='GTiff', width=80,
                    height=80, count=4, dtype='uint16', transform=transform) as dst:
                dst.write(data)
            (src/(name+'.tfw')).write_text('.1\n0\n0\n-.1\n2553000.05\n1185007.95\n')
        (src/BAD_TIFF).write_text('excluded invalid file must not be opened')

        def geom(y):
            return (b'GP'+bytes([0,1])+struct.pack('<i',2056)
                    +struct.pack('<BII',1,5,1)+struct.pack('<BII',1,2,2)
                    +struct.pack('<dddd',x0,y,x0+8,y))

        with sqlite3.connect(meta) as db:
            db.executescript('CREATE TABLE gpkg_geometry_columns(table_name TEXT,srs_id INTEGER);'
                'CREATE TABLE SIRSTILE(TILE_ID TEXT,LINE_ID TEXT,GSD_REAL REAL);'
                'CREATE TABLE BGDI_LIN(LINE_ID TEXT,FLIGHTDATE TEXT,Shape BLOB);')
            db.executemany('INSERT INTO gpkg_geometry_columns VALUES (?,2056)',
                           [('SIRSTILE',),('BGDI_LIN',)])
            db.executemany('INSERT INTO SIRSTILE VALUES (?,?,.1)', [('A','LA'),('B','LB'),('C','LA')])
            db.executemany('INSERT INTO BGDI_LIN VALUES (?,?,?)',
                [('LA','2023-05-27',geom(y0+6)),('LB','2023-05-29',geom(y0+2))])
        out = root/'output'
        with redirect_stdout(io.StringIO()):
            build(src, meta, out, (x0,y0,x0+8,y0+8), .1, 16)
        with rasterio.open(out/'SwissimageRS_fluglinien_v1.vrt') as ds:
            data, mask = ds.read(), ds.dataset_mask()
            assert data[:,5,5].tolist() == [100,200,300,400], 'Line selection / filename tie'
            assert data[:,10,10].tolist() == [11,22,33,44], 'Fallback to valid same-line image'
            assert data[:,60,5].tolist() == [1000,2000,3000,4000], 'Nearest line selection'
            assert data[:,21,21].tolist() == [0,200,300,400], 'Single-band zero must be retained'
            assert data[:,75,75].tolist() == [0,0,0,0] and mask[75,75] == 0
            assert mask[21,21] == 255 and int((mask == 0).sum()) == 64
        # Without C, the more distant but valid line must fill A's empty patch.
        src2 = root/'input2'
        src2.mkdir()
        for name in ('A','B'):
            for ext in ('.tif','.tfw'):
                (src2/(name+ext)).symlink_to(src/(name+ext))
        out2 = root/'output2'
        with redirect_stdout(io.StringIO()):
            build(src2, meta, out2, (x0,y0,x0+8,y0+8), .1, 16)
        with rasterio.open(out2/'SwissimageRS_fluglinien_v1.vrt') as ds:
            assert ds.read()[:,10,10].tolist() == [1000,2000,3000,4000], 'Fallback to farther valid line'
    print('SELF-TEST OK: nearest line, ties, fallback, common bands, single zero, missing mask, VRT reading.', flush=True)


if __name__ == '__main__':
    main()
