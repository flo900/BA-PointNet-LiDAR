"""Existing GeoPackage polygon reader and point inclusion rules."""
import numpy as np

def require(ok,msg):
    if not ok: raise ValueError(msg)

import sqlite3
import struct

def decode_geom(blob):
    """Read standard 2D polygon/multipolygon GeoPackage WKB, no GIS dependency."""
    require(blob[:2] == b'GP', 'Invalid GeoPackage geometry')
    env=(blob[3]>>1)&7
    offset=8+{0:0,1:32,2:48,3:48,4:64}[env]
    def read(pos):
        order='<' if blob[pos]==1 else '>'
        kind=struct.unpack_from(order+'I',blob,pos+1)[0];pos+=5
        require(kind in (3,6), 'Expected 2D Polygon/MultiPolygon')
        n=struct.unpack_from(order+'I',blob,pos)[0];pos+=4
        if kind==3:
            rings=[]
            for _ in range(n):
                m=struct.unpack_from(order+'I',blob,pos)[0];pos+=4
                rings.append(np.frombuffer(blob,dtype=order+'f8',count=m*2,offset=pos).reshape(m,2).copy());pos+=m*16
            return [rings],pos
        polygons=[]
        for _ in range(n):
            parts,pos=read(pos);polygons.extend(parts)
        return polygons,pos
    polygons,end=read(offset)
    require(end==len(blob),'Unexpected geometry payload')
    return polygons


def inside_ring(x,y,ring):
    inside=np.zeros(len(x),dtype=bool);boundary=inside.copy()
    for a,b in zip(ring[:-1],ring[1:]):
        dx,dy=b-a;length2=dx*dx+dy*dy
        if length2==0:continue
        t=np.clip(((x-a[0])*dx+(y-a[1])*dy)/length2,0,1)
        boundary |= (x-a[0]-t*dx)**2+(y-a[1]-t*dy)**2 <= 1e-12
        if dy!=0:
            crossing=((a[1]>y)!=(b[1]>y))
            inside ^= crossing & (x < a[0]+(y-a[1])*dx/dy)
    return inside,boundary


def inside_geom(x,y,polygons):
    total=np.zeros(len(x),bool);edge=total.copy()
    for rings in polygons:
        if not rings:continue
        hit,b=inside_ring(x,y,rings[0]);edge|=b
        for ring in rings[1:]:
            hole,b=inside_ring(x,y,ring);hit &= ~hole;edge|=b
        total|=hit
    return total,edge


def read_gpkg(path,layer):
    with sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True) as c:
        c.row_factory=sqlite3.Row
        col,crs=c.execute('SELECT column_name,srs_id FROM gpkg_geometry_columns WHERE table_name=?',(layer,)).fetchone()
        require(crs==2056 and col.isidentifier(),'Invalid reference CRS/column')
        return [(dict(r),decode_geom(r[col])) for r in c.execute('SELECT * FROM '+layer)]
