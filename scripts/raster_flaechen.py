"""Rebuild the embedded lookup with GDAL/OGR + GEOS. Run with GIS, reference, report and output CSV paths."""
import sys,json,csv,hashlib
from osgeo import ogr
ogr.UseExceptions()
gis,ref,report,out=sys.argv[1:]
for p,h in zip([gis,ref,report],['14f599569bb19318db9efba0d0b5637e3bacf37ed5087de7c782f77f3f1f9318','b6c8d97d0cbf8d642077f08ea099d3bcff3f00183b3c683e469f2b8b6038bc43','e62a5f29eccda37fcc519664868fefd1e32eaeb8c959825740e516c037b04852']):
 if hashlib.sha256(open(p,'rb').read()).hexdigest()!=h: raise ValueError(p)
ds=[ogr.Open(p) for p in [ref,gis]]
def box(x,y,w):
 return ogr.CreateGeometryFromWkt(f'POLYGON(({x} {y},{x+w} {y},{x+w} {y+w},{x} {y+w},{x} {y}))')
def add(a,g):
 if g.GetGeometryName()=='POLYGON' and g.Area()>0:a.AddGeometry(g)
 elif g.GetGeometryName() in ('MULTIPOLYGON','GEOMETRYCOLLECTION'):
  for h in g:add(a,h)
def union(gs):
 a=ogr.Geometry(ogr.wkbMultiPolygon)
 for g in gs:add(a,g)
 return a.UnionCascaded() if a.GetGeometryCount() else ogr.Geometry(ogr.wkbPolygon)
def areas(d,q,manual):
 l=d.GetLayer();l.SetSpatialFilter(q);groups={}
 for f in l:
  key=f['klasse'] if manual else 1-int(f['gridcode'])
  groups.setdefault(key,[]).append(f.geometry().Intersection(q))
 groups={k:union(v) for k,v in groups.items()}
 result=[]
 for keys in ([['water','low_vegetation','unsealed_surface'],['impervious']] if manual else [[0],[1]]):
  # Discard conflicting classes and excluded reference polygons before summing.
  result.append(union([g.Difference(union([v for j,v in groups.items() if j!=k])) for k,g in groups.items() if k in keys]))
 return result
def fraction(g,q):
 if g.IsEmpty() or not g.Intersects(q):return 0.
 if g.Contains(q):return 1.
 return round(g.Intersection(q).Area()*4,8)
with open(out,'w',newline='') as stream:
 w=csv.writer(stream,delimiter=';',lineterminator='\n')
 w.writerow('tile x_min y_min ref_0 ref_1 gis_0 gis_1'.split())
 for s in json.load(open(report))['selections']:
  x,y=s['xmin'],s['ymin'];q=box(x,y,25)
  gs=areas(ds[0],q,True)+areas(ds[1],q,False)
  for row in range(50):
   for col in range(50):
    a,b=x+col/2,y+row/2;c=box(a,b,.5)
    z=[fraction(g,c) for g in gs]
    if max(sum(z[:2]),sum(z[2:]))>1.000001:raise ValueError(z)
    w.writerow([s['gebiet_id'],a,b,*z])
