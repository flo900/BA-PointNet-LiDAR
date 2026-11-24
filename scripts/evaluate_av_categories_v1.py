"""Read-only AV attribution of three frozen model predictions; no training.

Dependencies: NumPy; Rasterio's existing native GDAL (no osgeo/Shapely).
Uses GDAL's documented C geometry API for CURVEPOLYGON linearization.
Point-in-polygon is evaluated at actual XY, without rasterization.
"""
import argparse
import csv
import ctypes as ct
import ctypes.util
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys
import numpy as np

RUNS = ["train_split_B_b24_1065610", "rgb_search_v1_1077691_5",
        "paired_gravel_v2_1147219_1"]
FROZEN_INDICES = [122,540,616,222,199,868,729,844,154,377,581,768,594,741,703,488,662,856,739,605]
GEBIETE = list(range(13,31)) + [32,33]
CLASSES = ["water", "tree_canopy", "low_vegetation", "impervious", "buildings", "unsealed_surface"]
BASE = Path('/cfs/earth/scratch/troxlflo/BA')

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''): h.update(b)
    return h.hexdigest()

class GDAL:
    def __init__(self, explicit=None):
        candidates=[]
        if explicit: candidates=[explicit]
        else:
            try:
                import rasterio
                self.rasterio_version=rasterio.__version__
            except ImportError:
                self.rasterio_version=None
            maps=Path('/proc/self/maps')
            if maps.exists():
                candidates=sorted({l.split()[-1] for l in maps.read_text().splitlines()
                                   if 'libgdal' in l and l.split()[-1].startswith('/')})
            if not candidates:
                lib=ct.util.find_library('gdal')
                if lib: candidates=[lib]
        require(len(candidates)==1, 'Native GDAL nicht eindeutig gefunden: '+str(candidates))
        self.path=candidates[0];self.lib=ct.CDLL(self.path)
        self.repairs=[]
        signatures={
          'OGR_G_CreateFromWkb':([ct.c_void_p,ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_int],ct.c_int),
          'OGR_G_GetLinearGeometry':([ct.c_void_p,ct.c_double,ct.c_void_p],ct.c_void_p),
          'OGR_G_DestroyGeometry':([ct.c_void_p],None),
          'OGR_G_ExportToJson':([ct.c_void_p],ct.c_void_p),
          'OGR_G_IsValid':([ct.c_void_p],ct.c_int),
          'OGR_G_GetEnvelope':([ct.c_void_p,ct.POINTER(ct.c_double)],None),
          'OGR_G_MakeValid':([ct.c_void_p],ct.c_void_p),
          'OGR_G_Area':([ct.c_void_p],ct.c_double),
          'VSIFree':([ct.c_void_p],None),
          'GDALVersionInfo':([ct.c_char_p],ct.c_char_p),
        }
        for name,(args,result) in signatures.items():
            f=getattr(self.lib,name);f.argtypes=args;f.restype=result
        self.version=self.lib.GDALVersionInfo(b'RELEASE_NAME').decode()

    def linear(self,wkb,angle,rects=None,fid=None):
        buf=ct.create_string_buffer(wkb);g=ct.c_void_p();lin=None;ptr=None
        code=self.lib.OGR_G_CreateFromWkb(buf,None,ct.byref(g),len(wkb))
        require(code==0 and g.value, 'GDAL konnte WKB nicht lesen')
        try:
            if rects is not None:
                env=(ct.c_double*4)()
                self.lib.OGR_G_GetEnvelope(g,env)
                if not any(env[0]<=r[2] and env[1]>=r[0] and env[2]<=r[3] and env[3]>=r[1] for r in rects):
                    return None
            lin=self.lib.OGR_G_GetLinearGeometry(g,angle,None)
            require(lin,'GDAL-Linearisierung fehlgeschlagen')
            if self.lib.OGR_G_IsValid(lin)!=1:
                before_ptr=self.lib.OGR_G_ExportToJson(lin)
                require(before_ptr,'Geometrie vor Reparatur nicht exportierbar')
                try:before=json.loads(ct.string_at(before_ptr).decode())
                finally:self.lib.VSIFree(before_ptr)
                area_before=float(self.lib.OGR_G_Area(lin))
                fixed=self.lib.OGR_G_MakeValid(lin)
                require(fixed,'MakeValid fehlgeschlagen; Originaldatei unveraendert')
                self.lib.OGR_G_DestroyGeometry(lin);lin=fixed
                require(self.lib.OGR_G_IsValid(lin)==1,'Auch reparierte Geometrie ungueltig')
                record=dict(fid=fid,area_before_m2=area_before,area_after_m2=float(self.lib.OGR_G_Area(lin)),before=before)
            else:record=None
            ptr=self.lib.OGR_G_ExportToJson(lin)
            require(ptr,'GDAL-GeoJSON fehlgeschlagen')
            geo=json.loads(ct.string_at(ptr).decode())
            require(geo['type'] in ('Polygon','MultiPolygon'), 'Unerwarteter Geometrietyp '+geo['type'])
            if record is not None:
                record['after']=geo;self.repairs.append(record)
                print(f'AV FID {fid}: MakeValid im Speicher; Flaeche {record["area_before_m2"]:.6f} -> {record["area_after_m2"]:.6f} m2',flush=True)
            return geo
        finally:
            if ptr:self.lib.VSIFree(ptr)
            if lin:self.lib.OGR_G_DestroyGeometry(lin)
            self.lib.OGR_G_DestroyGeometry(g)

def unpack_gpkg(blob):
    require(blob is not None and len(blob)>=8 and blob[:2]==b'GP','Kein GeoPackage-Geometrieheader')
    flags=blob[3];endian='<' if flags&1 else '>'
    require(not flags&16, 'Leere Geometrie')
    # Extended GPKG geometries (e.g. curve extensions) are delegated to OGR.
    require(struct.unpack(endian+'i',blob[4:8])[0]==2056,'Geometrie nicht EPSG:2056')
    env=(flags>>1)&7;length={0:0,1:32,2:48,3:48,4:64}
    require(env in length,'Unerwarteter GPKG-Envelope')
    return blob[8+length[env]:]

def polygons(geo):
    return [geo['coordinates']] if geo['type']=='Polygon' else geo['coordinates']

def ring_test(x,y,ring,tol):
    """Strict interior and segment-distance boundary test; includes closing edge."""
    r=np.asarray(ring,dtype=float)[:,:2]
    require(len(r)>=4 and np.isfinite(r).all() and np.allclose(r[0],r[-1],rtol=0,atol=1e-9),'Ungueltiger Ring')
    inside=np.zeros(len(x),bool);edge=np.zeros(len(x),bool)
    # Translate to a local origin to reduce cancellation with LV95 coordinates.
    ox,oy=r[0];xx=x-ox;yy=y-oy;r=r-[ox,oy]
    for a,b in zip(r[:-1],r[1:]):
        dx,dy=b-a;den=dx*dx+dy*dy
        if den==0:continue
        t=np.clip(((xx-a[0])*dx+(yy-a[1])*dy)/den,0,1)
        edge |= (xx-a[0]-t*dx)**2+(yy-a[1]-t*dy)**2 <= tol*tol
        if dy!=0:
            inside ^= ((a[1]>yy)!=(b[1]>yy)) & (xx < a[0]+(yy-a[1])*dx/dy)
    return inside,edge

def polygon_test(x,y,poly,tol):
    inside,edge=ring_test(x,y,poly[0],tol)
    for hole in poly[1:]:
        hit,boundary=ring_test(x,y,hole,tol);inside &= ~hit;edge |= boundary
    return inside & ~edge,edge

def bbox(poly):
    xy=np.asarray(poly[0],dtype=float)[:,:2]
    return xy[:,0].min(),xy[:,1].min(),xy[:,0].max(),xy[:,1].max()

def load_av(path,gdal,angle,rects):
    result=[];catalog={};skipped=0;curves=0
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        spec=db.execute("SELECT column_name,srs_id FROM gpkg_geometry_columns WHERE table_name='target'").fetchone()
        require(spec is not None and spec[1]==2056,'AV-Layer target/CRS fehlt oder abweichend')
        geom=spec[0];quoted='"'+geom.replace('"','""')+'"'
        rt='rtree_target_'+geom
        has_index=db.execute("SELECT 1 FROM sqlite_master WHERE name=?",(rt,)).fetchone()
        if has_index:
            bounds=(min(r[0] for r in rects),min(r[1] for r in rects),max(r[2] for r in rects),max(r[3] for r in rects))
            query=f'SELECT t.fid,t.Art,t.Art_TXT,t.{quoted} FROM target t JOIN "{rt}" r ON t.fid=r.id WHERE r.maxx>=? AND r.maxy>=? AND r.minx<=? AND r.miny<=?'
            rows=db.execute(query,bounds)
        else:rows=db.execute(f'SELECT fid,Art,Art_TXT,{quoted} FROM target')
        for fid,art,name,blob in rows:
            require(art is not None and name is not None,'AV-Kategorie fehlt bei FID '+str(fid))
            art=int(art)
            require(art>=0,'Negative AV-Kategorie')
            require(art not in catalog or catalog[art]==name,'Widerspruechliches Art_TXT')
            catalog[art]=name
            if blob is None:raise RuntimeError('Leere Geometrie bei FID '+str(fid))
            try:geo=gdal.linear(unpack_gpkg(blob),angle,rects=rects,fid=fid)
            except Exception as e:raise RuntimeError(f'AV FID {fid}: {e}') from e
            if geo is None:continue
            retained=False
            for poly in polygons(geo):
                b=bbox(poly)
                if any(b[0]<=r[2] and b[2]>=r[0] and b[1]<=r[3] and b[3]>=r[1] for r in rects):
                    result.append((art,poly,b));retained=True
            if not retained:skipped+=1
    require(result,'Keine AV-Polygone im Testbereich')
    return result,catalog

def assign(x,y,polys,tol):
    cat=np.full(len(x),-1,dtype=np.int32);boundary=np.zeros(len(x),bool)
    multi=np.zeros(len(x),bool);same=np.zeros(len(x),bool)
    for art,poly,b in polys:
        idx=np.flatnonzero((x>=b[0]-tol)&(x<=b[2]+tol)&(y>=b[1]-tol)&(y<=b[3]+tol))
        if not len(idx):continue
        hit,edge=polygon_test(x[idx],y[idx],poly,tol)
        boundary[idx[edge]]=True;ii=idx[hit]
        old=cat[ii];multi[ii]|=(old>=0)&(old!=art);same[ii]|=old==art
        cat[ii[old<0]]=art
    cat[multi]=-3;cat[boundary]=-2
    return cat,dict(boundary=int(boundary.sum()),different_category_overlap=int(multi.sum()),same_category_multiple_hits=int(same.sum()))

def cm(y,p,n):
    m=np.zeros((n,n),np.int64);np.add.at(m,(y,p),1);return m

def metric(m):
    r=m.sum(1);p=m.sum(0);tp=np.diag(m)
    def div(a,b):return np.divide(a,b,out=np.full(a.shape,np.nan,dtype=float),where=b!=0)
    return dict(n=int(m.sum()),accuracy=float(np.trace(m)/m.sum()) if m.sum() else None,
                precision=div(tp,p),recall=div(tp,r),f1=div(2*tp,r+p),iou=div(tp,r+p-tp))

def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,dict):return {k:clean(a) for k,a in v.items()}
    if isinstance(v,list):return [clean(a) for a in v]
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    return v

def write_csv(path,rows):
    require(rows,'Keine CSV-Zeilen')
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=';');w.writeheader();w.writerows(rows)

def selftest(gdal):
    ring=[[0,0],[10,0],[10,10],[0,10],[0,0]]
    hole=[[4,4],[6,4],[6,6],[4,6],[4,4]]
    x=np.array([1,5,0,11,4.]);y=np.array([1,5,5,5,5.])
    inside,edge=polygon_test(x,y,[ring,hole],1e-6)
    assert inside.tolist()==[True,False,False,False,False]
    assert edge.tolist()==[False,False,True,False,True]
    cat,_=assign(np.array([1.,3.,7.]),np.array([1.,3.,7.]),[(8,[ring],(0,0,10,10)),(9,[[[2,2],[5,2],[5,5],[2,5],[2,2]]],(2,2,5,5))],1e-6)
    assert cat.tolist()==[8,-3,8]
    # Straight polygon in WKB.
    wkb=struct.pack('<BIII',1,3,1,len(ring))+b''.join(struct.pack('<dd',*p) for p in ring)
    assert gdal.linear(wkb,0.1)['type']=='Polygon'
    # CURVEPOLYGON containing CIRCULARSTRING: unit circle.
    curve=struct.pack('<BII',1,10,1)+struct.pack('<BII',1,8,5)+b''.join(struct.pack('<dd',*p) for p in [(1,0),(0,1),(-1,0),(0,-1),(1,0)])
    geo=gdal.linear(curve,0.1)
    assert len(geo['coordinates'][0])>100
    assert polygon_test(np.array([0.,2.]),np.array([0.,0.]),geo['coordinates'],1e-6)[0].tolist()==[True,False]
    assert gdal.linear(wkb,0.1,rects=[(100,100,110,110)]) is None
    bow=[(0,0),(2,2),(0,2),(2,0),(0,0)]
    bw=struct.pack('<BIII',1,3,1,5)+b''.join(struct.pack('<dd',*q) for q in bow)
    fixed=gdal.linear(bw,0.1,fid='SELFTEST')
    assert fixed['type']=='MultiPolygon' and len(gdal.repairs)==1
    gdal.repairs.clear()
    print('SELF-TEST OK: Loecher, Grenzen, Ueberlappungen, Polygon und CURVEPOLYGON; GDAL '+gdal.version,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction-dir',type=Path,default=BASE/'data/qa/manual_rescore_v5_1181190')
    p.add_argument('--data-dir',type=Path,default=BASE/'data/processed/waedenswil_pointnet_split_B_rgb_v1')
    p.add_argument('--av',type=Path,default=BASE/'data/intermediate/target.gpkg')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--angle-deg',type=float,default=0.1)
    p.add_argument('--boundary-tolerance-m',type=float,default=1e-6)
    p.add_argument('--gdal-library',help='Optional explicit native GDAL shared-library path')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--export-points',action='store_true',help='Zusaetzliche XY-CSV fuer QGIS, nur bewertete Punkte')
    a=p.parse_args();require(0<a.angle_deg<=1,'Ungeeigneter Linearisierungswinkel')
    require(0<a.boundary_tolerance_m<=0.01,'Ungeeignete Grenztoleranz')
    gdal=GDAL(a.gdal_library);selftest(gdal)
    if a.self_test:return
    require(a.output_dir is not None,'--output-dir fehlt')
    require(not a.output_dir.exists(),'Ausgabe existiert; neuen Ordner verwenden')
    for path in [a.av,a.data_dir/'test_features.npy',a.data_dir/'test_tiles.csv']:
        require(path.is_file(),'Datei fehlt: '+str(path))
    preds=[];labels=None;indices=None;hashes={}
    for run in RUNS:
        path=a.prediction_dir/(run+'_predictions.npz')
        with np.load(path,allow_pickle=False) as z:
            require(set(['predictions','labels','indices'])<=set(z.files),'NPZ-Felder fehlen')
            y=z['labels'];pr=z['predictions'];ii=z['indices']
        require(y.shape==pr.shape==(20,16384) and ii.tolist()==FROZEN_INDICES,'Unerwartete Testzuordnung')
        require(np.issubdtype(y.dtype,np.integer) and np.issubdtype(pr.dtype,np.integer),'Labels nicht ganzzahlig')
        require(np.isin(y,[-1,0,1,2,3,4,5]).all() and np.isin(pr,range(6)).all(),'Klassen ausserhalb Wertebereich')
        if labels is None:labels=y;indices=ii
        else:require(np.array_equal(labels,y) and np.array_equal(indices,ii),'Referenzen/Indizes unterscheiden sich zwischen Modellen')
        preds.append(pr);hashes[run]=sha(path)
    require(int((labels>=0).sum())==302790,'Nicht die erwartete Referenz v5')
    require(np.bincount(labels[labels>=0],minlength=6).tolist()==[1846,52917,125671,43856,66920,11580],'Referenzhaeufigkeiten weichen ab')
    with (a.data_dir/'test_tiles.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    require(len(rows)==896 and [int(r['array_index']) for r in rows]==list(range(896)),'Tile-Tabelle nicht erwarteter Testsplit')
    features=np.load(a.data_dir/'test_features.npy',mmap_mode='r',allow_pickle=False)
    require(features.shape==(896,16384,10),'Unerwartetes Featurearray')
    rects=[];xs=[];ys=[]
    for idx in indices:
        r=rows[int(idx)];require(r['split']=='test','Kein Testtile')
        xy=features[int(idx),:,:2].astype(np.float64)
        require(np.isfinite(xy).all() and ((xy>=0)&(xy<25)).all(),'Ungueltige lokale XY')
        x0,y0=float(r['xmin']),float(r['ymin']);xs.append(xy[:,0]+x0);ys.append(xy[:,1]+y0)
        rects.append((x0,y0,x0+25,y0+25))
    polys,catalog=load_av(a.av,gdal,a.angle_deg,rects)
    print(f'{len(polys)} relevante Polygonteile; native GDAL {gdal.version}',flush=True)
    assignments=np.full(labels.shape,-99,np.int32);coverage=[]
    for i,gid in enumerate(GEBIETE):
        valid=labels[i]>=0
        assigned,diag=assign(xs[i][valid],ys[i][valid],polys,a.boundary_tolerance_m)
        assignments[i,valid]=assigned
        coverage.append(dict(gebiet_id=gid,array_index=int(indices[i]),scored=int(valid.sum()),assigned=int((assigned>=0).sum()),no_av=int((assigned==-1).sum()),boundary=int((assigned==-2).sum()),overlap=int((assigned==-3).sum()),**{'diagnostic_'+k:v for k,v in diag.items()}))
        print(f'Gebiet {gid}: bewertet={valid.sum()}, AV={sum(assigned>=0)}, ohne AV={sum(assigned==-1)}, Grenze={sum(assigned==-2)}, Ueberlappung={sum(assigned==-3)}',flush=True)
    a.output_dir.mkdir(parents=True)
    categories=sorted(set(assignments[labels>=0].tolist()))
    catalog.update({-1:'OHNE_AV',-2:'AUF_AV_GRENZE',-3:'MEHRERE_AV_KATEGORIEN'})
    summary=[];per_tile=[];details=[];overall=[]
    for run,pr in zip(RUNS,preds):
        allmask=labels>=0;refsealed=np.isin(labels,[3,4]).astype(int);predsealed=np.isin(pr,[3,4]).astype(int)
        global_matrix=cm(refsealed[allmask],predsealed[allmask],2)
        aggregate=np.zeros((2,2),np.int64)
        for art in categories:
            mask=allmask&(assignments==art);m=cm(refsealed[mask],predsealed[mask],2);aggregate+=m;v=metric(m)
            ntiles=int(np.any(mask,axis=1).sum());unique_count=0
            for i in range(20):
                if mask[i].any():unique_count+=len(np.unique(features[int(indices[i]),mask[i],:3],axis=0))
            entry=dict(model=run,Art=art,Art_TXT=catalog[art],n=v['n'],tiles=ntiles,unique_xyz_within_tiles=unique_count,
              accuracy=v['accuracy'],error_fraction=1-v['accuracy'],false_sealed=int(m[0,1]),false_unsealed=int(m[1,0]),
              unsealed_reference=int(m[0].sum()),sealed_reference=int(m[1].sum()),
              unsealed_iou=clean(v['iou'][0]),sealed_iou=clean(v['iou'][1]),
              binary_miou=clean(np.nanmean(v['iou'])),binary_macro_f1=clean(np.nanmean(v['f1'])),
              limited_support=(ntiles<3 or v['n']<100))
            summary.append(entry)
            six=cm(labels[mask],pr[mask],6)
            details.append(dict(model=run,Art=art,Art_TXT=catalog[art],binary_matrix=m.tolist(),binary=clean(v),six_class_matrix=six.tolist(),six_class=clean(metric(six))))
            for i,gid in enumerate(GEBIETE):
                if not mask[i].any():continue
                mm=cm(refsealed[i,mask[i]],predsealed[i,mask[i]],2)
                per_tile.append(dict(model=run,gebiet_id=gid,array_index=int(indices[i]),Art=art,Art_TXT=catalog[art],n=int(mm.sum()),accuracy=float(np.trace(mm)/mm.sum()),false_sealed=int(mm[0,1]),false_unsealed=int(mm[1,0])))
        require(np.array_equal(aggregate,global_matrix),'Kategoriesummen stimmen nicht mit Gesamtmatrix ueberein')
        overall.append(dict(model=run,n=int(global_matrix.sum()),accuracy=float(np.trace(global_matrix)/global_matrix.sum()),binary_matrix=global_matrix.tolist()))
        expected=[0.9264837015753492,0.9417351960104363,0.9448858945143499][RUNS.index(run)]
        require(abs(overall[-1]['accuracy']-expected)<1e-12,'Gesamtaccuracy weicht vom geprueften Test ab')
    write_csv(a.output_dir/'av_kategorien_binaer.csv',summary)
    write_csv(a.output_dir/'av_kategorien_je_tile.csv',per_tile)
    write_csv(a.output_dir/'abdeckung_je_tile.csv',coverage)
    np.savez_compressed(a.output_dir/'av_punktzuordnung.npz',Art=assignments,indices=indices,gebiet_ids=np.array(GEBIETE),labels=labels,x=np.array(xs),y=np.array(ys),predictions=np.array(preds),models=np.array(RUNS))
    if a.export_points:
        with (a.output_dir/'punkte_av_qgis.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f,delimiter=';');w.writerow(['gebiet_id','array_index','sample_index','x_lv95','y_lv95','Art','Art_TXT','reference','pred_lidar','pred_rgb','pred_rgb_nir','error_lidar_binary','error_rgb_binary','error_rgb_nir_binary'])
            for i,gid in enumerate(GEBIETE):
                for j in np.flatnonzero(labels[i]>=0):
                    art=int(assignments[i,j]);true=int(labels[i,j]);pv=[int(pr[i,j]) for pr in preds]
                    w.writerow([gid,int(indices[i]),int(j),format(xs[i][j],'.8f'),format(ys[i][j],'.8f'),art,catalog[art],true]+pv+[int((v in [3,4])!=(true in [3,4])) for v in pv])
    report=dict(complete=True,models=RUNS,reference='manual_test_v5',overall=overall,coverage=coverage,
      source_hashes=hashes,av_sha256=sha(a.av),tile_csv_sha256=sha(a.data_dir/'test_tiles.csv'),features_sha256=sha(a.data_dir/'test_features.npy'),
      native_gdal=gdal.path,gdal_version=gdal.version,angle_degrees=a.angle_deg,boundary_tolerance_m=a.boundary_tolerance_m,
      labels_changed=False,training_performed=False,height_filter=False,
      units='fractions in CSV/JSON; not percentages',
      boundary_policy='Any AV boundary within tolerance -> -2; conflicting categories -> -3; no hit -> -1. Kept as separate audit buckets.',
      same_category_overlap='Retained once; diagnostic count reported.',
      unique_count_policy='Unique local XYZ within each tile, summed; not independent observations.',
      limited_support_policy='Descriptive flag only: fewer than 3 tiles OR fewer than 100 sampled entries; no significance claim.',
      geometry_repairs=gdal.repairs,details=details)
    (a.output_dir/'av_geometrie_reparaturen.json').write_text(json.dumps(gdal.repairs,indent=2,ensure_ascii=False,allow_nan=False))
    (a.output_dir/'evaluation_report.json').write_text(json.dumps(clean(report),indent=2,ensure_ascii=False,allow_nan=False))
    print('COMPLETE: AV-Auswertung der drei Modelle; '+str(a.output_dir),flush=True)

if __name__=='__main__':
    main()
