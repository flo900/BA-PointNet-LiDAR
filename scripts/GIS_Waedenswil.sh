#!/bin/bash
#SBATCH --job-name=gis_wa
#SBATCH --partition=earth-3
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/gis_wa_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/gis_wa_%j.err
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
export GIS_FILE="${1:-}"
/cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar/bin/python -u - <<'PY'
import numpy as np
import os,json,hashlib,csv,sqlite3,zipfile
from pathlib import Path
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
base=Path('/cfs/earth/scratch/troxlflo/BA/data')
out=base/'qa'/('gis_wa_'+os.environ['SLURM_JOB_ID'])
out.mkdir()
previous=base/'qa/manual_ground_v7_1314808'
expected={
'train_split_B_b24_1065610':'cf1cb0833639d66d02c2f90fc174e77b9dff61ec368f0d7686c445803d518cd8',
'rgb_search_v1_1077691_5':'20bf8dbc451c7572477bcc0987d9f3df9208e494b0e86aaadcdc3d5c3a873821',
'paired_gravel_v2_1147219_1':'e6de05d7d38a5b5d5da8dd4270dccb6fa7964bf6e3139797474563f511c4031e'}
import struct

def decode_geom(blob):
    """Read standard 2D polygon/multipolygon GeoPackage WKB, no GIS dependency."""
    check(blob[:2] == b'GP', 'Invalid GeoPackage geometry')
    env=(blob[3]>>1)&7
    offset=8+{0:0,1:32,2:48,3:48,4:64}[env]
    def read(pos):
        order='<' if blob[pos]==1 else '>'
        kind=struct.unpack_from(order+'I',blob,pos+1)[0];pos+=5
        check(kind in (3,6), 'Expected 2D Polygon/MultiPolygon')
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
    check(end==len(blob),'Unexpected geometry payload')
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


report=previous/'evaluation_report.json'
check(sha(report)=='e62a5f29eccda37fcc519664868fefd1e32eaeb8c959825740e516c037b04852','Bericht verändert')
sel=json.loads(report.read_text())['selections']
idx=np.array([int(s['array_index']) for s in sel])
pred={}
for j,(run,h) in enumerate(expected.items(),1):
    p=previous/(run+'_predictions.npz')
    check(sha(p)==h,run)
    with np.load(p,allow_pickle=False) as z:
        if j==1: labels=z['labels']
        check(np.array_equal(labels,z['labels']) and np.array_equal(idx,z['indices']),run)
        pred['M'+str(j)]=np.isin(z['predictions'][labels>=0],[3,4]).astype(int)
i,k=np.where(labels>=0)
y=(labels[i,k]==3).astype(int)
check(len(i)==173206 and len(set(i))==20,'Maske')
f=base/'processed/waedenswil_pointnet_split_B_rgb_v1/test_features.npy'
check(sha(f)=='69b7604ccbc24185e40e75b31297e7c81c460105beee52e79ffc59c0a64ecf38','Features')
a=np.load(f,mmap_mode='r',allow_pickle=False)[idx[i],k,:3]
check(((a[:,2]>=-0.20)&(a[:,2]<=0.50)).all(),'Hoehen')
xy=a[:,:2].astype(float)+np.array([[s['xmin'],s['ymin']] for s in sel])[i]
check(np.isfinite(xy).all(),'XY')
tiles=np.array([int(s['gebiet_id']) for s in sel])[i]
def cm(b,m):
    return np.bincount(2*y[m]+b[m],minlength=4).tolist()
allpts=np.ones(len(i),bool)
for b,ref in zip(pred.values(),[[124829,7086,9551,31740],[124132,7783,4767,36524],[124609,7306,4627,36664]]):
    check(cm(b,allpts)==ref,'Konfusionsmatrix')
print('v7 geprüft, 173206 Einträge, 3/3 Matrizen identisch')
masks={'v7':allpts}
status=np.full(len(i),'kein_GIS',dtype='U14')
if os.environ['GIS_FILE']:
    gp=Path(os.environ['GIS_FILE'])
    check(gp.is_absolute() and gp.is_file(),'Absoluter GPKG-Pfad erforderlich')
    quote=lambda s:'"'+s.replace('"','""')+'"'
    flags=np.zeros(len(i),np.uint8)
    edge=np.zeros(len(i),bool)
    with sqlite3.connect(gp.as_uri()+'?mode=ro',uri=True) as db:
        layer,col,srs=db.execute('select table_name,column_name,srs_id from gpkg_geometry_columns').fetchall()[0] if db.execute('select count(*) from gpkg_geometry_columns').fetchone()[0]==1 else (None,None,None)
        check(srs==2056,'Ein Polygonlayer EPSG:2056 erforderlich')
        fields=[r[1].lower() for r in db.execute('pragma table_info('+quote(layer)+')')]
        check('gridcode' in fields and 'gridcode_1' not in fields,'GIS-Endlayer mit gridcode erforderlich, kein Validierungsclip')
        print(gp,sha(gp),layer,'gridcode 0=versiegelt 1=unversiegelt')
        boxes=[]
        for t in np.unique(tiles):
            ids=np.where(tiles==t)[0]
            boxes.append((ids,xy[ids].min(0),xy[ids].max(0)))
        for code,blob in db.execute('select gridcode,'+quote(col)+' from '+quote(layer)):
            check(str(code) in ('0','1','0.0','1.0'),'Ungültiger gridcode '+str(code))
            for rings in decode_geom(blob):
                check(len(rings)>0 and len(rings[0])>0,'Leeres Polygon')
                lo=rings[0].min(0)-1e-6
                hi=rings[0].max(0)+1e-6
                for ids,ll,hh in boxes:
                    if (hh<lo).any() or (ll>hi).any():continue
                    z=xy[ids]
                    q=ids[((z>=lo)&(z<=hi)).all(1)]
                    if not len(q):continue
                    hit,border=inside_geom(*xy[q].T,[rings])
                    edge[q]|=border
                    flags[q[hit]]|=1<<int(float(code))
    valid=(~edge)&np.isin(flags,[1,2])
    status[:]='Luecke'
    status[flags==3]='Konflikt'
    status[edge]='Grenze'
    status[valid]='OK'
    pred['GIS']=np.where(valid,(flags==1).astype(int),-1)
    print(dict(zip(*np.unique(status,return_counts=True))))
    if valid.all():masks={'gemeinsam_v7':valid}
    else:
        print('Kein vollständiger Vergleich. Separate Teilmenge für alle vier Methoden.')
        masks['gemeinsam_Teil']=valid
with (out/'metriken.csv').open('w',newline='') as stream:
    w=csv.writer(stream,delimiter=';')
    w.writerow('Maske Gebiet Methode n TN FP FN TP OA Precision Recall F1 IoU'.split())
    div=lambda x,d:x/d if d else ''
    for key,mask in masks.items():
        for t in ['alle',*np.unique(tiles)]:
            m=mask if t=='alle' else mask&(tiles==t)
            for method,b in pred.items():
                if key=='v7' and method=='GIS':continue
                tn,fp,fn,tp=cm(b,m)
                n=tn+fp+fn+tp
                w.writerow([key,t,method,n,tn,fp,fn,tp,div(tn+tp,n),div(tp,tp+fp),div(tp,tp+fn),div(2*tp,2*tp+fp+fn),div(tp,tp+fp+fn)])
with (out/'punkte_2056.csv').open('w',newline='') as stream:
    w=csv.writer(stream,delimiter=';')
    w.writerow(['Gebiet','sample_index','X','Y','height_m','Referenz',*pred,'Status'])
    w.writerows(zip(tiles,k,*xy.T,a[:,2],y,*pred.values(),status))
with zipfile.ZipFile(out/'Waedenswil_v7.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in out.glob('*.csv'):z.write(p,p.name)
print('COMPLETE',out)
PY
