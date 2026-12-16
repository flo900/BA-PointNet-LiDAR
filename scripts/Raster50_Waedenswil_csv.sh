#!/bin/bash
#SBATCH --job-name=raster50
#SBATCH --partition=earth-3
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/raster50_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/raster50_%j.err
# Aufruf: sbatch scripts/Raster50_Waedenswil_csv.sh /absoluter/pfad/raster.csv (aus raster_flaechen.py)
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
/cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar/bin/python -u - "${1:?Pfad zur Raster-CSV fehlt}" <<'PY'
import numpy as np, io, csv, os, hashlib, zipfile, sys
from pathlib import Path
def require(ok,msg):
    if not ok: raise ValueError(msg)
base=Path('/cfs/earth/scratch/troxlflo/BA/data/qa')
src=base/'gis_wa_1516632/punkte_2056.csv'
out=base/('raster50_'+os.environ['SLURM_JOB_ID'])
out.mkdir()
def main(grid):
    print('Quelle:',src,hashlib.sha256(src.read_bytes()).hexdigest())
    g=np.loadtxt(io.BytesIO(grid),delimiter=';',skiprows=1)
    require(g.shape==(50000,7),'Raster')
    a=np.genfromtxt(src,names=True,delimiter=';',dtype=None,encoding='utf-8')
    require(len(a)==173206 and (a['Status']=='OK').sum()==171221,'Quelle')
    a=a[a['Status']=='OK']
    require(np.all((a['height_m']>=-.200001)&(a['height_m']<=.500001)),'Hoehen')
    names=['M1','M2','M3','GIS']
    def cm(y,b):
        return np.bincount(y*2+b,minlength=4).tolist()
    for name,c in zip(names,[[123221,7009,9436,31555],[122557,7673,4709,36282],[123001,7229,4571,36420],[109983,20247,3050,37941]]):
        require(cm(a['Referenz'],a[name])==c,name)
    print('Punktvergleich 1516632 bestätigt, alle vier Matrizen stimmen.')
    tiles=g[::2500,0].astype(int)
    cell=np.full(len(a),-1,int)
    for j,t in enumerate(tiles):
        m=a['Gebiet']==t
        x,y=g[j*2500,1:3]
        uv=np.column_stack((a['X'][m]-x,a['Y'][m]-y))
        require(np.isfinite(uv).all() and uv.min()>=-1e-5 and uv.max()<=25.00001,'Tile '+str(t))
        col,row=np.clip(np.floor(uv*2).astype(int),0,49).T
        cell[m]=j*2500+row*50+col
    require((cell>=0).all(),'Zuordnung')
    def majority(u,v):
        return np.where(u>.5,0,np.where(v>.5,1,-1))
    ref=majority(g[:,3],g[:,4])
    gis=majority(g[:,5],g[:,6])
    def div(n,d):return n/d if d else ''
    with (out/'metriken.csv').open('w',newline='') as f,(out/'abdeckung.csv').open('w',newline='') as h:
        w=csv.writer(f,delimiter=';');q=csv.writer(h,delimiter=';')
        w.writerow('Variante Gebiet Methode Zellen m2 TN FP FN TP OA Precision Recall F1 IoU'.split())
        q.writerow('Variante Gebiet Gesamt ohne_Referenz danach_ohne_GIS danach_leer danach_Gleichstand gemeinsam'.split())
        for variant,mult in [('Hauptvergleich',np.ones(len(a))),('Kontrolle_XYH',None)]:
            if mult is None:
                # Identical stored coordinates and height are a proxy, not a unique raw point ID.
                _,inv,cnt=np.unique(np.column_stack([a[k] for k in ['Gebiet','X','Y','height_m']]),axis=0,return_inverse=True,return_counts=True)
                mult=1./cnt[inv.ravel()]
            def count(v):return np.bincount(cell,weights=v,minlength=len(g))
            n=count(mult)
            pred={}
            for name in names[:3]:
                delta=2*count(mult*a[name])-n
                pred[name]=np.where(abs(delta)<1e-7,-1,(delta>0).astype(int))
            pred['GIS']=gis
            tied=np.any(np.stack(list(pred.values())[:3])<0,axis=0)
            reason=np.select([ref<0,gis<0,n==0,tied],[0,1,2,3],default=4)
            good=reason==4
            require(good.any(),'Keine gemeinsamen Zellen')
            print(variant, int(good.sum()),'gemeinsame Zellen')
            for t in ['alle',*tiles]:
                mask=np.ones(len(g),bool) if t=='alle' else g[:,0]==t
                q.writerow([variant,t,int(mask.sum()),*np.bincount(reason[mask],minlength=5)])
                use=mask&good
                for name,b in pred.items():
                    tn,fp,fn,tp=cm(ref[use],b[use]);num=tn+fp+fn+tp
                    metrics=[div(tp+tn,num),div(tp,tp+fp),div(tp,tp+fn),div(2*tp,2*tp+fp+fn),div(tp,tp+fp+fn)]
                    w.writerow([variant,t,name,num,num*.25,tn,fp,fn,tp,*metrics])
                    if t=='alle': print(name, 'OA Precision Recall F1 IoU', *[round(x*100,3) if x!='' else '-' for x in metrics])
            with (out/(variant+'.csv')).open('w',newline='') as p:
                v=csv.writer(p,delimiter=';')
                v.writerow('Gebiet X Y Ref0 Ref1 GIS0 GIS1 Stimmen Referenz M1 M2 M3 GIS Status'.split())
                v.writerows(zip(g[:,0].astype(int),g[:,1]+.25,g[:,2]+.25,*g[:,3:].T,np.rint(n).astype(int),ref,*pred.values(),np.array(['Referenz','GIS','leer','Gleichstand','OK'])[reason]))
    with zipfile.ZipFile(out/'Raster50.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*.csv'):z.write(p,p.name)
    print('COMPLETE',out)
grid=Path(sys.argv[1]).read_bytes()
require(hashlib.sha256(grid).hexdigest()=="43d89e5183c8d8daecf93d20335e80628a0e5ab80070d27b7716a512164b4c61","Rasterdaten")
main(grid)
PY
