#!/bin/bash
#SBATCH --job-name=lidar_check
#SBATCH --partition=earth-3
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/lidar_check_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/lidar_check_%j.err
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
/cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar/bin/python -u - <<'PY'
import csv,os,json,sqlite3,hashlib,zipfile
from pathlib import Path
import numpy as np
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
base=Path('/cfs/earth/scratch/troxlflo/BA/data')
qa=base/'qa'
out=qa/('lidar_check_'+os.environ['SLURM_JOB_ID'])
out.mkdir()
m='train_split_B_b24_1065610'
names=['water','tree_canopy','low_vegetation','impervious','buildings','unsealed_surface']
cols=['Hoehe_AGL','Intensitaet','ReturnNumber','NumberOfReturns','Scanwinkel','Abs_Scanwinkel']
rows=[];overview=[]
def analyse(site,tiles,X,A,B,P):
    check(X.shape==(20,16384,5) and np.isfinite(X).all(),site)
    check(A.shape==B.shape==P.shape==(20,16384),site)
    X=np.concatenate((X,np.abs(X[:,:,-1:])),axis=2)
    for i in [None,*range(20)]:
        sel=slice(None) if i is None else i
        x=X[sel].reshape(-1,6)
        a,b,p=[v[sel].ravel() for v in (A,B,P)]
        for key,mask in [('alle',a>=-1),('Boden_versiegelt',b==3),('Boden_Vegetation',b==2),('Kronen',a==1),('Gebaeude',a==4),('Kronen_ab_2m',(a==1)&(x[:,0]>=2)),('Gebaeude_ab_2m',(a==4)&(x[:,0]>=2))]:
            cls=3 if key=='Boden_versiegelt' else 1 if key.startswith('Kronen') else 2 if key=='Boden_Vegetation' else 4 if key.startswith('Gebaeude') else None
            wrong={3:2,1:4,2:3,4:1}.get(cls)
            if not mask.any():continue
            tile='alle' if i is None else int(tiles[i])
            overview.append([site,tile,key,int(mask.sum()),*np.bincount(p[mask].astype(int),minlength=5).tolist()])
            for sub,g in [('gesamt',mask)]+([] if cls is None else [('korrekt',mask&(p==cls)),('als_'+names[wrong],mask&(p==wrong))]):
                if not g.any():continue
                vals=x[g]
                q=np.percentile(vals,[0,5,25,50,75,95,100],axis=0)
                for j,c in enumerate(cols):
                    rows.append([site,tile,key,sub,c,len(vals),*q[:,j].round(5).tolist(),int((vals[:,j]==0).sum())])
                if i is None and sub=='gesamt':print(site,key,len(vals),'Median',q[3].round(3))
w=qa/'manual_ground_v7_1314808'
with np.load(w/(m+'_predictions.npz'),allow_pickle=False) as z:B,P,idx=z['labels'],z['predictions'],z['indices']
with np.load(qa/'manual_rescore_v5_1181190'/(m+'_predictions.npz'),allow_pickle=False) as z:
    A=z['labels']
    check(np.array_equal(P,z['predictions']) and np.array_equal(idx,z['indices']),'W Reihenfolge')
sel=json.loads((w/'evaluation_report.json').read_text())['selections']
check([int(r['array_index']) for r in sel]==idx.tolist(),'W IDs')
f=base/'processed/waedenswil_pointnet_split_B_rgb_v1/test_features.npy'
check(sha(f)=='69b7604ccbc24185e40e75b31297e7c81c460105beee52e79ffc59c0a64ecf38','W Features')
X=np.load(f,mmap_mode='r',allow_pickle=False)[idx,:,2:7]
check(((A>=0).sum(),(B>=0).sum())==(302790,173206),'W Masken')
analyse('Waedenswil',[r['gebiet_id'] for r in sel],X,A,B,P)
folder=qa/'payerne_qgis_1515776'
gp=folder/'Payerne_20_Tiles.gpkg'
check(sha(gp)==json.loads((folder/'Pruefung.json').read_text())['sha256'],'Export verändert')
X=[];A=[];B=[];P=[]
with sqlite3.connect('file:'+str(gp)+'?mode=ro',uri=True) as db:
    for i in range(1,21):
        data=db.execute('SELECT Sample_ID,Hoehe_AGL,Intensitaet,ReturnNumber,NumberOfReturns,Scanwinkel,Referenz_v2,Referenz_v4,Maske_v4,M1 FROM Punkte WHERE Tile_NR=? ORDER BY Sample_ID',(i,)).fetchall()
        check([r[0] for r in data]==list(range(16384)),'P Reihenfolge')
        X.append([r[1:6] for r in data])
        A.append([names.index(r[6]) if r[6] else -1 for r in data])
        B.append([names.index(r[7]) if r[8] else -1 for r in data])
        P.append([names.index(r[9]) for r in data])
X,A,B,P=map(np.asarray,(X,A,B,P))
check(((A>=0).sum(),(B>=0).sum())==(319322,221926),'P Masken')
analyse('Payerne',range(1,21),X,A,B,P)
with zipfile.ZipFile(out/'LiDAR_Vergleich.zip','w',zipfile.ZIP_DEFLATED) as bundle:
    for name,header,data in [('Verteilungen','Gebiet Tile Referenz M1_Gruppe Merkmal n Min P05 P25 Median P75 P95 Max Nullwerte',rows),('M1','Gebiet Tile Referenz n '+' '.join(names[:5]),overview)]:
        fp=out/(name+'.csv')
        with fp.open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.writer(stream,delimiter=';')
            writer.writerow(header.split())
            writer.writerows(data)
        bundle.write(fp,fp.name)
print('COMPLETE',out/'LiDAR_Vergleich.zip')
PY
