#!/bin/bash
#SBATCH --job-name=so_test_v4
#SBATCH --partition=earth-3
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/so_test_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/so_test_%j.err
set -eu
cd "$SLURM_SUBMIT_DIR/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar/bin/python -u - <<'PY'
import os,csv
from pathlib import Path
import numpy as np
from manual_geometry_neubewertung_v5 import read_gpkg,inside_geom
from auswertung_metriken_v5 import evaluate,require,digest,NAMES,write_json

root=Path('/cfs/earth/scratch/troxlflo/BA/data')
ref=root/'qa/solothurn_manuelle_referenz_v2/Manuelle_Kartierung_v2.gpkg'
require(digest(ref)=='3f1712166f4f89eb3dc7a0891663a8a51342122dbb459b6ac38fca4f13c32cfe','Referenz weicht von v2 ab')
old=ref
original=read_gpkg(old,'manuelle_kartierung')
ref=root/'qa/solothurn_manuelle_referenz_v4/Manuelle_Kartierung_Bodenfilter_v4.gpkg'
require(digest(ref)=='224e6c51245c006c6ea4ff38e10334ed02d7ff845b41a458c021eae0cade89ab','Referenz weicht von v4 ab')
refs=read_gpkg(ref,'manuelle_kartierung')
ids=range(1,21)
require(len(refs)==238 and {a['Tile_NR'] for a,g in refs}==set(ids),'Referenz unvollständig')
models={'train_split_B_b24_1065610':5,'rgb_search_v1_1077691_5':5,'paired_gravel_v2_1147219_1':6}
out=root/'qa'/('solothurn_test_v4_'+os.environ['SLURM_JOB_ID'])
out.mkdir()
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=';')
        w.writeheader()
        w.writerows(rows)

truth={'v2_ohne_filter':[], 'v4_bodennah':[], 'v4_bodennah_unter_kronen':[], 'v4_bodennah_ausserhalb_kronen':[]}
pred={m:[] for m in models}
qa=[]
seen=set()
for t in ids:
    group=[(a['Klasse'],g) for a,g in refs if a['Tile_NR']==t]
    xy=np.vstack([p[0] for k,g in group for p in g])
    x0,y0=(np.floor((xy.min(0)+xy.max(0))/50)*25).astype(int).tolist()
    require(np.all(xy>=[x0-1,y0-1]) and np.all(xy<=[x0+26,y0+26]),f'Tile {t}: Ausdehnung')
    name=f'tile_{x0}_{y0}.npz'
    require(name not in seen,'Doppelte Kachel')
    seen.add(name)
    paths=list((root/'processed/solothurn_parallel_full_so_v1').glob(f'{x0//1000}-{y0//1000}_part[0-3]/data/{name}'))
    require(len(paths)==1,f'Tile {t}: {name} fehlt oder mehrfach vorhanden')
    path=paths[0]
    pp=root/'processed/solothurn_inferenz_so_v1'/path.parents[1].name/name
    with np.load(path,allow_pickle=False) as z:
        f=z['features']
        require(f.shape==(16384,10) and f.dtype==np.float32 and z['xmin'].item()==x0 and z['ymin'].item()==y0,name)
    with np.load(pp,allow_pickle=False) as z:
        for m,n in models.items():
            p=z[m]
            require(p.shape==(len(f),) and p.dtype.kind in 'iu' and p.min()>=0 and p.max()<n,m)
            pred[m].append(p)
    require(np.all((f[:,:2]>=0)&(f[:,:2]<=25)),name)
    x,y=f[:,:2].astype(float).T
    def classify(group):
        votes=np.zeros((len(f),6),bool)
        veto=np.zeros(len(f),bool)
        for k,g in group:
            hit,edge=inside_geom(x+x0,y+y0,g)
            veto |= edge
            if k=='nicht zugeordnet': veto |= hit
            else: votes[:,NAMES.index(k)] |= hit
        a=np.where(~veto & (votes.sum(1)==1),votes.argmax(1),-1)
        require((a>=0).any(),name+' keine Referenzpunkte')
        return a
    a=classify(group)
    orig=classify([(a['Klasse'],g) for a,g in original if a['Tile_NR']==t])
    b=np.where(np.isin(a,[1,4]),-1,a)
    h=f[:,2]
    c=np.where(np.isfinite(h)&(h>=-0.20)&(h<=0.50),b,-1)
    row=dict(Tile_NR=t,xmin=x0,ymin=y0,part=path.parents[1].name,samples=len(f))
    under=np.where(orig==1,c,-1)
    outside=np.where((orig>=0)&(orig!=1),c,-1)
    row['v2_kronen_samples']=int((orig==1).sum())
    row['v4_bodennah_ohne_v2_zuordnung']=int(((orig<0)&(c>=0)).sum())
    row['unter_kronen_impervious']=int((under==3).sum())
    for key,v in zip(truth,(orig,c,under,outside)):
        truth[key].append(v)
        row[key]=int((v>=0).sum())
    qa.append(row)
    print(row)
require(sum(r['v2_ohne_filter'] for r in qa)==319322,'v2 Punktzahl abweichend')
save('tiles.csv',qa)
summary=[]
details={}
for mode,labels in truth.items():
    yy=np.stack(labels)
    for model,n in models.items():
        pp=np.stack(pred[model])
        for t in [0,*ids]:
            metrics=evaluate(yy,pp,n) if not t else evaluate(yy[t-1],pp[t-1],n)
            details[f'{mode}/{model}/{t or "alle"}']=metrics
            b=metrics['binary']
            s=b['classes']['sealed']
            common=metrics['common_five_reference']
            six=metrics['six_class_reference']
            summary.append(dict(variante=mode,modell=model,tile=t or 'alle',n=b['n'],
                binary_accuracy=b['accuracy'],binary_miou=b['mean_iou'],
                sealed_precision=s['precision'],sealed_recall=s['recall'],sealed_f1=s['f1'],sealed_iou=s['iou'],
                common5_n=common['n'],common5_accuracy=common['accuracy'],common5_miou=common['mean_iou'],
                six_accuracy=six and six['accuracy'],six_miou=six and six['mean_iou'],
                gravel_n=metrics['gravel']['n'],gravel_recall=metrics['gravel']['recall'],
                gravel_as_sealed=sum(metrics['diagnostic_six_by_six_confusion_matrix'][5][3:5])))
save('vergleich.csv',[r for r in summary if r['tile']=='alle'])
save('pro_tile.csv',[r for r in summary if r['tile']!='alle'])
write_json(out/'metriken.json',dict(v2_sha256=digest(old),reference_sha256=digest(ref),classes=NAMES,metrics=details))
print('COMPLETE',out)
PY
