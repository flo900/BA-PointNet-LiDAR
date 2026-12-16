#!/bin/bash
#SBATCH --job-name=pa_export
#SBATCH --partition=earth-3
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/pa_export_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/pa_export_%j.err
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
out=root/'qa'/('payerne_qgis_'+os.environ['SLURM_JOB_ID'])
out.mkdir()
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=';')
        w.writeheader()
        w.writerows(rows)

truth={'v2_ohne_filter':[], 'v4_bodennah':[], 'v4_bodennah_unter_kronen':[], 'v4_bodennah_ausserhalb_kronen':[]}
import sqlite3, struct, json, zipfile
archive=root/'qa/solothurn_test_v4_1509085'
report=json.loads((archive/'metriken.json').read_text(encoding='utf-8-sig'))
require(report['classes']==list(NAMES) and report['reference_sha256']==digest(ref) and report['v2_sha256']==digest(old),'Referenz oder Klassen abweichend')
def read(name):
    with (archive/name).open(encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh,delimiter=';'))
tiles={int(r['Tile_NR']):r for r in read('tiles.csv')}
gp=out/'Payerne_20_Tiles.gpkg'
db=sqlite3.connect(gp)
db.executescript("""
PRAGMA application_id=1196444487;
PRAGMA user_version=10300;
CREATE TABLE gpkg_spatial_ref_sys(srs_name TEXT NOT NULL,srs_id INTEGER PRIMARY KEY,organization TEXT NOT NULL,organization_coordsys_id INTEGER NOT NULL,definition TEXT NOT NULL,description TEXT);
CREATE TABLE gpkg_contents(table_name TEXT PRIMARY KEY,data_type TEXT NOT NULL,identifier TEXT UNIQUE,description TEXT DEFAULT '',last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),min_x DOUBLE,min_y DOUBLE,max_x DOUBLE,max_y DOUBLE,srs_id INTEGER REFERENCES gpkg_spatial_ref_sys);
CREATE TABLE gpkg_geometry_columns(table_name TEXT NOT NULL,column_name TEXT NOT NULL,geometry_type_name TEXT NOT NULL,srs_id INTEGER NOT NULL,z TINYINT NOT NULL,m TINYINT NOT NULL,PRIMARY KEY(table_name,column_name),UNIQUE(table_name),FOREIGN KEY(table_name) REFERENCES gpkg_contents,FOREIGN KEY(srs_id) REFERENCES gpkg_spatial_ref_sys);
INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES('Punkte','features','Punkte',2056);
INSERT INTO gpkg_geometry_columns VALUES('Punkte','geom','POINT',2056,0,0);
CREATE TABLE Punkte(fid INTEGER PRIMARY KEY AUTOINCREMENT,geom POINT NOT NULL,Tile_NR INTEGER,Sample_ID INTEGER,Quellindex INTEGER,Referenz_v2 TEXT,Referenz_v4 TEXT,M1 TEXT,M2 TEXT,M3 TEXT,Hoehe_AGL REAL,Intensitaet REAL,NIR INTEGER,Scanwinkel REAL,ReturnNumber INTEGER,NumberOfReturns INTEGER,Bodenfilter INTEGER,Maske_v2 INTEGER,Maske_v4 INTEGER,Krone_v2 INTEGER,Fehler_M1 TEXT,Fehler_M2 TEXT,Fehler_M3 TEXT,Fehler_v2_M1 TEXT,Fehler_v2_M2 TEXT,Fehler_v2_M3 TEXT);
CREATE INDEX tile_idx ON Punkte(Tile_NR,Sample_ID);
""")
with sqlite3.connect('file:'+str(ref)+'?mode=ro',uri=True) as src:
    db.executemany('INSERT INTO gpkg_spatial_ref_sys VALUES(?,?,?,?,?,?)',src.execute('SELECT srs_name,srs_id,organization,organization_coordsys_id,definition,description FROM gpkg_spatial_ref_sys WHERE srs_id IN (-1,0,2056,4326)'))
require(db.execute('select count(*) from gpkg_spatial_ref_sys').fetchone()[0]==4,'CRS')
header=struct.pack('<2sBBiBI',b'GP',0,1,2056,1,1)
names=list(NAMES)+[None]
def error(y,p):
    if y<0:return None
    return (('TN','FP'),('FN','TP'))[int(y in (3,4))][int(p in (3,4))]
bounds=[]
sources=[]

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
        nir=z['nir'].reshape(-1)
        srcidx=z['source_indices'].reshape(-1)
        require(nir.size==srcidx.size==16384 and nir.dtype==np.uint16 and srcidx.dtype.kind in 'iu',name)
        preds=[]
        require(f.shape==(16384,10) and f.dtype==np.float32 and z['xmin'].item()==x0 and z['ymin'].item()==y0,name)
    with np.load(pp,allow_pickle=False) as z:
        for m,n in models.items():
            p=z[m]
            require(p.shape==(len(f),) and p.dtype.kind in 'iu' and p.min()>=0 and p.max()<n,m)
            preds.append(p.astype(int))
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
    require(all(str(val)==tiles[t][k] for k,val in row.items()),f'Tile {t} weicht vom Lauf ab')
    sources.append(dict(Tile_NR=t,features=digest(path),predictions=digest(pp)))
    height_ok=np.isfinite(h)&(h>=-0.20)&(h<=0.50)
    X,Y=x+x0,y+y0
    bounds.append([X.min(),Y.min(),X.max(),Y.max()])
    def records():
        for i in range(len(f)):
            q=[int(p[i]) for p in preds]
            yield (header+struct.pack('<dd',X[i],Y[i]),t,i,int(srcidx[i]),names[orig[i]],names[a[i]],
                *[names[k] for k in q],float(h[i]),float(f[i,3]),int(nir[i]),float(f[i,6]),int(f[i,4]),int(f[i,5]),
                int(height_ok[i]),int(orig[i]>=0),int(c[i]>=0),None if orig[i]<0 else int(orig[i]==1),
                *[error(c[i],k) for k in q],*[error(orig[i],k) for k in q])
    db.executemany('INSERT INTO Punkte VALUES(NULL,'+','.join(['?']*25)+')',records())
    qa.append(row)
    print(row)
bnd=np.array(bounds)
db.execute("UPDATE gpkg_contents SET min_x=?, min_y=?, max_x=?, max_y=?",(*bnd[:,:2].min(0),*bnd[:,2:].max(0)))
db.commit()
db.close()
save('Quellen.csv',sources)
db=sqlite3.connect('file:'+str(gp)+'?mode=ro',uri=True)
require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok' and not db.execute('PRAGMA foreign_key_check').fetchall(),'GeoPackage')
require(db.execute('select count(*) from Punkte').fetchone()[0]==327680,'Anzahl')
checks=[]
for mode in truth:
    truth[mode]=[]
pred={m:[] for m in models}
for t in ids:
    r=tiles[t]
    name="tile_{}_{}.npz".format(r['xmin'],r['ymin'])
    with np.load(root/'processed/solothurn_parallel_full_so_v1'/r['part']/'data'/name,allow_pickle=False) as z:
        f=z['features']
        xy=f[:,:2].astype(float)+[int(r['xmin']),int(r['ymin'])]
        ni=z['nir'].ravel()
        si=z['source_indices'].ravel()
    rows=db.execute('SELECT * FROM Punkte WHERE Tile_NR=? ORDER BY Sample_ID',(t,)).fetchall()
    require(len(rows)==16384,'Anzahl je Tile')
    orig=[];target=[];preds=[]
    for i,row in enumerate(rows):
        _,g,tid,sid,idx,v2,v4,m1,m2,m3,h,intensity,nir,angle,rn,nr,flt,mv2,mv4,canopy,*errors=row
        require(sid==i and idx==si[i] and g.startswith(header) and struct.unpack('<dd',g[len(header):])==tuple(xy[i]),'Geometrie oder Reihenfolge')
        require((h,intensity,nir,angle,rn,nr)==(f[i,2],f[i,3],ni[i],f[i,6],f[i,4],f[i,5]),'Attribute')
        y2=-1 if v2 is None else NAMES.index(v2)
        y4=-1 if v4 is None else NAMES.index(v4)
        q=[NAMES.index(s) for s in (m1,m2,m3)]
        require(flt==int(np.float32(-.2)<=h<=np.float32(.5)) and mv2==(y2>=0) and mv4==(flt and y4 not in (-1,1,4)) and canopy==(None if y2<0 else int(y2==1)),'Masken')
        if not mv4:y4=-1
        require(errors==[error(y,k) for y in (y4,y2) for k in q],'Fehlercodes')
        orig.append(y2);target.append(y4);preds.append(q)
    orig=np.array(orig);target=np.array(target)
    for key,yy in zip(truth,(orig,target,np.where(orig==1,target,-1),np.where((orig>=0)&(orig!=1),target,-1))):
        truth[key].append(yy)
    with np.load(root/'processed/solothurn_inferenz_so_v1'/r['part']/name,allow_pickle=False) as z:
        for m,q in zip(models,np.array(preds).T):
            require(np.array_equal(q,z[m]),'Vorhersage')
            pred[m].append(q)
db.close()
for key,labels in truth.items():
    for m,n in models.items():
        for t in [*ids,'alle']:
            y,p=(np.stack(labels),np.stack(pred[m])) if t=='alle' else (labels[t-1],pred[m][t-1])
            result=evaluate(y,p,n)
            refkey=f'{key}/{m}/{t}'
            expected=report['metrics'][refkey]
            require(result['binary']['confusion_matrix']==expected['binary']['confusion_matrix'] and
                    result['diagnostic_six_by_six_confusion_matrix']==expected['diagnostic_six_by_six_confusion_matrix'],refkey)
            checks.append(dict(Variante=key,Modell=m,Tile=t,n=result['binary']['n'],Matrix_2x2='OK',Matrix_6x6='OK'))
require(len(checks)==252,'Anzahl Vergleiche')
save('Pruefung.csv',checks)
write_json(out/'Pruefung.json',dict(reference_run=1509085,sha256=digest(gp),rows=327680,checks=len(checks),counts={k:int((np.stack(y)>=0).sum()) for k,y in truth.items()},models=list(models)))
palette=['#348abd','#146639','#95c840','#756b86','#ae5d26','#ddb744']
def style(field,values,colors):
    cats='';symbols=''
    for k,(val,color) in enumerate(zip(values,colors)):
        cats+=f'<category value="{val}" label="{val}" symbol="{k}" render="true"/>'
        rgb=','.join(str(int(color[j:j+2],16)) for j in (1,3,5))
        symbols+=f'<symbol type="marker" name="{k}" alpha="1"><layer class="SimpleMarker" enabled="1"><Option type="Map">'
        for opt,value in dict(name='circle',size='0.65',size_unit='MM',color=rgb+',255',outline_style='no').items():
            symbols+=f'<Option name="{opt}" type="QString" value="{value}"/>'
        symbols+='</Option></layer></symbol>'
    (out/(field+'.qml')).write_text(f'<qgis version="3.34.0" styleCategories="Symbology"><renderer-v2 type="categorizedSymbol" attr="{field}"><categories>{cats}</categories><symbols>{symbols}</symbols></renderer-v2></qgis>')
for f in ['M1','M2','M3','Referenz_v2','Referenz_v4']:style(f,NAMES,palette)
for prefix in ['Fehler_','Fehler_v2_']:
    for f in ['M1','M2','M3']:style(prefix+f,['TP','TN','FP','FN'],['#17856c','#bfc8cc','#e49316','#c52459'])
(out/'Hinweise.txt').write_text("""Payerne | LV95 EPSG:2056 | Lauf 1509085
ZIP lokal entpacken. Punkte aus dem GeoPackage in QGIS laden. Rechtsklick auf Layer > Eigenschaften > Symbologie > Stil > Stil laden. Gewünschte QML wählen. Für Vergleiche Layer duplizieren.
Filter für Tile 10 bodennah: "Tile_NR" = 10 AND "Maske_v4" = 1
Ohne Höhenfilter wie v2: "Tile_NR" = 10 AND "Maske_v2" = 1
Nur Höhe: "Bodenfilter" = 1. Für Statistik zusätzlich gültige Bodenreferenz nötig, deshalb Maske_v4 verwenden.
Kronen: "Maske_v4" = 1 AND "Krone_v2" = 1. Krone_v2 NULL bei fehlender eindeutiger v2-Referenz.
Referenz_v2 und Referenz_v4 sind Zuordnungen vor Höhen- und Klassenausschluss. NULL bei nicht zugeordneten Punkten, Konflikten oder Grenzen.
Fehler_M1 bis Fehler_M3 gelten für v4, Fehler_v2_M1 bis Fehler_v2_M3 für v2. NULL ausserhalb der jeweiligen Maske.
TP grün richtig versiegelt, TN grau richtig unversiegelt, FP orange fälschlich versiegelt, FN pink übersehene Versiegelung.
M1 LiDAR, M2 LiDAR+RGB, M3 LiDAR+RGB+NIR mit Kies. Klassenstile zeigen auch ausserhalb der Maske Vorhersagen, wenn kein Filter gesetzt ist.
Ein Eintrag je Sample. Sample_ID ab 0 je Tile. Quellindex innerhalb eines Tiles zum Erkennen wiederholter Ziehungen. Punkte können deckungsgleich sein. Für die Reproduktion keine Duplikate entfernen.
Hoehe_AGL in m, Intensitaet und Scanwinkel wie in den Features, NIR vor Division durch 5913. Keine Höhenkoordinate in der 2D-Geometrie.
""",encoding='utf-8')
target=out/'Payerne_QGIS.zip'
with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=4) as bundle:
    for file in sorted(out.iterdir()):
        if file.suffix in ('.gpkg','.qml','.txt','.json','.csv'):bundle.write(file,file.name)
target.with_suffix('.tmp').rename(target)
print('COMPLETE 252/252 |',target)
PY
