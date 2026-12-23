"""Export der bestehenden Wädenswiler v7-Daten. Python 3.9 + NumPy. Keine Inferenz."""
from pathlib import Path
import hashlib, json, sqlite3, struct, tempfile
import numpy as np

DATA = Path('/cfs/earth/scratch/troxlflo/BA/data')
RUNS = ['train_split_B_b24_1065610','rgb_search_v1_1077691_5','paired_gravel_v2_1147219_1']
MATRIX = [[124829,7086,9551,31740],[124132,7783,4767,36524],[124609,7306,4627,36664]]
KLASSE = ['Wasser','Baumkrone','Niedrige Vegetation','Versiegelte Fläche','Gebäude','Kies / offene unversiegelte Fläche']
BIN = ['unversiegelt','versiegelt']
GRUND = dict(scored='Bewertet',no_reference='Keine Referenz',class_conflict='Mehrere Referenzklassen',
             excluded_reference='Ausgeschlossene Referenzklasse',polygon_boundary='Polygongrenze',
             invalid_height='Ungültige Höhe',outside_height_range='Ausserhalb des Höhenbereichs')
FEHLER = ['TN – richtig unversiegelt','FP – fälschlich versiegelt',
          'FN – fälschlich unversiegelt','TP – richtig versiegelt']

def check(ok,msg):
    if not ok:
        raise SystemExit('Abbruch: '+msg)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(4194304),b''):
            h.update(block)
    return h.hexdigest()

def load(data):
    v=data/'qa/manual_ground_v7_1314808'
    ref=data/'qa/manuelle_testreferenz_v7/manuelle_referenz_testgebiet_v7.gpkg'
    feat=data/'processed/waedenswil_pointnet_split_B_rgb_v1/test_features.npy'
    mask=v/'manual_test_masks_v7_bodennah.npz'
    report=v/'evaluation_report.json'
    for p in [mask,report,feat,ref]:
        check(p.is_file(),'Datei fehlt: '+str(p))
    r=json.loads(report.read_text(encoding='utf-8-sig'))
    check(r['reference_version']=='manual_test_v7_bodennah' and r['complete'],'v7-Bericht')
    check(digest(ref)==r['reference_sha256'] and digest(feat)==r['feature_sha256'],'Referenz oder Koordinaten geändert')
    tiles=r['selections']
    ix=[int(t['array_index']) for t in tiles]
    check(len(tiles)==len(set(ix))==len({int(t['gebiet_id']) for t in tiles})==20,'Tile-Auswahl')
    f=np.load(feat,mmap_mode='r',allow_pickle=False)
    check(f.shape==(896,16384,10) and min(ix)>=0 and max(ix)<896,'Testdaten')
    with np.load(mask,allow_pickle=False) as z:
        check(np.array_equal(z['indices'],ix),'Index der Masken')
        a,b,g=z['spatial_labels'],z['labels'],z['exclusion_reason'].astype(str)
    check(a.shape==b.shape==g.shape==(20,16384) and np.isin(a,[-1,0,2,3,5]).all(),'Referenzklassen')
    h=f[ix,:,2]
    keep=(a>=0)&np.isfinite(h)&(h>=-0.20)&(h<=0.50)
    check(np.array_equal(np.where(keep,a,-1),b) and np.array_equal(g=='scored',keep)
          and set(np.unique(g))<=set(GRUND),'Bodenfilter oder Ausschlussgrund')
    check(keep.sum()==173206 and (b==5).sum()==10184,'Bewertungsumfang')
    preds=[]
    for j,run in enumerate(RUNS):
        p=v/(run+'_predictions.npz')
        check(p.exists(),'Fehlt: '+str(p))
        meta=v/(run+'.json')
        if meta.exists():
            check(digest(p)==json.loads(meta.read_text())['prediction_file_sha256'],'Vorhersagedatei '+run)
        with np.load(p,allow_pickle=False) as z:
            check(np.array_equal(z['indices'],ix) and np.array_equal(z['labels'],b),run+' Referenz')
            pred=z['predictions']
        check(pred.shape==b.shape and np.isin(pred,range(6 if j==2 else 5)).all(),run+' Klassen')
        cm=np.bincount((2*(b==3)+np.isin(pred,[3,4]))[keep],minlength=4)
        check(cm.tolist()==MATRIX[j],run+' Konfusionsmatrix')
        preds.append(pred)
    return ref,tiles,f,a,b,g,np.stack(preds,axis=-1)

def geometry(x,y,polygon=False):
    header=b'GP'+bytes([0,1])+struct.pack('<i',2056)
    if polygon:
        return header+struct.pack('<BIII10d',1,3,1,5,x,y,x+25,y,x+25,y+25,x,y+25,x,y)
    return header+struct.pack('<BI2d',1,1,x,y)

def table(db,name,fields,kind=None,bounds=None):
    fields=(['geom '+kind] if kind else [])+fields
    db.execute('CREATE TABLE '+name+' (fid INTEGER PRIMARY KEY,'+','.join(fields)+')')
    db.execute('INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES (?,?,?,?)',
               (name,'features' if kind else 'attributes',name,2056 if kind else None))
    if kind:
        db.execute('INSERT INTO gpkg_geometry_columns(table_name,column_name,geometry_type_name,srs_id,z,m) VALUES (?,?,?,2056,0,0)',(name,'geom',kind))
        db.execute('UPDATE gpkg_contents SET min_x=?,min_y=?,max_x=?,max_y=? WHERE table_name=?',(*bounds,name))
    return 'INSERT INTO '+name+' VALUES(NULL'+',?'*len(fields)+')'

def export(db,tiles,f,a,b,g,preds):
    check(db.execute("SELECT DISTINCT srs_id FROM gpkg_geometry_columns").fetchall()==[(2056,)],'Polygon-CRS')
    xy=np.array([[t['xmin'],t['ymin']] for t in tiles],float)
    bbox=(*xy.min(0),*(xy.max(0)+25))
    fields=['Gebiet INTEGER','Sample_Index INTEGER','Hoehe_ueber_Grund_m REAL','Status_v7 TEXT',
            'Referenz_Flaeche TEXT','Referenz_binaer TEXT']
    tf=['Gebiet INTEGER','Samples_gesamt INTEGER','Referenz_vor_Hoehenfilter INTEGER',
        'Bewertet_v7 INTEGER','Kies_v7 INTEGER','Kleine_Stichprobe TEXT']
    for m in ['M1','M2','M3']:
        fields += [m+'_'+s+' TEXT' for s in ['Klasse','Binaer','Fehler_v7']]
        tf += [m+'_F1_Prozent REAL',m+'_FP INTEGER',m+'_FN INTEGER',m+'_Kies_als_versiegelt INTEGER']
    allpts=table(db,'Punkte_alle_Samples',fields,'POINT',bbox)
    ground=table(db,'Punkte_bodennah_v7',fields,'POINT',bbox)
    grid=table(db,'Testtiles_v7',tf,'POLYGON',bbox)
    key=table(db,'Legende',['Feld TEXT','Bedeutung TEXT'])
    legend=[
        ('Punkte_alle_Samples','20 × 16 384 Modellpunkte vor Höhenfilter. Wiederholungen möglich. Keine vollständige LiDAR-Rohpunktwolke.'),
        ('Punkte_bodennah_v7','Teilmenge mit gültiger Referenz und Höhe von −0,20 bis +0,50 m einschliesslich. Nicht mit allen Samples addieren.'),
        ('Gebiet + Sample_Index','Gebiet und Position im Tile ab 0 ergeben zusammen den Schlüssel für beide Punktlayer.'),
        ('Hoehe_ueber_Grund_m','Vertikaler Abstand zur geschätzten Bodenhöhe in Metern. NULL bei ungültiger Höhe.'),
        ('Status_v7','Bewertet oder Grund des Ausschlusses aus v7. Bei mehreren Gründen gilt die Priorität des Originalskripts.'),
        ('Referenz_Flaeche','Räumliche v7-Referenz vor Höhenfilter. Beschreibt die Fläche unter dem Punkt, auch bei hoch liegenden Punkten.'),
        ('Referenz_binaer','Versiegelte Fläche ist positiv. Wasser, niedrige Vegetation und Kies sind negativ. Ohne gültige Flächenzuordnung keine Wertung.'),
        ('Klasse','Originalvorhersage. Nur M3 besitzt die Klasse 5 für Kies / offene unversiegelte Fläche.'),
        ('Binaer','Versiegelte Fläche und Gebäude gelten in der Vorhersage als versiegelt. Alle anderen Klassen gelten als unversiegelt.'),
        ('Fehler_v7','Nur bewertete Einträge. TP und TN sind korrekt. FP überschätzt, FN unterschätzt die Versiegelung.'),
        ('F1_Prozent','100 × 2TP / (2TP + FP + FN) für versiegelt, NULL bei Nenner 0.'),
        ('Kies_v7','Anzahl bewerteter Referenzeinträge der Klasse 5.'),
        ('Kies_als_versiegelt','Davon binär als versiegelt vorhergesagt. Eine richtige binäre Zuordnung bedeutet nicht zwingend eine richtige Kiesklasse.'),
        ('Kleine_Stichprobe','Hinweis zur Bildauswahl bei weniger als 1000 bewerteten Einträgen oder weniger als 100 je binärer Referenzklasse.'),
        ('Quelle','manual_ground_v7_1314808, neuauswertung_bodennah_v7.py. LV95, EPSG:2056.')]
    legend += [('M'+str(j+1),s+' | '+RUNS[j]) for j,s in enumerate(['LiDAR','LiDAR + RGB','LiDAR + RGB + NIR mit Kies-Trainingslabels'])]
    db.executemany(key,legend)
    for i,t in enumerate(tiles):
        area=int(t['gebiet_id'])
        x,y=map(float,xy[i])
        xyz=f[int(t['array_index']),:,:3].astype(float)
        check(np.isfinite(xyz[:,:2]).all(),'Koordinaten')
        valid=b[i]>=0
        sealed=b[i]==3
        gravel=b[i]==5
        n=int(valid.sum())
        row=[geometry(x,y,True),area,len(valid),int((a[i]>=0).sum()),n,int(gravel.sum()),
             'Ja' if n<1000 or min(sealed.sum(),n-sealed.sum())<100 else 'Nein']
        binary=np.isin(preds[i],[3,4])
        codes=2*sealed[:,None]+binary
        for j in range(3):
            tn,fp,fn,tp=map(int,np.bincount(codes[valid,j],minlength=4))
            den=2*tp+fp+fn
            row.extend([200*tp/den if den else None,fp,fn,int((binary[:,j]&gravel).sum())])
        db.execute(grid,row)
        rows=[]
        for k,(dx,dy,h) in enumerate(xyz.tolist()):
            r=int(a[i,k])
            pt=[geometry(x+dx,y+dy),area,k,h if np.isfinite(h) else None,GRUND[g[i,k]],
                KLASSE[r] if r>=0 else 'Keine gültige Zuordnung',BIN[int(r==3)] if r>=0 else 'Nicht zugeordnet']
            for j in range(3):
                pt.extend([KLASSE[int(preds[i,k,j])],BIN[int(binary[k,j])],
                           FEHLER[codes[k,j]] if valid[k] else 'Nicht bewertet'])
            rows.append(pt)
        db.executemany(allpts,rows)
        db.executemany(ground,(rows[k] for k in np.flatnonzero(valid)))
    for name,n in [('Punkte_alle_Samples',327680),('Punkte_bodennah_v7',173206),('Testtiles_v7',20)]:
        db.execute('CREATE UNIQUE INDEX idx_'+name+' ON '+name+'(Gebiet'+(',Sample_Index' if name.startswith('Punkte') else '')+')')
        check(db.execute('SELECT count(*) FROM '+name).fetchone()[0]==n,name)
    check(db.execute('PRAGMA quick_check').fetchone()==('ok',),'GeoPackage-Prüfung')

import shutil,os

def pilot(db,path):
    if not path.is_file():
        print('Hinweis: Nur v7. Pilotdatei fehlt:',path)
        return
    src=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        for name,out in [('untersuchungsquadrate','Pilot_v1_Gebiete'),('referenz_eindeutig','Pilot_v1_Referenz')]:
            meta=src.execute('SELECT column_name, geometry_type_name,srs_id,z,m FROM gpkg_geometry_columns WHERE table_name=?',(name,)).fetchone()
            check(meta is not None,'Pilotlayer fehlt: '+name)
            col,typ,crs,z,m=meta
            check(col.isidentifier() and crs==2056 and typ.upper() in ('POLYGON','MULTIPOLYGON','GEOMETRY'),'Pilotgeometrie')
            bounds=src.execute('SELECT min_x,min_y,max_x,max_y FROM gpkg_contents WHERE table_name=?',(name,)).fetchone()
            fields=['Gebiet INTEGER','Ursprungs_ID INTEGER','Verwendung TEXT']
            if name=='referenz_eindeutig':
                fields+=['Klasse_Original TEXT','Klasse_Deutsch TEXT']
            insert=table(db,out,fields,typ.upper(),bounds)
            db.execute('UPDATE gpkg_geometry_columns SET z=?,m=? WHERE table_name=?',(z,m,out))
            rows=[]
            query='SELECT "'+col+'",gebiet_id,rowid'+(',klasse' if name=='referenz_eindeutig' else '')+' FROM '+name
            for geom,area,fid,*cl in src.execute(query):
                row=[geom,int(area),fid,'Pilot – Training oder Validierung']
                if cl:
                    if cl[0] not in ('low_vegetation','impervious'):
                        continue
                    row.extend([cl[0],'Niedrige Vegetation' if cl[0]=='low_vegetation' else 'Versiegelte Fläche'])
                rows.append(row)
            check(bool(rows) and (name!='untersuchungsquadrate' or len(rows)==12),'Pilotumfang '+name)
            db.executemany(insert,rows)
            print(out,len(rows))
        db.execute('INSERT INTO Legende(Feld,Bedeutung) VALUES (?,?)',('Pilot_v1','Gartenpilot auf 9 Trainings- und 3 Validierungstiles. Nur ursprünglich bewertete Klassen low_vegetation und impervious. Keine v7-Testgebiete. Quelle: garten_referenz_auswertung_v1.gpkg.'))
    finally:
        src.close()

def local_copy(src,dst):
    for suffix in ['-wal','-journal']:
        extra=Path(str(src)+suffix)
        check(not extra.exists() or not extra.stat().st_size,'Offene SQLite-Datei: '+str(src))
    shutil.copyfile(src,dst)
    check(digest(src)==digest(dst),'Kopie '+str(src))

def build(ref,args,pilotfile,root):
    with tempfile.TemporaryDirectory(prefix='wa_qgis_',dir='/tmp') as work:
        work=Path(work)
        check(shutil.disk_usage(work).free>500*1024**2,'Zu wenig Platz in /tmp')
        tmp=work/'Waedenswil_M1_M2_M3_v7.gpkg'
        local_copy(ref,tmp)
        old=work/'pilot.gpkg'
        if pilotfile.exists():
            local_copy(pilotfile,old)
        else:
            print('Pilot nicht gefunden:',pilotfile)
        db=sqlite3.connect(str(tmp))
        try:
            db.execute('PRAGMA journal_mode=DELETE')
            db.execute('PRAGMA temp_store=MEMORY')
            with db:
                export(db,*args)
                pilot(db,old)
            check(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'Integrität')
        finally:
            db.close()
        folder=Path(tempfile.mkdtemp(prefix='Waedenswil_QGIS_',dir=str(root)))
        out=folder/tmp.name
        partial=folder/'export.part'
        local_copy(tmp,partial)
        partial.rename(out)
        print('Geprüft: 327680 Samples, davon 173206 bewertet, 20 Testtiles.')
        print('GeoPackage:',out)

def main(data=DATA):
    ref,*args=load(data)
    print('v7-Quellen geprüft. Erstelle GeoPackage lokal in /tmp.',flush=True)
    build(ref,args,data/'qa/manuelle_referenz_v1/garten_referenz_auswertung_v1.gpkg',data.parent)

if __name__=='__main__':
    main()
