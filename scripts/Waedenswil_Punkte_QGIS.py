# QGIS 3 Python-Konsole > Editor > Skript öffnen > Ausführen.
# Quelle: Waedenswil_v7.zip, Job 1516632. Ausgabe neben der ZIP, keine Überschreibung.
from pathlib import Path
import csv, io, zipfile, collections
from osgeo import ogr, osr
from qgis.core import (QgsProject,QgsMarkerSymbol,QgsVectorLayer,QgsFillSymbol,QgsRendererCategory,
                       QgsCategorizedSymbolRenderer,QgsSingleSymbolRenderer)
from qgis.PyQt.QtWidgets import QFileDialog
from qgis.PyQt.QtGui import QColor

def wa_points_import(source, project):
    source=Path(source)
    dest=source.with_name('Waedenswil_Punkte.gpkg')
    seq=1
    while dest.exists():
        seq+=1
        dest=source.with_name('Waedenswil_Punkte_'+str(seq)+'.gpkg')
    def check(ok,msg):
        if not ok: raise ValueError(msg)
    def read(z,name):
        return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig')),delimiter=';'))
    with zipfile.ZipFile(source) as z:
        rows=read(z,'punkte_2056.csv')
        metrics=read(z,'metriken.csv')
    methods=['GIS','M1','M2','M3']
    counts=collections.Counter(r['Status'] for r in rows)
    check(len(rows)==173206 and counts['OK']==171221 and set(counts)<=set(['OK','Grenze','Konflikt','Luecke']),'Unerwartete Punktzahlen oder Statuswerte')
    boxes={13: (2691950.0, 1232450.0), 14: (2692100.0, 1232475.0), 15: (2692000.0, 1232550.0), 16: (2691750.0, 1232575.0), 17: (2691675.0, 1232525.0), 18: (2692400.0, 1232725.0), 19: (2692125.0, 1232650.0), 20: (2692200.0, 1232775.0), 21: (2691350.0, 1232550.0), 22: (2691925.0, 1232650.0), 23: (2692425.0, 1232425.0), 24: (2692400.0, 1232600.0), 25: (2692550.0, 1232400.0), 26: (2692225.0, 1232625.0), 27: (2692575.0, 1232575.0), 28: (2691800.0, 1232750.0), 29: (2692350.0, 1232525.0), 30: (2692300.0, 1232750.0), 32: (2692275.0, 1232600.0), 33: (2692525.0, 1232475.0)}
    seen=set()
    totals=collections.Counter()
    for r in rows:
        t=int(r['Gebiet'])
        x,y=float(r['X']),float(r['Y'])
        sample=(t,int(r['sample_index']))
        check(sample not in seen and 0<=sample[1]<16384,'Doppelter oder ungültiger Sample-Index')
        seen.add(sample)
        u,v=boxes[t]
        check(u-1e-5<=x<=u+25.00001 and v-1e-5<=y<=v+25.00001,'Tile-Grenze')
        check((r['GIS'] in ('0','1'))==(r['Status']=='OK'),'GIS-Status')
        for m in methods:
            r['Fehler_'+m]=None
            if r['Status']=='OK':
                key=r['Referenz']+r[m]
                err={'00':'TN','01':'FP','10':'FN','11':'TP'}[key]
                r['Fehler_'+m]=err
                for group in [str(t),'alle']:totals[group,m,err]+=1
        r['Vergleich']=None
        if r['Status']=='OK':
            r['Vergleich']=('richtig' if r['GIS']==r['Referenz'] else 'falsch')+'_'+('richtig' if r['M3']==r['Referenz'] else 'falsch')
    check(len(boxes)==20 and len(seen)==173206,'Anzahl Einträge')
    verified=set()
    for r in metrics:
        if r['Maske']!='gemeinsam_Teil':continue
        g,m=r['Gebiet'],r['Methode']
        for k in ['TN','FP','FN','TP']:
            check(totals[g,m,k]==int(r[k]),'Abweichende Fehlermatrix '+g+' '+m)
        verified.add((g,m))
    check(verified=={(g,m) for g in ['alle']+list(map(str,boxes)) for m in methods},'Metriken fehlen')
    for m,c in zip(methods,[(109983,20247,3050,37941),(123221,7009,9436,31555),(122557,7673,4709,36282),(123001,7229,4571,36420)]):
        check(tuple(totals['alle',m,k] for k in ['TN','FP','FN','TP'])==c,'Job 1516632 weicht ab: '+m)
    ds=ogr.GetDriverByName('GPKG').CreateDataSource(str(dest))
    crs=osr.SpatialReference()
    crs.ImportFromEPSG(2056)
    def make(name,ints,reals,texts):
        lyr=ds.CreateLayer(name,crs,ogr.wkbPoint if name=='Punkte' else ogr.wkbPolygon)
        for fields,kind in [(ints,ogr.OFTInteger),(reals,ogr.OFTReal),(texts,ogr.OFTString)]:
            for field in fields:check(lyr.CreateField(ogr.FieldDefn(field,kind))==0,field)
        return lyr
    def add(lyr,x,y,width,attrs):
        f=ogr.Feature(lyr.GetLayerDefn())
        for k,v in attrs.items():
            if v is not None:f.SetField(k,v)
        if width:
            ring=ogr.Geometry(ogr.wkbLinearRing)
            for dx,dy in [(0,0),(width,0),(width,width),(0,width),(0,0)]:ring.AddPoint_2D(x+dx,y+dy)
            poly=ogr.Geometry(ogr.wkbPolygon)
            poly.AddGeometry(ring)
            f.SetGeometry(poly)
        else:
            pt=ogr.Geometry(ogr.wkbPoint)
            pt.AddPoint_2D(x,y)
            f.SetGeometry(pt)
        check(lyr.CreateFeature(f)==0,'Fehler beim Schreiben')
    ints=['Gebiet','sample_index','Referenz']+methods
    reals=['height_m']
    txt=['Status','Vergleich']+['Fehler_'+m for m in methods]
    cells=make('Punkte',ints,reals,txt)
    common=make('Vergleichspunkte',ints,reals,txt)
    tiles=make('Testtiles',['Gebiet'],[],[])
    ds.StartTransaction()
    for t,(x,y) in boxes.items():add(tiles,x,y,25,{'Gebiet':t})
    for r in rows:
        attrs={k:int(r[k]) for k in ints}
        attrs.update({k:float(r[k]) for k in reals})
        attrs.update({k:r[k] for k in txt})
        add(cells,float(r['X']),float(r['Y']),0,attrs)
        if r['Status']=='OK':add(common,float(r['X']),float(r['Y']),0,attrs)
    check(ds.CommitTransaction()==0,'GeoPackage konnte nicht gespeichert werden')
    common=cells=tiles=ds=None
    import sqlite3
    db=sqlite3.connect(dest.as_uri()+'?mode=ro',uri=True)
    try:
        check(db.execute("select count(*) from Vergleichspunkte where Status='OK'").fetchone()[0]==171221,'Vergleichspunkte')
        check(dict(db.execute('select Status,count(*) from Punkte group by Status'))==counts,'Anzahl je Status')
        check(db.execute('select count(*) from Testtiles').fetchone()[0]==20,'Tile-Anzahl')
    finally:
        db.close()
    root=project.layerTreeRoot().insertGroup(0,dest.stem)
    def view(parent,title,attr=None,palette=None,visible=False,valid=True):
        name=('Vergleichspunkte' if valid else 'Punkte') if attr else 'Testtiles'
        layer=QgsVectorLayer(str(dest)+'|layername='+name,title,'ogr')
        check(layer.isValid(),title)
        if attr:
            cats=[]
            for k,label,color in palette:
                sym=QgsMarkerSymbol.createSimple({'name':'circle','size':'0.7','outline_style':'no'})
                sym.setColor(QColor(color))
                if color=='#00000000':sym.setOpacity(0.0)
                cats.append(QgsRendererCategory(k,sym,label))
            layer.setRenderer(QgsCategorizedSymbolRenderer(attr,cats))
        else:
            sym=QgsFillSymbol.createSimple({'style':'no','outline_color':'#263846','outline_width':'0.32'})
            layer.setRenderer(QgsSingleSymbolRenderer(sym))
        project.addMapLayer(layer,False)
        node=parent.addLayer(layer)
        node.setExpanded(False)
        node.setItemVisibilityChecked(visible)
        return layer
    frame=view(root,'Testtiles 25 m',visible=True)
    view(root,'GIS-Zuordnung – alle v7-Punkte','Status',[
        ('OK','Im Vergleich','#74ad94'),('Grenze','GIS-Polygongrenze','#e69f00'),
        ('Konflikt','Widersprüchliche GIS-Klassen','#9c4885'),('Luecke','GIS-Lücke','#6385bd')],valid=False)
    view(root,'GIS und M3 im Vergleich','Vergleich',[
        ('richtig_richtig','Beide richtig','#d8e5df'),('falsch_richtig','Nur M3 richtig','#0072b2'),
        ('richtig_falsch','Nur GIS richtig','#e69f00'),('falsch_falsch','Beide falsch','#943457')])
    error=root.addGroup('Fehlklassifikationen')
    for m in methods:
        view(error,m+' – Fehler','Fehler_'+m,[
            ('FP','Fälschlich versiegelt','#d34b20'),('FN','Versiegelung übersehen','#1564ae'),
            ('TN','Richtig unversiegelt','#00000000'),('TP','Richtig versiegelt','#00000000')])
    classes=root.addGroup('Bodenbedeckung')
    for m in ['Referenz']+methods:
        view(classes,m+' – Punkte',m,[(0,'Unversiegelt','#74b388'),(1,'Versiegelt','#7459a5')],m=='GIS')
    return frame,dest

def wa_points_start():
    path,_=QFileDialog.getOpenFileName(iface.mainWindow(),'Waedenswil_v7.zip aus Job 1516632 auswählen','','ZIP (*.zip)')
    if path:
        frame,dest=wa_points_import(path,QgsProject.instance())
        iface.setActiveLayer(frame)
        iface.zoomToActiveLayer()
        iface.messageBar().pushSuccess('Wädenswil',str(dest)+' – Projekt speichern, um die Stile zu behalten.')
        print('GeoPackage gespeichert:',dest)
wa_points_start()
