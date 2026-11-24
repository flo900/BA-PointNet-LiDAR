"""Check saved geometry repairs against evaluated sample XY; no input changes.

Before means the invalid, already-linearized geometry saved by the evaluation.
Its even-odd ring test is only a diagnostic, not an authoritative interior.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluate_av_categories_v1 import polygons, polygon_test, bbox

def membership(x,y,geo,tol):
    inside=np.zeros(len(x),bool);boundary=np.zeros(len(x),bool)
    for poly in polygons(geo):
        b=bbox(poly)
        ids=np.flatnonzero((x>=b[0]-tol)&(x<=b[2]+tol)&(y>=b[1]-tol)&(y<=b[3]+tol))
        if not len(ids):continue
        a,e=polygon_test(x[ids],y[ids],poly,tol)
        inside[ids]|=a;boundary[ids]|=e
    return inside & ~boundary,boundary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-dir',type=Path,default=Path('/cfs/earth/scratch/troxlflo/BA/data/qa/av_categories_v1_1310396'))
    a=p.parse_args();folder=a.result_dir
    repairs=json.loads((folder/'av_geometrie_reparaturen.json').read_text())
    report=json.loads((folder/'evaluation_report.json').read_text())
    tol=report['boundary_tolerance_m']
    with np.load(folder/'av_punktzuordnung.npz',allow_pickle=False) as z:
        mask=z['labels']>=0;x=z['x'][mask];y=z['y'][mask]
        groups=np.broadcast_to(z['gebiet_ids'][:,None],z['labels'].shape)[mask]
    output=[];affected=np.zeros(len(x),bool)
    for r in repairs:
        old,oldedge=membership(x,y,r['before'],tol)
        new,newedge=membership(x,y,r['after'],tol)
        delta=(old!=new)|(oldedge!=newedge);affected|=delta
        row=dict(fid=r['fid'],area_before_m2=r['area_before_m2'],area_after_m2=r['area_after_m2'],
            net_area_difference_m2=r['area_after_m2']-r['area_before_m2'],
            inside_before=int(old.sum()),inside_after=int(new.sum()),
            became_inside=int((~old&new).sum()),became_outside=int((old&~new).sum()),
            boundary_status_changes=int((oldedge!=newedge).sum()),affected_sample_entries=int(delta.sum()),
            affected_unique_xy=int(len(np.unique(np.column_stack((x[delta],y[delta])),axis=0))),
            affected_gebiete=sorted(map(int,np.unique(groups[delta]))))
        output.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    summary=dict(scored_entries=len(x),repair_count=len(repairs),affected_entries_union=int(affected.sum()),
        note='Before is the invalid linearized ring geometry, not original curved geometry. Membership comparison is diagnostic. No symmetric-difference area claimed.',
        repairs=output)
    path=folder/'av_reparatur_punktpruefung.json'
    if path.exists():raise RuntimeError('Ausgabedatei existiert bereits: '+str(path))
    path.write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(f'COMPLETE: {len(repairs)} Reparaturen; {len(x)} bewertete Eintraege; {affected.sum()} mit geaenderter Polygonzugehoerigkeit/Grenzstatus. '+str(path))

if __name__=='__main__':main()
