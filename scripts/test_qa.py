import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import yaml
import laspy
import pruefe_lidar as qa

def test():
    h=laspy.LasHeader(point_format=6,version='1.4')
    h.point_count=5
    h.mins=np.array([2553000,1185000,0])
    h.maxs=h.mins+[999,999,0]
    p=SimpleNamespace(x=2553000+np.array([0,25,100,999,999]),y=1185000+np.array([0,25,100,900,999]),
                      classification=np.array([2,2,1,3,6]))
    with patch.object(qa.CopcReader,'open') as f:
        reader=f.return_value.__enter__.return_value
        reader.header=h
        reader.query.return_value=p
        g,hist,_=qa.inspect('dummy',(2553,1185))
        assert g.sum(axis=(0,1)).tolist()==[5,4,2] and g[1,1,2]==1
    keys={tuple(map(int,Path(u).name.split('_')[2].split('-'))) for u in Path('lidar_urls.csv').read_text().splitlines()}
    assert len(keys)==134
    with tempfile.TemporaryDirectory() as tmp:
        grids={k:np.full((40,40,3),4000,dtype=int) for k in keys}
        r=qa.summarise(yaml.safe_load(Path('solothurn.yaml').read_text())['aoi'],grids,keys,{},Path(tmp))
        assert len(r['missing_aoi'])==3 and r['tiles_25m']=={'no_source':4800,'eligible':158400}
        assert r['available_aoi_points']==158400*4000
        print('OK',r['missing_aoi'])
if __name__=='__main__':
    test()
