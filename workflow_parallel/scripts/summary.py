"""List missing Slurm task IDs for a full run and sum published results."""
import json
import sys
from collections import Counter
from pathlib import Path
import yaml

def summary(root, cfgfile):
    cfg=yaml.safe_load(cfgfile.read_text())
    a=cfg['aoi']
    counts=Counter()
    missing=[]
    index=0
    for y in range(a['ymin']//1000,a['ymax']//1000):
        for x in range(a['xmin']//1000,a['xmax']//1000):
            for part in range(4):
                path=root/f'{x}-{y}_part{part}'/'result.json'
                if path.exists():
                    r=json.loads(path.read_text())
                    if sum(r['counts'].values())!=400 or r['chunks']!=list(range(25*part,25*(part+1))):
                        raise RuntimeError(str(path))
                    counts.update(r['counts'])
                else:
                    missing.append(index)
                index+=1
    print('Finished:',index-len(missing),'/',index,dict(counts))
    print('Missing IDs:',','.join(map(str,missing)) if missing else 'none')
    return missing

if __name__=='__main__':
    sys.exit(bool(summary(Path(sys.argv[1]),Path(sys.argv[2]))))
