#!/bin/bash
#SBATCH --job-name=wa_kontrolle
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/wa_kontrolle_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/wa_kontrolle_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/setup_env.sh
conda activate /cfs/earth/scratch/troxlflo/.conda/envs/ba_pointnet
export PYTHONDONTWRITEBYTECODE=1
python -u - <<'PY'
import csv,json,os,sys,inspect,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
scripts=Path.cwd()/'scripts'
sys.path.insert(0,str(scripts))
from evaluate_manual_test_models_v1 import digest,require,transform_inputs,NAMES
base=Path('/cfs/earth/scratch/troxlflo/BA/data')
out=base/'qa'/('wa_kontrolle_'+os.environ['SLURM_JOB_ID'])
out.mkdir()
previous=base/'qa/manual_ground_v7_1314808'
expected={
'train_split_B_b24_1065610':'cf1cb0833639d66d02c2f90fc174e77b9dff61ec368f0d7686c445803d518cd8',
'rgb_search_v1_1077691_5':'20bf8dbc451c7572477bcc0987d9f3df9208e494b0e86aaadcdc3d5c3a873821',
'paired_gravel_v2_1147219_1':'e6de05d7d38a5b5d5da8dd4270dccb6fa7964bf6e3139797474563f511c4031e'}
manifestfile=scripts/'manual_test_modelle_manifest_v1.json'
manifest=json.loads(manifestfile.read_text())
contract=manifest['test_contract']
rgbfile=base/'processed/waedenswil_pointnet_split_B_rgb_v1/test_features.npy'
nirfile=base/'processed/nir_test_v1_1179733/test_nir.npy'
codefile=scripts/'inferenz_solothurn_v1.py'
src=codefile.read_text()
# Reuse original imports, manifest, model loading and complete batch loop.
# Replace only Payerne-specific array scheduling and input/output directories.
start=src.index('shard = int(os.environ[')
stop=src.index('torch.manual_seed(42)',start)
require('solothurn_inferenz_so_v1' in src[start:stop] and 'solothurn_parallel_full_so_v1' in src[start:stop],'Unbekannter Skriptaufbau')
src=src[:start]+"""
shard=0
groups=[[control_part]]
counts={control_part:20}
loads=[20]
target=control_target
require(torch.cuda.is_available(),'Keine GPU')
require(runs==control_runs,'Modellliste abweichend')
"""+src[stop:]
require('solothurn_inferenz_so_v1' not in src and 'solothurn_parallel_full_so_v1' not in src,'Pfad nicht isoliert')
program=compile(src,'waedenswil_control','exec')
(out/'kontrollcode.txt').write_text(src)
(out/'transform_inputs.txt').write_text(inspect.getsource(transform_inputs))
print('Prüfe Originaldateien')
for fp,key in [(rgbfile,'source_test_features_sha256'),(nirfile,'nir_sha256'),(rgbfile.with_name('test_tiles.csv'),'source_test_tiles_sha256')]:
    require(digest(fp)==contract[key],str(fp)+' verändert')
rgb=np.load(rgbfile,mmap_mode='r',allow_pickle=False)
nir=np.load(nirfile,mmap_mode='r',allow_pickle=False)
require(rgb.shape==(896,16384,10) and nir.shape==(896,16384),'Eingabeform')
old={}
selection=json.loads((previous/'evaluation_report.json').read_text())['selections']
indices=np.array([r['array_index'] for r in selection])
require(len(set(indices))==len(indices)==20 and min(indices)>=0 and max(indices)<896,'Auswahl')
for run,sha in expected.items():
    fp=previous/(run+'_predictions.npz')
    require(digest(fp)==sha,'Archiv verändert: '+run)
    with np.load(fp,allow_pickle=False) as z:
        require(np.array_equal(z['indices'],indices),'Reihenfolge')
        old[run]=z['predictions']
        if len(old)==1:labels=z['labels']
        require(np.array_equal(labels,z['labels']) and old[run].shape==(20,16384),'Referenzen')
require((labels>=0).sum()==173206,'v7 Maske')
for run,nf in zip(expected,[7,10,11]):
    item,=[m for m in manifest['models'] if m['run']==run]
    require(item['features']==nf,'Merkmale')
    for i in range(0,20,4):
        x=rgb[indices[i:i+4]].copy()
        n=nir[indices[i:i+4]].copy()
        target=x[:,:,:nf].copy()
        if nf>7:target[:,:,3:7]/=np.array([65535,15,15,30000],dtype=np.float32)
        if nf==11:target=np.concatenate([target,n[:,:,None].astype('f4')/np.float32(5913)],axis=2)
        require(np.array_equal(transform_inputs(x,n,item),target),'Skalierung '+run)
        require(np.array_equal(x,rgb[indices[i:i+4]]) and np.array_equal(n,nir[indices[i:i+4]]),'Eingaben verändert')
print('Eingabedaten und Skalierung geprüft')
rows=[];summary={}
with TemporaryDirectory(dir=out) as tmp:
    part=Path(tmp)/'wa_test'
    (part/'data').mkdir(parents=True)
    dest=Path(tmp)/'pred'
    dest.mkdir()
    for i,k in enumerate(indices):
        np.savez(part/'data'/f'tile_{i:02}.npz',features=rgb[k],nir=nir[k])
    scope=dict(__file__=str(codefile),__name__='__main__',control_part=part,control_target=dest,control_runs=list(expected))
    exec(program,scope)
    for run in expected:
        preds=[]
        for i in range(20):
            with np.load(dest/part.name/f'tile_{i:02}.npz',allow_pickle=False) as z:preds.append(z[run])
        new=np.stack(preds)
        require(new.shape==old[run].shape,'Ausgabeform')
        diff=new!=old[run]
        binary=np.isin(new,[3,4])!=np.isin(old[run],[3,4])
        def counts(mask):
            return dict(alle=int(mask.sum()),v7=int((mask&(labels>=0)).sum()),binaer_v7=int((mask&binary&(labels>=0)).sum()))
        summary[run]=counts(diff)
        print(run,'Abweichungen',summary[run])
        for i,r in enumerate(selection):
            rows.append(dict(run=run,gebiet_id=r['gebiet_id'],array_index=r['array_index'],**counts(diff&(np.arange(20)[:,None]==i))))
        np.savez_compressed(out/(run+'.npz'),indices=indices,predictions=new)
with (out/'vergleich.csv').open('w',newline='') as file:
    w=csv.DictWriter(file,fieldnames=list(rows[0]),delimiter=';')
    w.writeheader()
    w.writerows(rows)
match=all(v['alle']==0 for v in summary.values())
report=dict(identisch=match,pro_modell=327680,bodennah=173206,abweichungen=summary,sha256={f.name:digest(f) for f in [codefile,manifestfile,scripts/'evaluate_manual_test_models_v1.py']})
(out/'bericht.json').write_text(json.dumps(report,indent=2))
print('KONTROLLE:', 'IDENTISCH' if match else 'ABWEICHUNGEN',out)
PY
