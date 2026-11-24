"""Pilot: fine-tune frozen RGB-v1 start on corrected entries only, with frozen BN.
Requires evaluate_manual_open_gardens_v1.py alongside this script.
"""
import argparse,csv,json,random,time,shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import evaluate_manual_open_gardens_v1 as ref
from pointnet2_aerial_optimized import PointNet2AerialSSG


def loss_fn(logits,target,alpha):
    # K x 5 logits: only the explicitly supervised points reach this function.
    ce=F.cross_entropy(logits,target,reduction='none')
    focal=(alpha[target]*(1-torch.exp(-ce)).pow(2)*ce).mean()
    prob=logits.softmax(-1);one=F.one_hot(target,5).float()
    dice=1-((2*(prob*one).sum(0)+1)/(prob.sum(0)+one.sum(0)+1)).mean()
    return focal+.2*dice


def scores(cm):
    cm=np.asarray(cm,dtype=np.int64);tp=np.diag(cm);union=cm.sum(0)+cm.sum(1)-tp
    iou=np.divide(tp,union,out=np.full(5,np.nan),where=union>0)
    return dict(n=int(cm.sum()),accuracy=float(tp.sum()/cm.sum()) if cm.sum() else None,
                mean_iou=float(np.nanmean(iou)),iou=[float(v) if np.isfinite(v) else None for v in iou],confusion_matrix=cm.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['data-dir','parent-data','parent-checkpoint','diagnosis-dir','reference','output-dir']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--lr',type=float,default=1e-5)
    a=p.parse_args();ref.require(torch.cuda.is_available(),'GPU required');torch.set_num_threads(4)
    ref.require(not a.output_dir.exists(),'Output exists')
    for d in [a.data_dir,a.parent_data,a.parent_checkpoint.parent,a.diagnosis_dir,a.reference.parent]:
        d=d.resolve();out=a.output_dir.resolve();ref.require(out!=d and d not in out.parents and out not in d.parents,'Output overlaps input')
    seed=42;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    meta=json.loads((a.data_dir/'metadata.json').read_text());parent_meta=json.loads((a.parent_data/'metadata.json').read_text())
    corr=meta['label_correction'];ev=json.loads((a.diagnosis_dir/'metadata.json').read_text())
    ref.require(meta['complete'] and corr['changed_sample_entries']==9617,'Unexpected corrections')
    ref.require(ref.digest(a.reference)==ev['reference_sha256']==corr['reference_sha256'],'Reference mismatch')
    ref.require(ref.digest(a.data_dir/'train_labels.npy')==corr['train_labels_sha256'],'Corrected labels changed')
    cp=torch.load(a.parent_checkpoint,map_location='cpu')
    ref.require(cp['epoch']==48 and cp['config']['batch_size']==24 and cp['config'].get('experiment')=='rgb_v1','Wrong starting model')
    ref.require(cp['metadata']==parent_meta and Path(cp['config']['data_dir']).resolve()==a.parent_data.resolve(),'Parent data mismatch')
    source_hashes=json.loads((a.parent_checkpoint.parent/'source_hashes.json').read_text())
    ref.require(ref.digest(ref.REPO/'src/PointnetPP/pointnet2_aerial_optimized.py')==source_hashes['pointnet2_aerial_optimized_source.py'],'Model source mismatch')
    for name in ['train_features.npy','val_features.npy','val_labels.npy','val_tiles.csv']:
        h=corr['source_sha256'][name]
        ref.require(ref.digest(a.data_dir/name)==h==ref.digest(a.parent_data/name),'Features/validation differ: '+name)
    f=np.load(a.data_dir/'train_features.npy',mmap_mode='r',allow_pickle=False);y=np.load(a.data_dir/'train_labels.npy',mmap_mode='r',allow_pickle=False)
    original=np.load(a.parent_data/'train_labels.npy',mmap_mode='r',allow_pickle=False)
    changes=ref.read_rows(a.data_dir/'label_changes.csv');ids=sorted({int(r['array_index']) for r in changes})
    ref.require(len(changes)==9617 and len(ids)==8,'Unexpected corrected tile count')
    maps={idx:k for k,idx in enumerate(ids)};xx=np.stack([f[i] for i in ids]);yy=np.stack([y[i] for i in ids]);mask=np.zeros(yy.shape,bool)
    for r in changes:
        i,j=int(r['array_index']),int(r['sample_point_index']);k=maps[i]
        ref.require(not mask[k,j],'Duplicate correction');mask[k,j]=True
        ref.require(int(original[i,j])==int(r['old_label']) and int(yy[k,j])==int(r['new_label']),'Correction mismatch')
        ref.require({int(r['old_label']),int(r['new_label'])}=={2,3} and -.25<=float(xx[k,j,2])<=.25,'Correction violates rule')
    for k,i in enumerate(ids):ref.require(np.array_equal(mask[k],original[i]!=yy[k]),'Unexpected modified labels')
    vf=np.load(a.data_dir/'val_features.npy',mmap_mode='r',allow_pickle=False);vy=np.load(a.data_dir/'val_labels.npy',mmap_mode='r',allow_pickle=False)
    vt=ref.read_rows(a.data_dir/'val_tiles.csv');lookup={(float(r['xmin']),float(r['ymin'])):int(r['array_index']) for r in vt}
    polygons=ref.read_gpkg(a.reference,'referenz_eindeutig');manual={}
    for area in ev['selected_tiles']:
        if area['split']!='val':continue
        i=lookup[(float(area['xmin']),float(area['ymin']))];gid=str(area['gebiet_id'])
        x=vf[i,:,0].astype(np.float64)+float(area['xmin']);z=vf[i,:,1].astype(np.float64)+float(area['ymin'])
        truth=np.full(16384,-1,np.int64);edges=np.zeros(16384,bool);count=np.zeros(16384,int)
        for props,geom in polygons:
            if str(props['gebiet_id'])!=gid or props['klasse'] not in ('low_vegetation','impervious'):continue
            hit,b=ref.inside_geom(x,z,geom);edges|=b;count+=hit;truth[hit]=ref.NAMES.index(props['klasse'])
        truth[edges|(count>1)]=-1;manual[i]=(gid,truth)
    ref.require(len(manual)==3 and sum(int((t>=0).sum()) for g,t in manual.values())==41652,'Manual validation mask differs')
    model=PointNet2AerialSSG(num_classes=5,input_channels=7,use_xyz=True,dropout=cp['config']['dropout']).cuda()
    model.load_state_dict(cp['model_state_dict'],strict=True)
    bn=[m for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    for m in bn:
        for param in m.parameters():param.requires_grad=False
    bnstate=[{k:v.detach().cpu().clone() for k,v in m.state_dict().items()} for m in bn]
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=a.lr,weight_decay=cp['config']['weight_decay'])
    alpha=torch.tensor(cp['config']['class_weights'],device='cuda')
    output=a.output_dir;output.mkdir(parents=True,exist_ok=False)
    config=dict(experiment='rgb_manual_finetune_v1',epochs=a.epochs,lr=a.lr,seed=seed,batch_size=2,dropout=cp['config']['dropout'],weight_decay=cp['config']['weight_decay'],augmentation=False,bn_statistics_and_affine_frozen=True,loss='masked focal gamma2 + 0.2 dice on corrected entries',selection='highest manual-val accuracy; tie lower full-val loss; epoch0 eligible',parent_checkpoint=str(a.parent_checkpoint.resolve()),parent_sha256=ref.digest(a.parent_checkpoint),data_dir=str(a.data_dir.resolve()),classes=ref.NAMES,manual_val_entries=41652,corrected_train_entries=9617,limitations=['Eight targeted training tiles; small pilot; repeated entries included.','Validation for selection is not independent test evidence.','Manual polygons 2025 versus LiDAR 2024; no visibility filter.','Only corrected entries directly supervised; other predictions may change.','No test data loaded. No oversampling or replay.'])
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for path,name in [(Path(__file__),'training_source.py'),(Path(ref.__file__),'evaluation_helper_source.py'),(ref.REPO/'src/PointnetPP/pointnet2_aerial_optimized.py','model_source.py'),(a.data_dir/'label_changes.csv','label_changes.csv'),(a.reference,'manual_reference_used.gpkg')]:shutil.copyfile(path,output/name)
    (output/'data_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    @torch.no_grad()
    def evaluate():
        model.eval();cm=np.zeros((5,5),np.int64);mm=cm.copy();loss=0.;npoints=0;areas={}
        for start in range(0,len(vf),24):
            features=torch.from_numpy(vf[start:start+24].copy()).cuda();target=torch.from_numpy(vy[start:start+24].copy()).cuda()
            logits=model(features);ref.require(bool(torch.isfinite(logits).all()),'Invalid validation logits')
            loss+=float(loss_fn(logits.transpose(1,2).reshape(-1,5),target.reshape(-1),alpha))*target.numel();npoints+=target.numel()
            pred=logits.argmax(1).cpu().numpy();truth=target.cpu().numpy()
            cm+=np.bincount((truth*5+pred).reshape(-1),minlength=25).reshape(5,5)
            for k,pr in enumerate(pred):
                i=start+k
                if i in manual:
                    gid,t=manual[i];keep=t>=0
                    mat=np.bincount(t[keep]*5+pr[keep],minlength=25).reshape(5,5);mm+=mat;areas[gid]=scores(mat)
        return dict(full_val=dict(loss=loss/npoints,**scores(cm)),manual_val=scores(mm),manual_areas=areas)
    best=None;history=[]
    for epoch in range(a.epochs+1):
        tick=time.perf_counter();train_loss=None
        if epoch:
            model.train()
            for m in bn:m.eval()
            order=np.random.default_rng(seed+epoch).permutation(len(ids));total=0.;n=0
            for start in range(0,len(order),2):
                batch=order[start:start+2];features=torch.from_numpy(xx[batch].copy()).cuda();target=torch.from_numpy(yy[batch].copy()).cuda();selected=torch.from_numpy(mask[batch].copy()).cuda()
                opt.zero_grad(set_to_none=True);logits=model(features)
                loss=loss_fn(logits.transpose(1,2)[selected],target[selected],alpha)
                ref.require(bool(torch.isfinite(loss)),'Invalid training loss');loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                total+=float(loss)*int(selected.sum());n+=int(selected.sum())
            train_loss=total/n
        result=evaluate()
        for m,state in zip(bn,bnstate):
            ref.require(all(torch.equal(m.state_dict()[k].cpu(),v) for k,v in state.items()),'BatchNorm changed')
        if epoch==0:
            ref.require(abs(result['manual_val']['accuracy']-0.8176077979448766)<1e-4,'Epoch0 differs from prior RGB diagnosis; do not interpret fine-tuning')
        key=(result['manual_val']['accuracy'],-result['full_val']['loss']);improved=best is None or key>best
        if improved:best=key;bestepoch=epoch
        row=dict(epoch=epoch,train_masked_loss=train_loss,manual_val_accuracy=result['manual_val']['accuracy'],full_val_accuracy=result['full_val']['accuracy'],full_val_mean_iou=result['full_val']['mean_iou'],full_val_loss=result['full_val']['loss'],seconds=time.perf_counter()-tick);history.append(row)
        (output/f'metrics_epoch_{epoch:03d}.json').write_text(json.dumps(result,indent=2)+'\n')
        state=dict(epoch=epoch,config=config,metadata=meta,model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),parent_epoch=48,results=result)
        torch.save(state,output/'last_checkpoint.pth')
        if improved:torch.save(state,output/'best_checkpoint.pth')
        with (output/'history.csv').open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(row));w.writeheader();w.writerows(history)
        print(f"EPOCH {epoch}/{a.epochs}: manual val={row['manual_val_accuracy']:.2%}; full val mIoU={row['full_val_mean_iou']:.4f}; best={bestepoch}; time={row['seconds']:.1f}s",flush=True)
    ref.require(ref.digest(a.parent_checkpoint)==config['parent_sha256'],'Parent checkpoint changed')
    (output/'summary.json').write_text(json.dumps(dict(complete=True,best_epoch=bestepoch,epoch0=history[0],selected=history[bestepoch],note='Epoch0 may remain best. Review full-validation per-class IoU for degradation; no test evaluation.'),indent=2)+'\n')
    print('FINE-TUNING ABGESCHLOSSEN; Original unveraendert. Beste Epoche:',bestepoch,flush=True);print(output)
if __name__=='__main__':main()
