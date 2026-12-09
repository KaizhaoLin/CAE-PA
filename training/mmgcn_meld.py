import argparse, hashlib, json, os, random, time, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix
from datasets.mmgcn import ROOT, NAMES, MELDGraph, sha
from models.mmgcn import Transfer
from models.losses import MaskedNLLLoss
from utils.augmentation import generate_features_simple

def write(path,obj):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def append(p,o):
    with Path(p).open('a') as f:f.write(json.dumps(o,allow_nan=False)+'\n')
def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['linear','fixed','cae','full'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--warmup',type=int);p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--dropout',type=float,default=.4);p.add_argument('--gnn-layers',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--l2',type=float,default=1e-5)
    p.add_argument('--scale-factor',type=float,default=.5);p.add_argument('--tau',type=float,default=.6)
    p.add_argument('--alpha',type=float,default=.05);p.add_argument('--device',default='cuda')
    p.add_argument('--evaluate', type=Path)
    return p

def move(b,d):return {k:v.to(d) if torch.is_tensor(v) else v for k,v in b.items()}
def metrics(y,p):
    c=f1_score(y,p,labels=range(7),average=None,zero_division=0)*100
    return dict(macro_f1=float(c.mean()),weighted_f1=float(f1_score(y,p,average='weighted',zero_division=0)*100),
        fear_f1=float(c[2]),tail_f1=float(c[[2,3,5]].mean()),per_class_f1=c.tolist(),
        confusion_matrix=confusion_matrix(y,p,labels=range(7)).tolist(),n=len(y))
def evaluate(m,loader,device,loss_fn):
    m.eval();ys=[];ps=[];ids=[];total=0.;n=0
    with torch.no_grad():
        for raw in loader:
            b=move(raw,device);logits,_=m(b);y=b['labels'];lp=torch.log_softmax(logits,-1)
            loss=loss_fn(lp,y,torch.ones_like(y));assert torch.isfinite(loss)
            total+=float(loss)*len(y);n+=len(y);ys.extend(y.cpu().tolist());ps.extend(lp.argmax(-1).cpu().tolist())
            ids.extend(f'{loader.dataset.split}:{k}' for k in b['keys'])
    assert len(ids)==len(set(ids))==len(ys)
    met=metrics(ys,ps);met['loss']=total/n
    return met,dict(labels=np.array(ys),predictions=np.array(ps),ids=np.array(ids))
def rng_digest():
    h=hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    h.update(repr(random.getstate()).encode());h.update(repr(np.random.get_state()).encode())
    if torch.cuda.is_available():
        for s in torch.cuda.get_rng_state_all():h.update(s.cpu().numpy().tobytes())
    return h.hexdigest()
def main():
    a=parser().parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    assert not (out/'metrics.jsonl').exists(),'Existing runs are immutable'
    if a.method=='full':
        assert a.warmup is not None and 0 <= a.warmup < a.epochs
    torch.set_num_threads(2)
    seed_all(a.seed)
    datasets={s:MELDGraph(s,a) for s in ('train','dev','test')}
    a.n_speakers=len(datasets['train'].vocab)
    a.max_seq_len=max(ds.audit['max_length'] for ds in datasets.values())
    loaders={s:DataLoader(ds,batch_size=a.batch_size,shuffle=s=='train',num_workers=0,collate_fn=ds.collate_fn,
        generator=torch.Generator().manual_seed(a.seed+i)) for i,(s,ds) in enumerate(datasets.items())}
    device=torch.device(a.device);m=Transfer(a,datasets['train'].counts).to(device)
    counts=torch.tensor(datasets['train'].counts,dtype=torch.float32,device=device)
    weights=1/(counts+1);weights=weights/weights.sum()*7
    loss_fn=MaskedNLLLoss(weight=weights)
    opt=torch.optim.Adam(m.parameters(),lr=a.lr,weight_decay=a.l2)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    cfg.update(optimizer='Adam',loss='verified weighted cross entropy (all heads)',class_weights=weights.cpu().tolist(),
        selector='strict dev W-F1 rounded to two decimals; earliest tie',test_policy='evaluate once after training on dev-selected checkpoint',
        dataset_audits={s:ds.audit for s,ds in datasets.items()},speaker_vocab=datasets['train'].vocab,
        actual_device=os.environ.get('CUDA_VISIBLE_DEVICES'),representation_dimension=900,
        rng_protocol='mmgcn_migration_v1: shared backbone, isolated Gaussian head initialization, independent loader generators; no reseeding',
        initial_encoder_sha256=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.encoder.state_dict().values())).hexdigest(),
        initial_centers_sha256=None if a.method=='linear' else hashlib.sha256(m.smax_fc.centers.detach().cpu().numpy().tobytes()).hexdigest(),
        sources={str(p.relative_to(ROOT)):sha(p) for folder in ('models','datasets','training','experiments') for p in (ROOT/folder).glob('*.py')})
    write(out/'config.json',cfg)
    if a.evaluate:
        m.load_state_dict(torch.load(a.evaluate,map_location=device,weights_only=True))
        met,pred=evaluate(m,loaders['test'],device,loss_fn)
        write(out/'evaluation.json',met)
        np.savez_compressed(out/'predictions.npz',**pred)
        return
    best=-float('inf');selected=None;durations=[];cumulative=np.zeros(7,dtype=np.int64);history=[]
    if a.method!='linear':history=[m.smax_fc.centers.detach().cpu().numpy().copy()]
    for epoch in range(1,a.epochs+1):
        t=time.monotonic();m.train();total=0.;n=0;generated=np.zeros(7,dtype=np.int64);grad_seen=False
        for raw in loaders['train']:
            b=move(raw,device);opt.zero_grad(set_to_none=True);logits,h=m(b);y=b['labels']
            if a.method=='full' and epoch>a.warmup:
                aug,labels=generate_features_simple(m,h,y,device,alpha=a.alpha,tau=a.tau)
                generated+=torch.bincount(labels[len(y):],minlength=7).cpu().numpy()
                logits=m.smax_fc(aug)
            else:labels=y
            loss=loss_fn(torch.log_softmax(logits,-1),labels,torch.ones_like(labels))
            assert torch.isfinite(loss),'Nonfinite loss'
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            assert torch.isfinite(norm),'Nonfinite gradients'
            grad_seen|=bool(m.encoder.linear_l.weight.grad.abs().sum()>0)
            opt.step();total+=float(loss.detach())*len(labels);n+=len(labels)
        assert grad_seen,'No gradient to backbone'
        cumulative+=generated
        dev,devpred=evaluate(m,loaders['dev'],device,loss_fn)
        if history:
            before=rng_digest();current=m.smax_fc.centers.detach().cpu().numpy().copy()
            prev=history[-1];absolute=np.linalg.norm(current.astype(float)-prev.astype(float),axis=1)
            relative=absolute/np.maximum(np.linalg.norm(prev.astype(float),axis=1),1e-12)
            append(out/'prototype_drift.jsonl',dict(epoch=epoch,absolute_l2=absolute.tolist(),relative_l2=relative.tolist(),pa_generated=int(generated.sum())))
            history.append(current);np.save(out/'prototype_centers.npy',np.stack(history))
            assert before==rng_digest(),'Drift changed RNG'
        if round(dev['weighted_f1'],2)>best:
            best=round(dev['weighted_f1'],2)
            selected=dict(epoch=epoch,dev=dev,pa_experienced=bool(cumulative.sum()),pa_counts=cumulative.tolist())
            torch.save(m.state_dict(),out/'best.pt');np.savez_compressed(out/'best_dev_predictions.npz',**devpred)
            write(out/'selected_checkpoint.json',selected)
        elapsed=time.monotonic()-t;durations.append(elapsed)
        row=dict(epoch=epoch,train_loss=total/n,dev=dev,pa_generated=generated.tolist(),elapsed_seconds=elapsed,
            peak_reserved_mb=torch.cuda.max_memory_reserved()/1024**2 if a.device=='cuda' else 0)
        from utils.runtime import state_hash, rng_hash
        row['state_sha256']=state_hash(m.state_dict());row['rng']=rng_hash()
        append(out/'metrics.jsonl',row)
        write(out/'status.json',dict(state='running',epoch=epoch,epochs=a.epochs,selected=selected,
            seconds_per_epoch=float(np.mean(durations[-10:])),eta_seconds=float(np.mean(durations[-10:])*(a.epochs-epoch))))
        print(f"epoch={epoch}/{a.epochs} train={total/n:.4f} devW={dev['weighted_f1']:.2f} PA={generated.sum()} time={elapsed:.1f}s peak={row['peak_reserved_mb']:.0f}MiB",flush=True)
    m.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    dev,dp=evaluate(m,loaders['dev'],device,loss_fn);saved=np.load(out/'best_dev_predictions.npz')
    assert all(np.array_equal(dp[k],saved[k]) for k in dp)
    test,tp=evaluate(m,loaders['test'],device,loss_fn);selected['test']=test
    np.savez_compressed(out/'predictions.npz',**tp);write(out/'selected_checkpoint.json',selected)
    result=dict(method=a.method,seed=a.seed,epochs=a.epochs,selected=selected,dev_predictions_replayed=True,
        drift_observation_rng_unchanged=True,
        mean_epoch_seconds=float(np.mean(durations)),test_used_for_selection=False)
    write(out/'results.json',result);write(out/'status.json',dict(state='complete',epoch=a.epochs,epochs=a.epochs))
    print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
