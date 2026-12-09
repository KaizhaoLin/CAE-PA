"""FASA (class-wise, adapted): online train-only Gaussian statistics and val-loss feedback.
This object is NOT an nn.Module:
it adds no classifier parameters and no initialization random draws.
"""
import hashlib,json,os,time
from pathlib import Path
import torch
import torch.nn.functional as F

class FASAAdapter:
    def __init__(self,counts,dim,weight,out=None):
        assert counts.ndim==1 and bool((counts>0).all()) and weight>0
        self.c=len(counts);self.dim=dim;self.weight=float(weight);self.out=Path(out) if out else None
        self.mean=counts.new_zeros((self.c,dim));self.var=counts.new_zeros((self.c,dim));self.used=counts.new_zeros(self.c)
        inv=1/counts;self.prob=(inv/inv.sum()).clamp(0,1)
        self.initial_prob=self.prob.clone();self.previous_val=None
        self.total_generated=torch.zeros(self.c,dtype=torch.long,device=counts.device)
        self.total_observed=torch.zeros_like(self.total_generated)
        self.epoch=-1;self.phase=None;self.records=[];self.started=time.monotonic()

    def begin_phase(self,epoch,phase):
        assert phase in ['train','val','test']
        self.phase=phase
        if phase=='train':
            assert epoch==self.epoch+1;self.epoch=epoch
            self.generated=torch.zeros_like(self.total_generated);self.observed=torch.zeros_like(self.total_observed)
            self.batch_count=0;self.augmented_batches=0;self.augmentation_loss_sum=0.;self.augmentation_unweighted_loss_sum=0.
            self.prob_start=self.prob.clone()
        elif phase=='val':
            self.val_losses=self.prob.new_zeros(self.c);self.val_counts=torch.zeros_like(self.total_observed)

    @torch.no_grad()
    def update(self,x,y):
        assert self.phase=='train' and x.ndim==2 and x.shape[1]==self.dim
        assert len(x)==len(y) and bool(((y>=0)&(y<self.c)).all())
        for c in torch.unique(y):
            c=int(c);feat=x[y==c].detach();mean=feat.mean(0);var=feat.var(0,unbiased=False);n=len(feat)
            if n>1:var=var*n/(n-1)
            if self.used[c]>0:
                self.mean[c]=.1*mean+.9*self.mean[c];self.var[c]=.1*var+.9*self.var[c]
            else:
                self.mean[c]=mean;self.var[c]=var;self.used[c]+=1
            self.observed[c]+=n;self.total_observed[c]+=n

    @torch.no_grad()
    def generate(self):
        assert self.phase=='train'
        # Match official CPU torch.rand / torch.normal followed by device copy.
        rand=torch.rand(self.c).to(self.prob.device);selected=torch.where(rand<self.prob)[0]
        xs=[];ys=[]
        for c in selected:
            c=int(c)
            if self.used[c]==0:continue
            std=torch.sqrt(self.var[c]);x=self.mean[c]+std*torch.normal(0,1,size=std.shape).to(std.device)
            xs.append(x.unsqueeze(0));ys.append(c)
        if not xs:return None,None
        return torch.cat(xs,0).detach(),torch.tensor(ys,device=self.prob.device,dtype=torch.long)

    def train_step(self,x,y,classifier,epoch):
        assert self.phase=='train' and epoch==self.epoch
        self.batch_count+=1;self.update(x,y)
        if epoch<1:return x.new_zeros(())
        aug,labels=self.generate()
        if aug is None:return x.new_zeros(())
        assert not aug.requires_grad and len(labels)<=self.c and len(labels.unique())==len(labels)
        logits=classifier(aug)
        # Independent synthetic CE: sum(lambda*CE_i)/N_generated, with no original
        # real-sample class weights, no concatenation, and no PA alpha/budget.
        unweighted=F.cross_entropy(logits,labels,reduction='mean');loss=self.weight*unweighted
        counts=torch.bincount(labels,minlength=self.c);self.generated+=counts;self.total_generated+=counts
        self.augmented_batches+=1;self.augmentation_loss_sum+=float(loss.detach());self.augmentation_unweighted_loss_sum+=float(unweighted.detach())
        return loss

    @torch.no_grad()
    def collect_validation(self,log_prob,labels,mask):
        assert self.phase=='val'
        keep=mask.view(-1).bool();y=labels[keep];lp=log_prob[keep].detach()
        losses=F.nll_loss(lp,y,reduction='none')
        self.val_losses.scatter_add_(0,y,losses);self.val_counts+=torch.bincount(y,minlength=self.c)

    @torch.no_grad()
    def finish_validation(self):
        assert self.phase=='val' and self.val_counts.sum()>0
        # Official dynamic_sampling divides class sums by total validation count.
        # With fixed per-class validation counts, this has the same sign of change
        # as per-class averages. Class-wise variant: singleton groups, no clustering.
        current=self.val_losses/self.val_counts.sum()
        if self.previous_val is not None:
            delta=current-self.previous_val
            self.prob=torch.where(delta>0,self.prob*.9,torch.where(delta<0,self.prob*1.1,self.prob)).clamp(0,1)
        self.previous_val=current.clone();self.feedback=current

    def state(self):
        return {k:v.detach().cpu().clone() for k,v in {'mean':self.mean,'variance':self.var,'used':self.used,'probability':self.prob,'previous_validation_loss':self.previous_val,'total_generated':self.total_generated,'total_observed':self.total_observed}.items()}

    def record(self):
        assert self.phase=='test'
        assert torch.isfinite(self.mean).all() and torch.isfinite(self.var).all() and (self.var>=0).all()
        row={'epoch':self.epoch+1,'augmentation_weight':self.weight,'probability_before_train':self.prob_start.cpu().tolist(),'probability_after_validation':self.prob.cpu().tolist(),'real_supervised_counts':self.observed.cpu().tolist(),'generated_counts':self.generated.cpu().tolist(),'total_generated_counts':self.total_generated.cpu().tolist(),'train_batches':self.batch_count,'augmented_batches':self.augmented_batches,'augmentation_loss_sum_over_batches':self.augmentation_loss_sum,'augmentation_unweighted_ce_sum_over_batches':self.augmentation_unweighted_loss_sum,'validation_loss_sum_per_class':self.val_losses.cpu().tolist(),'validation_counts':self.val_counts.cpu().tolist(),'feedback_class_loss_over_total_count':self.feedback.cpu().tolist(),'feature_mean_sha256':hashlib.sha256(self.mean.cpu().numpy().tobytes()).hexdigest(),'feature_variance_sha256':hashlib.sha256(self.var.cpu().numpy().tobytes()).hexdigest(),'elapsed_seconds':time.monotonic()-self.started}
        self.records.append(row)
        if self.out:
            with (self.out/'fasa_epochs.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        return row


def make_adapter(args,counts,dim):
    weight = float(os.environ.get('FASA_AUG_WEIGHT', '0'))
    if weight == 0:
        return None
    return FASAAdapter(counts, dim, weight, Path(args.save_name).parent)
