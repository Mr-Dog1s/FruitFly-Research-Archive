#!/usr/bin/env python3
"""HippieLake 9.2: factory temporal diagnostic + native KC->MBON replay pilot.
Frozen upstream spike trains; only MBON dynamics are differentiated.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

DT = .1
STEPS = 1000
DELAY = 19  # First Sniff queue length DELAY_STEPS + 1
REFRACTORY = 22
REST = -52.
THRESHOLD = -45.
WEIGHT_SCALE = .275
POISSON_SCALE = 250.
SURROGATE_SCALE = .1
CHANNELS = ['DA1', 'VA1d', 'VM5d', 'DL1']
LABELS = np.array([1, 0, 1, 0], dtype=np.float32) # arbitrary assigned associations
TEMPERATURE = .25


def sparse_gpu(w, device):
    w = w.tocsr()
    return torch.sparse_csr_tensor(torch.as_tensor(w.indptr, dtype=torch.int64),
        torch.as_tensor(w.indices, dtype=torch.int64), torch.as_tensor(w.data, dtype=torch.float32),
        size=w.shape).to(device)


def load_graph(path):
    d = np.load(path / 'subgraph.npz', allow_pickle=False)
    W = sp.csr_matrix((d['weights'].astype(np.float32), d['indices'], d['indptr']),
                     shape=tuple(d['shape']))
    W.sum_duplicates(); W.eliminate_zeros(); W.sort_indices()
    df = pd.read_csv(path / 'neuron_inventory.csv', dtype={'root_id': str}, low_memory=False).fillna('')
    df = df.sort_values('local_index').reset_index(drop=True)
    assert np.array_equal(df.local_index.to_numpy(), np.arange(W.shape[0]))
    assert np.array_equal(df.sim_index.to_numpy(), d['original_neuron_indices'])
    assert W.shape[0] == W.shape[1]
    cfg = json.loads((path / 'configuration.json').read_text())
    assert cfg.get('kc_recurrent_scale', 1.) == 1. and cfg.get('dan_feedback_scale', 1.) == 1., 'Use the unmodified factory graph.'
    return W, df


def make_bank(count, seed):
    # Equal number per odor and intensity. Independent RNG per bank.
    rng = np.random.default_rng(seed)
    odor = np.repeat(np.arange(4), count)
    intensity = np.tile(np.resize(np.array([25., 50., 75., 100.]), count), 4)
    order = rng.permutation(len(odor))
    return pd.DataFrame({'odor_index': odor[order], 'odor': np.array(CHANNELS)[odor[order]],
        'intensity': intensity[order], 'target': LABELS[odor[order]],
        'sample_id': np.arange(len(odor))})


class Factory:
    def __init__(self, W, df, device):
        self.device = device; self.n = W.shape[0]
        self.kc = np.flatnonzero(df.cell_class.to_numpy() == 'Kenyon_Cell')
        self.mb = np.flatnonzero(df.cell_class.to_numpy() == 'MBON')
        self.groups = [np.flatnonzero((df.cell_class.to_numpy() == 'olfactory') &
            ((df.cell_type.to_numpy() == 'ORN_'+c) | (df.hemibrain_type.to_numpy() == 'ORN_'+c))) for c in CHANNELS]
        assert all(len(g) for g in self.groups) and len(self.kc) and len(self.mb)
        self.inputs = np.unique(np.concatenate(self.groups))
        self.min_pop = min(map(len, self.groups))
        self.input_gpu = torch.as_tensor(self.inputs, device=device)
        self.kc_gpu = torch.as_tensor(self.kc, device=device)
        self.mb_gpu = torch.as_tensor(self.mb, device=device)
        self.W = sparse_gpu(W, device)
        # All presynaptic sources except KCs and MBONs are frozen external drive.
        keep = np.ones(self.n, dtype=np.float32); keep[self.kc] = 0; keep[self.mb] = 0
        bg = W[self.mb, :].multiply(keep[None, :]).tocsr(); bg.eliminate_zeros()
        self.bg = sparse_gpu(bg, device)
        self.refrac = torch.full((self.n,), REFRACTORY, device=device, dtype=torch.float32)
        self.refrac[torch.as_tensor(np.flatnonzero(df.cell_class.to_numpy() == 'olfactory'), device=device)] = 0
        self.stages = {c: np.flatnonzero(df.cell_class.to_numpy() == c) for c in ['olfactory','ALPN','Kenyon_Cell','MBON']}

    @torch.no_grad()
    def record(self, bank, seed, batch_size, output, name):
        n = len(bank); nk = len(self.kc); nm = len(self.mb)
        packed = np.lib.format.open_memmap(output / f'{name}_kc_packed.npy', mode='w+', dtype=np.uint8,
                    shape=(n, STEPS, (nk+7)//8))
        bg = np.lib.format.open_memmap(output / f'{name}_background.npy', mode='w+', dtype=np.float32,
                    shape=(n, STEPS, nm))
        mb_counts = np.empty((n,nm), np.float32)
        bins = {c: np.empty((n,10,len(idx)), np.uint16) for c,idx in self.stages.items()}
        for start in range(0,n,batch_size):
            sub = bank.iloc[start:start+batch_size]; b = len(sub)
            rates = np.zeros((b,len(self.inputs)),np.float32)
            for i, row in enumerate(sub.itertuples()):
                g = self.groups[row.odor_index]
                rates[i, np.searchsorted(self.inputs,g)] = row.intensity*self.min_pop/len(g)
            generator = torch.Generator(device=self.device).manual_seed(seed+start)
            prob = torch.as_tensor(rates,device=self.device)*DT/1000
            ext_spikes = torch.rand((STEPS,b,len(self.inputs)),device=self.device,generator=generator) < prob
            v = torch.full((b,self.n),REST,device=self.device); s = torch.zeros_like(v); g = torch.zeros_like(v)
            r = self.refrac[None,:].expand(b,-1).clone(); zero = torch.zeros_like(v)
            queue = [zero]*DELAY
            kc_hist = torch.empty((b,STEPS,nk),device=self.device,dtype=torch.uint8)
            bg_hist = torch.empty((b,STEPS,nm),device=self.device)
            counts = torch.zeros((b,self.n),device=self.device)
            for t in range(STEPS):
                # Record previous-step spikes, exactly those entering recurrence.
                kc_hist[:,t] = s[:,self.kc_gpu].to(torch.uint8)
                bg_hist[:,t] = torch.sparse.mm(self.bg,s.T.contiguous()).T*WEIGHT_SCALE
                rec = torch.sparse.mm(self.W,s.T.contiguous()).T*WEIGHT_SCALE
                delayed = queue.pop(0); queue.append(rec)
                r = torch.where(s>0,torch.zeros_like(r),r+1)
                new_g = g*(1-DT/5.) + delayed*(r>=self.refrac).float()
                ext = torch.zeros_like(v); ext[:,self.input_gpu] = ext_spikes[t].float()*POISSON_SCALE*WEIGHT_SCALE
                v = v+ext; v = v+(DT/20.)*(g-(v-REST))
                s = (v>THRESHOLD).float(); v = v*(1-s)+REST*s; g = new_g*(1-s)
                counts += s
                if (t+1)%100==0:
                    for c,idx in self.stages.items():
                        bins[c][start:start+b,t//100] = counts[:,idx].cpu().numpy().astype(np.uint16)
                    counts.zero_()
            packed[start:start+b] = np.packbits(kc_hist.cpu().numpy(),axis=-1)
            bg[start:start+b] = bg_hist.cpu().numpy()
            mb_counts[start:start+b] = bins['MBON'][start:start+b].sum(axis=1)
            if start% (batch_size*4)==0: print(f'CACHE {name} {start+b}/{n}',flush=True)
        packed.flush(); bg.flush(); bank.to_csv(output/f'{name}_bank.csv',index=False)
        np.savez_compressed(output / f'{name}_temporal.npz', **bins)
        return packed,bg,mb_counts,bins


def normalized(x):
    n = np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(n,1e-12)


def temporal_probe(train, val, train_bank, val_bank, output):
    # Fit centroids on train only. Report all presentations, and active-only
    # test accuracy with coverage. Centroids are computed separately within
    # each intensity from active training rows; no silent-class shortcut.
    rows=[]
    for stage in train:
        for j in range(11):
            a = train[stage][:,j].astype(np.float32) if j<10 else train[stage].sum(axis=1).astype(np.float32)
            b = val[stage][:,j].astype(np.float32) if j<10 else val[stage].sum(axis=1).astype(np.float32)
            for intensity in [25.,50.,75.,100.]:
                ai = train_bank.intensity.to_numpy()==intensity; bi = val_bank.intensity.to_numpy()==intensity
                y = val_bank.odor_index.to_numpy()[bi]; v=b[bi]; active=v.sum(1)>0
                centroids=[]
                for k in range(4):
                    use=ai & (train_bank.odor_index.to_numpy()==k) & (a.sum(1)>0)
                    centroids.append(normalized(a[use]).mean(0) if use.any() else np.zeros(a.shape[1],np.float32))
                c=np.asarray(centroids); score=normalized(v)@normalized(c).T
                # Tie credit, including uniform chance for silent queries.
                score[:,np.linalg.norm(c,axis=1)==0] = -np.inf
                if np.all(np.linalg.norm(c,axis=1)==0):
                    credit=np.full(len(y),.25)
                else:
                    ties=np.isclose(score,score.max(1,keepdims=True),rtol=0,atol=1e-8)
                    credit=ties[np.arange(len(y)),y]/ties.sum(1); credit[~active]=.25
                rows.append(dict(stage=stage,window=f'{j*10}-{j*10+10}' if j<10 else '0-100',intensity=intensity,
                    accuracy=float(credit.mean()),active_accuracy=float(credit[active].mean()) if active.any() else np.nan,
                    coverage=float(active.mean()),active_fraction=float((v>0).mean())))
    df=pd.DataFrame(rows); df.to_csv(output/'temporal_diagnostics.csv',index=False)
    print('\nTEMPORAL PROBE (held-out, mean across intensities)')
    print(df.groupby(['stage','window'],sort=False)[['accuracy','active_accuracy','coverage']].mean().round(4).to_string(),flush=True)


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x); return (x>0).to(x.dtype)
    @staticmethod
    def backward(ctx,grad):
        x,=ctx.saved_tensors
        return grad*SURROGATE_SCALE/(1+(math.pi*x).square())


class Replay(nn.Module):
    def __init__(self,W,kc,mb,groups,device):
        super().__init__()
        w=W[mb,:][:,kc].tocoo(); w.sum_duplicates(); w.eliminate_zeros()
        self.register_buffer('row',torch.as_tensor(w.row,dtype=torch.long,device=device))
        self.register_buffer('col',torch.as_tensor(w.col,dtype=torch.long,device=device))
        self.register_buffer('factory',torch.as_tensor(w.data,dtype=torch.float32,device=device))
        self.register_buffer('recurrent',torch.as_tensor(W[mb,:][:,mb].toarray(),dtype=torch.float32,device=device))
        self.register_buffer('groups',torch.as_tensor(groups,dtype=torch.long,device=device))
        self.log_scale=nn.Parameter(torch.zeros_like(self.factory)); self.nk=len(kc); self.nm=len(mb)

    def forward(self,kc,bg):
        # kc/bg are presynaptic activity from the exact same factory time grid.
        w=self.factory.new_zeros((self.nm,self.nk)).index_put((self.row,self.col),self.factory*self.log_scale.exp())
        drive=F.linear(kc,w)*WEIGHT_SCALE+bg
        b=kc.shape[0]; v=drive.new_full((b,self.nm),REST); s=torch.zeros_like(v); g=torch.zeros_like(v)
        r=drive.new_full((b,self.nm),REFRACTORY); queue=[torch.zeros_like(v)]*DELAY
        counts=torch.zeros_like(v)
        for t in range(kc.shape[1]):
            rec=drive[:,t]+F.linear(s,self.recurrent)*WEIGHT_SCALE
            delayed=queue.pop(0); queue.append(rec)
            r=torch.where(s.detach()>0,torch.zeros_like(r),r+1)
            new_g=g*(1-DT/5.)+delayed*(r>=REFRACTORY).float()
            v=v+(DT/20.)*(g-(v-REST))
            s=Spike.apply(v-THRESHOLD); gate=s.detach()
            v=v*(1-gate)+REST*gate; g=new_g*(1-gate); counts=counts+s
        logits=(counts[:,self.groups[1]].mean(1)-counts[:,self.groups[0]].mean(1))/TEMPERATURE
        return logits,counts


def get_batch(cache,idx,nk,device):
    p,bg=cache[:2]
    k=np.unpackbits(np.asarray(p[idx]),axis=-1,count=nk)
    return (torch.as_tensor(k,device=device,dtype=torch.float32),
            torch.as_tensor(np.asarray(bg[idx]),device=device,dtype=torch.float32))


def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)


def evaluate(model,cache,bank,batch,device):
    logits=[]; counts=[]
    with torch.no_grad():
        for start in range(0,len(bank),batch):
            idx=np.arange(start,min(start+batch,len(bank)))
            x,bg=get_batch(cache,idx,model.nk,device)
            l,c=model(x,bg); logits.append(l.cpu().numpy()); counts.append(c.cpu().numpy())
    l=np.concatenate(logits); c=np.concatenate(counts); y=bank.target.to_numpy()
    signed=(2*y-1)*l; acc=(signed>0).astype(float)+.5*(signed==0)
    metrics=dict(accuracy=float(acc.mean()),bce=float(np.logaddexp(0,-signed).mean()),
                 margin=float(signed.mean()),silent_fraction=float((c.sum(1)==0).mean()),
                 mean_spikes=float(c.mean()),tie_fraction=float((l==0).mean()),
                 factory_replay_count_mae=float(np.abs(c-cache[2]).mean()))
    for odor in CHANNELS: metrics[odor+'_accuracy']=float(acc[bank.odor.to_numpy()==odor].mean())
    return metrics,l,c


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True)
    p.add_argument('--updates',type=int,default=512); p.add_argument('--batch',type=int,default=8)
    p.add_argument('--record-batch',type=int,default=16); p.add_argument('--train-per-odor',type=int,default=64)
    p.add_argument('--val-per-odor',type=int,default=32); p.add_argument('--seed',type=int,default=20261117)
    p.add_argument('--interval',type=int,default=64); p.add_argument('--lr',type=float,default=.003)
    args=p.parse_args()
    assert args.train_per_odor>=4 and args.val_per_odor>=4 and args.updates>0 and args.batch>0 and args.interval>0 and args.record_batch>0
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('highest')
    torch.set_grad_enabled(True)
    t0=time.perf_counter(); W,df=load_graph(args.source)
    out=args.source.parent/('hippie_pavlov_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(); cfg=dict(vars(args)); cfg['source']=str(args.source.resolve()); cfg.update(mode='frozen_upstream_replay',channels=CHANNELS,labels=LABELS.tolist(),dt=DT,steps=STEPS,temperature=TEMPERATURE,weight_bounds=[.5,1.5],surrogate_scale=SURROGATE_SCALE,delay_queue=DELAY)
    (out/'configuration.json').write_text(json.dumps(cfg,indent=2)); print('RESULTS',out,flush=True)
    factory=Factory(W,df,device); print('DEVICE',device,'NEURONS',factory.n,'KC',len(factory.kc),'MBON',len(factory.mb),'INPUT SIZES',[len(g) for g in factory.groups],flush=True)
    tb=make_bank(args.train_per_odor,args.seed+10); vb=make_bank(args.val_per_odor,args.seed+20)
    tr=factory.record(tb,args.seed+100000,args.record_batch,out,'train')
    va=factory.record(vb,args.seed+200000,args.record_batch,out,'validation')
    temporal_probe(tr[3],va[3],tb,vb,out)
    # Fixed output groups: balance by factory training-bank firing rate, not labels.
    rng=np.random.default_rng(args.seed+30); order=np.argsort(tr[2].mean(0),kind='stable'); assert len(order)%2==0
    pairs=order.reshape(-1,2).copy(); flip=rng.random(len(pairs))<.5; pairs[flip]=pairs[flip,::-1]
    groups=pairs.T.copy(); np.savez(out/'readout.npz',groups=groups,mbon_local_indices=factory.mb,kc_local_indices=factory.kc)
    model=Replay(W,factory.kc,factory.mb,groups,device); del factory
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    print('TRAINABLE NATIVE SYNAPSES',model.log_scale.numel(),flush=True)
    # Replay numerical audit is only meaningful at factory weights.
    base,l,c=evaluate(model,va,vb,args.batch,device)
    orig=va[2]; original_logits=(orig[:,groups[1]].mean(1)-orig[:,groups[0]].mean(1))/TEMPERATURE
    print('FACTORY REPLAY AUDIT',json.dumps({'count_mae':base['factory_replay_count_mae'],'factory_mean_spikes':float(orig.mean()),'replay_mean_spikes':base['mean_spikes'],'logit_mae':float(np.abs(original_logits-l).mean())}),flush=True)
    # Exact equivalence is not assumed; a large mismatch indicates implementation error or strong numerical sensitivity.
    if base['factory_replay_count_mae'] > max(.5,.2*float(orig.mean())):
        raise RuntimeError('Factory replay mismatch is large; inspect before training.')
    hist=[]; best=float('inf'); started=time.perf_counter()
    def checkpoint(step,metrics,logits,counts):
        nonlocal best
        metrics=dict(metrics); metrics.pop('factory_replay_count_mae',None)
        metrics.update(step=step,displacement=float((model.log_scale.detach().exp()-1).square().mean().sqrt().item()))
        hist.append(metrics); pd.DataFrame(hist).to_csv(out/'evaluation.csv',index=False)
        pred=vb.copy(); pred['logit']=logits; pred['predicted_probability']=1/(1+np.exp(-np.clip(logits,-80,80)))
        pred['mbon_spikes']=counts.sum(1); pred.to_csv(out/f'validation_{step:05d}.csv',index=False)
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'configuration':cfg,'metrics':metrics}
        atomic_save(state,out/'latest.pt')
        if metrics['bce']<best:
            best=metrics['bce']; atomic_save(state,out/'best.pt')
        print('VALIDATION',step,json.dumps(metrics),flush=True)
    checkpoint(0,base,l,c)
    rng=np.random.default_rng(args.seed+40); n=len(tb); stream=[]
    # Full balanced epochs shuffled independently of the label policy.
    with open(out/'training.csv','w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['step','bce','accuracy','grad_norm','nonzero_grad_fraction','saturation_fraction','seconds'])
        for step in range(1,args.updates+1):
            ts=time.perf_counter()
            while len(stream)<args.batch: stream.extend(rng.permutation(n).tolist())
            idx=np.array(stream[:args.batch]); del stream[:args.batch]
            x,bg=get_batch(tr,idx,model.nk,device); y=torch.as_tensor(tb.target.to_numpy()[idx],dtype=torch.float32,device=device)
            optimizer.zero_grad(set_to_none=True); l,c=model(x,bg); loss=F.binary_cross_entropy_with_logits(l,y)
            loss.backward(); grad=model.log_scale.grad
            if grad is None or not torch.isfinite(grad).all(): raise RuntimeError('Missing/nonfinite gradient')
            frac=float((grad!=0).float().mean()); norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            if step==1 and norm<=1e-12: raise RuntimeError('First update has effectively zero gradient')
            optimizer.step()
            with torch.no_grad():
                model.log_scale.clamp_(math.log(.5),math.log(1.5))
                z=model.log_scale.exp(); sat=float(((z<=.5001)|(z>=1.4999)).float().mean())
                signed=(2*y-1)*l; acc=float(((signed>0).float()+.5*(signed==0).float()).mean())
            writer.writerow([step,float(loss.detach()),acc,norm,frac,sat,time.perf_counter()-ts]); f.flush()
            if step==1 or step%16==0: print(f'TRAIN {step}/{args.updates} BCE={float(loss.detach()):.4f} acc={acc:.3f} grad={norm:.5g} coverage={frac:.4f} sat={sat:.4f}',flush=True)
            if step%args.interval==0 or step==args.updates:
                m,lval,cval=evaluate(model,va,vb,args.batch,device); checkpoint(step,m,lval,cval)
    print('PAVLOV COMPLETE',out,'train_seconds',time.perf_counter()-started,'total_seconds',time.perf_counter()-t0,flush=True)

if __name__=='__main__': main()
