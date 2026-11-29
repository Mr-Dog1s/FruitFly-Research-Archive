#!/usr/bin/env python3
"""HippieLake 9.3: paired, fixed-budget label-flip experiment.
Requires the unchanged hippie_pavlov.py in the same directory.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import hippie_pavlov as p

RATES = (0, 10, 25)
BLOCKS = (2026111801, 2026111802)
TEST_SEED = 2026111901
TRAIN_PER_ODOR = 64
TEST_PER_ODOR = 128
UPDATES = 512
BATCH = 8
RECORD_BATCH = 16
LR = .003


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def schedule(n, seed):
    rng = np.random.default_rng(seed)
    stream = np.concatenate([rng.permutation(n) for _ in range(math.ceil(UPDATES*BATCH/n))])
    return stream[:UPDATES*BATCH].reshape(UPDATES, BATCH)


def masks(bank, seed):
    """Nested 26/256 and 64/256 masks, balanced by clean binary class.
    Each odor/intensity stratum has 16 rows; moderate: 1 or 2 flips,
    severe: 4 flips. No model-dependent sample selection.
    """
    rng = np.random.default_rng(seed)
    n = len(bank); y = bank.target.to_numpy()
    assert n == 256
    low = np.zeros(n, bool); high = np.zeros(n, bool)
    for label in (0, 1):
        strata = []
        for odor in range(4):
            for intensity in (25., 50., 75., 100.):
                idx = np.flatnonzero((y == label) & (bank.odor_index.to_numpy() == odor) & (bank.intensity.to_numpy() == intensity))
                if len(idx):
                    assert len(idx) == 16
                    strata.append(rng.permutation(idx))
        assert len(strata) == 8
        extra = set(rng.choice(8, size=5, replace=False).tolist())
        for j, idx in enumerate(strata):
            high[idx[:4]] = True
            low[idx[:1+(j in extra)]] = True
        assert low[y == label].sum() == 13 and high[y == label].sum() == 32
    assert np.all(~low | high)
    return {0: np.zeros(n, bool), 10: low, 25: high}


def save_predictions(path, bank, logits, counts):
    d = bank.copy(); d['logit'] = logits
    d['probability'] = 1/(1+np.exp(-np.clip(logits,-80,80)))
    d['mbon_spikes'] = counts.sum(1)
    margin = (2*d.target.to_numpy()-1)*logits
    d['accuracy_credit'] = (margin>0).astype(float)+.5*(margin==0)
    d['bce'] = np.logaddexp(0,-margin)
    d.to_csv(path,index=False)
    return d


def evaluate(model, cache, bank, device, path):
    metrics, logits, counts = p.evaluate(model,cache,bank,BATCH,device)
    metrics.pop('factory_replay_count_mae',None)
    d = save_predictions(path,bank,logits,counts)
    for intensity, rows in d.groupby('intensity'):
        metrics[f'intensity_{int(intensity)}_accuracy'] = float(rows.accuracy_credit.mean())
    active = d.mbon_spikes>0
    metrics['active_accuracy'] = float(d.loc[active,'accuracy_credit'].mean()) if active.any() else None
    z = model.log_scale.detach().exp()
    metrics['displacement'] = float((z-1).square().mean().sqrt())
    metrics['saturation'] = float(((z<=.5001)|(z>=1.4999)).float().mean())
    return metrics


def train(model, cache, bank, mask, plan, device, out):
    clean = bank.target.to_numpy().astype(np.float32)
    targets = np.where(mask,1-clean,clean).astype(np.float32)
    d = bank.copy(); d['clean_target'] = clean; d['training_target'] = targets; d['flipped'] = mask
    d.to_csv(out/'training_labels.csv',index=False)
    opt = torch.optim.Adam(model.parameters(),lr=LR)
    t0=time.perf_counter()
    with open(out/'training.csv','w',buffering=1) as f:
        f.write('step,bce,observed_label_accuracy,clean_label_accuracy,grad_norm,coverage,saturation,seconds\n')
        for step,idx in enumerate(plan,1):
            ts=time.perf_counter(); x,bg=p.get_batch(cache,idx,model.nk,device)
            y=torch.as_tensor(targets[idx],device=device); yc=torch.as_tensor(clean[idx],device=device)
            opt.zero_grad(set_to_none=True); l,_=model(x,bg)
            loss=F.binary_cross_entropy_with_logits(l,y); loss.backward()
            grad=model.log_scale.grad
            if grad is None or not torch.isfinite(grad).all(): raise RuntimeError('Missing/nonfinite gradient')
            coverage=float((grad!=0).float().mean()); norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            if step==1 and norm<=1e-12: raise RuntimeError('Zero initial gradient')
            opt.step()
            with torch.no_grad():
                model.log_scale.clamp_(math.log(.5),math.log(1.5)); z=model.log_scale.exp()
                sat=float(((z<=.5001)|(z>=1.4999)).float().mean())
                def acc(t):
                    s=(2*t-1)*l; return float(((s>0).float()+.5*(s==0).float()).mean())
                a,ac=acc(y),acc(yc)
            lv=float(loss.detach()); f.write(f'{step},{lv},{a},{ac},{norm},{coverage},{sat},{time.perf_counter()-ts}\n')
            if step==1 or step%64==0:
                print(f'TRAIN {step}/{len(plan)} loss={lv:.5f} observed_acc={a:.3f} clean_acc={ac:.3f} sat={sat:.4f}',flush=True)
    elapsed=time.perf_counter()-t0
    p.atomic_save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':len(plan)},out/'final.pt')
    return elapsed


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pilot',type=Path,required=True,help='Completed successful Pavlov results directory')
    args=ap.parse_args(); pilot=args.pilot.resolve()
    cfg=json.loads((pilot/'configuration.json').read_text()); source=Path(cfg['source']).resolve()
    assert cfg['mode']=='frozen_upstream_replay' and cfg['steps']==p.STEPS and cfg['temperature']==p.TEMPERATURE
    assert cfg['labels']==p.LABELS.tolist() and cfg['weight_bounds']==[.5,1.5]
    assert cfg['updates']==UPDATES and cfg['batch']==BATCH and cfg['lr']==LR
    assert cfg['dt']==p.DT and cfg['delay_queue']==p.DELAY and cfg['surrogate_scale']==p.SURROGATE_SCALE
    assert cfg['train_per_odor']==TRAIN_PER_ODOR and cfg['record_batch']==RECORD_BATCH
    torch.set_float32_matmul_precision('highest'); torch.set_grad_enabled(True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    W,df=p.load_graph(source); factory=p.Factory(W,df,device)
    readout=np.load(pilot/'readout.npz',allow_pickle=False); groups=readout['groups']
    assert np.array_equal(readout['mbon_local_indices'],factory.mb) and np.array_equal(readout['kc_local_indices'],factory.kc)
    assert groups.shape==(2,48) and np.array_equal(np.sort(groups.ravel()),np.arange(len(factory.mb)))
    assert (factory.n,len(factory.kc),len(factory.mb))==(9037,5177,96)
    out=source.parent/('hippie_bad_trip_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir()
    provenance=dict(pilot=str(pilot),source=str(source),blocks=list(BLOCKS),test_seed=TEST_SEED,train_per_odor=TRAIN_PER_ODOR,test_per_odor=TEST_PER_ODOR,updates=UPDATES,batch=BATCH,lr=LR,record_batch=RECORD_BATCH,nominal_poison_percent=list(RATES),actual_flip_counts=[0,26,64],tie_credit=.5,mode='frozen_upstream_replay',checkpoint='fixed_final_update',torch_version=str(torch.__version__),device=str(device),gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,hashes={str(f):digest(f) for f in [Path(__file__).resolve(),Path(p.__file__).resolve(),pilot/'configuration.json',pilot/'readout.npz',source/'subgraph.npz',source/'neuron_inventory.csv',source/'configuration.json']})
    (out/'configuration.json').write_text(json.dumps(provenance,indent=2)); np.savez(out/'readout.npz',groups=groups,mbon_local_indices=factory.mb,kc_local_indices=factory.kc)
    print('RESULTS',out,flush=True); t0=time.perf_counter()
    test_dir=out/'test'; test_dir.mkdir(); test=p.make_bank(TEST_PER_ODOR,TEST_SEED+10)
    test_cache=factory.record(test,TEST_SEED+100000,RECORD_BATCH,test_dir,'test')
    # Factory audit on the untouched replay. No parameter tuning on test data.
    base=p.Replay(W,factory.kc,factory.mb,groups,device); assert base.log_scale.numel()==62261
    m,l,c=p.evaluate(base,test_cache,test,BATCH,device)
    orig=test_cache[2]; orig_l=(orig[:,groups[1]].mean(1)-orig[:,groups[0]].mean(1))/p.TEMPERATURE
    audit=dict(count_mae=m['factory_replay_count_mae'],logit_mae=float(np.abs(orig_l-l).mean()),factory_mean_spikes=float(orig.mean()))
    (out/'replay_audit.json').write_text(json.dumps(audit,indent=2)); print('FACTORY REPLAY AUDIT',json.dumps(audit),flush=True)
    if audit['count_mae']>max(.5,.2*audit['factory_mean_spikes']): raise RuntimeError('Factory replay audit failed')
    m.pop('factory_replay_count_mae'); save_predictions(out/'factory_test_predictions.csv',test,l,c)
    (out/'factory_metrics.json').write_text(json.dumps(m,indent=2)); print('FACTORY TEST',json.dumps(m),flush=True); del base
    rows=[]
    for bi,seed in enumerate(BLOCKS,1):
        block=out/f'block_{bi}'; block.mkdir(); tb=p.make_bank(TRAIN_PER_ODOR,seed+10)
        cache=factory.record(tb,seed+100000,RECORD_BATCH,block,'train')
        plan=schedule(len(tb),seed+40); np.save(block/'minibatch_order.npy',plan)
        ms=masks(tb,seed+50)
        for rate in RATES:
            rd=block/f'poison_{rate:02d}'; rd.mkdir(); mask=ms[rate]
            print(f'RUN block={bi} poison={rate}% flips={mask.sum()}/{len(tb)}',flush=True)
            model=p.Replay(W,factory.kc,factory.mb,groups,device)
            assert torch.count_nonzero(model.log_scale)==0
            elapsed=train(model,cache,tb,mask,plan,device,rd)
            # Fixed terminal model only; never choose checkpoints by test performance.
            metrics=evaluate(model,test_cache,test,device,rd/'test_predictions.csv')
            metrics.update(block=bi,seed=seed,nominal_poison_pct=rate,actual_poison_fraction=float(mask.mean()),flip_count=int(mask.sum()),train_seconds=elapsed)
            (rd/'metrics.json').write_text(json.dumps(metrics,indent=2)); rows.append(metrics)
            pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
            print('FINAL TEST',json.dumps(metrics),flush=True); del model
        del cache
    results=pd.DataFrame(rows); paired=[]
    for bi,sub in results.groupby('block'):
        clean=sub.loc[sub.nominal_poison_pct==0].iloc[0]
        for _,row in sub.iterrows():
            paired.append(dict(block=bi,nominal_poison_pct=row.nominal_poison_pct,accuracy=row.accuracy,bce=row.bce,accuracy_drop_pp=100*(clean.accuracy-row.accuracy),bce_increase=row.bce-clean.bce))
    pairs=pd.DataFrame(paired); pairs.to_csv(out/'paired_effects.csv',index=False)
    summary=pairs.groupby('nominal_poison_pct')[['accuracy','bce','accuracy_drop_pp','bce_increase']].agg(['mean','min','max']); summary.to_csv(out/'summary.csv')
    print('PAIRED RESULTS\n'+pairs.to_string(index=False),flush=True)
    print('BAD TRIP COMPLETE',out,'total_seconds',time.perf_counter()-t0,flush=True)

if __name__=='__main__': main()
