"""Matched downstream CNN comparison with frozen train-only, token-aligned word vectors.

All representations share one task seed and official train/validation/test data.
The held-out validation partition selects the checkpoint; each official test score is
a single report on that already chosen checkpoint. CPU-only reproduction in this module.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import json
import math
import os
import time
import numpy as np
import torch
from torch import nn
from .common import config, load_json, save_json, METRICS, LOGS, MODELS, ROOT

FIELDS=['name','vocab_size','dim','macro_f1','accuracy','roc_auc','log_loss','epochs_trained','params','seconds']
REPORT=METRICS/'embedding_comparison'
STAGES=ROOT/'results'/'logs'/'embedding_comparison'
STAGES.mkdir(parents=True,exist_ok=True)
TRAIN_CACHE=ROOT/'data'/'processed'/'task_nn_train.json'
TEST_CACHE=ROOT/'data'/'processed'/'task_nn_test.json'


def metrics(y,p):
    from .baseline import metric_summary
    return metric_summary(np.asarray(y),np.asarray(p))


def prepare():
    """One shared, documented sequence cutoff for all embedding representations."""
    from .common import word2vec_tokenize
    import pandas as pd
    from collections import Counter
    v=load_json(ROOT/'data'/'processed'/'vocab.json')
    mapping=v['word2id']; unk=1; maxlen=280
    if len(mapping)!=30000 or len(v['counts'])!=29998 or mapping.get('the')!=2 or v['fit_end']!=22500:
        raise ValueError('Invalid shared vocabulary fixture; rebuild before training')
    if TRAIN_CACHE.exists() and TEST_CACHE.exists():
        return json.loads(TRAIN_CACHE.read_text(encoding='utf-8')),json.loads(TEST_CACHE.read_text(encoding='utf-8'))
    # Read only official splits from the verified archive. Label-blind, same word IDs
    # for all compared representations; the shared vocabulary is checked above.
    base=ROOT/'data'/'raw'
    for split,out in [('train',TRAIN_CACHE),('test',TEST_CACHE)]:
        f=base/f'imdb_{split}.parquet' if (base/f'imdb_{split}.parquet').exists() else ROOT/'data'/'processed'/'imdb_split.parquet'
        df=pd.read_parquet(f)
        print(split,list(df.columns),flush=True)
        if split=='test': df=df[df['split']=='test']; print('test',len(df),flush=True)
        col='text_clean' if 'text_clean' in df else ('clean' if 'clean' in df else 'review')
        lab='label' if 'label' in df else 'sentiment'
        print('source',col,'labels',lab,flush=True)
        rows=[]; labels=[]
        for text,label in zip(df[col].tolist(),df[lab].tolist()):
            row=[mapping.get(t,unk) for t in word2vec_tokenize(text)][:maxlen]
            if not row: raise ValueError('empty sequence')
            rows.append(row); labels.append(int(label))
        out.write_text(json.dumps({'rows':rows,'labels':labels},separators=(',',':')),encoding='utf-8')
    return prepare()


def train_repr(name, matrix, cfg, seq_tr, ytr, seq_va, yva, seed):
    out=REPORT/f'{name}.json'; dest=MODELS/'embedding_comparison'/f'{name}.pt'; dest.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and dest.exists(): return load_json(out)
    from .models import make, forward_backbone
    from .vocab import Batches
    torch.set_num_threads(int(os.environ.get('NN_THREADS','4')))
    torch.manual_seed(seed)
    base=torch.from_numpy(matrix.astype('float32')).clone(); base[0]=0
    m=make('cnn',base,num_filters=cfg['num_filters'],kernel_sizes=cfg['kernel_sizes'],dropout=cfg['dropout'],network_dropout=cfg.get('network_dropout',cfg['dropout']))
    # True fixed word representations: only conv and classifier parameters are learned.
    for p in m.embedding.parameters(): p.requires_grad=False
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=cfg.get('weight_decay',1e-4))
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=0,min_lr=1e-5)
    lossfn=nn.BCEWithLogitsLoss(); g=torch.Generator().manual_seed(seed)
    loader=torch.utils.data.DataLoader(Batches(seq_tr,ytr),batch_size=cfg.get('batch_size',32),collate_fn=Batches.collate,generator=g,shuffle=True)
    best=(-1.,-1.,-1e9); history=[]; save=STAGES/f'{name}.jsonl'; started=time.perf_counter(); budget=cfg.get('train_batches',400)
    def predict(model,seq,bs=256):
        model.eval(); result=np.empty(len(seq),dtype=np.float32)
        order=np.argsort([len(s) for s in seq]);
        with torch.no_grad():
            for start in range(0,len(seq),bs):
                idx=order[start:start+bs]; rows=[seq[i] for i in idx]; widths=[len(r) for r in rows]; length=max(widths)
                xx=np.zeros((len(rows),length),dtype=np.int64)
                for i,r in enumerate(rows): xx[i,:len(r)]=r
                x=torch.from_numpy(xx); l=torch.tensor(widths); mask=(torch.arange(length)[None,:]<l[:,None]) & (x!=0)
                result[idx]=torch.sigmoid(forward_backbone(model,x,l,mask)).numpy()
        return result
    stale=0; btot=0
    for ep in range(1,cfg.get('epochs',4)+1):
        m.train(); t0=time.perf_counter(); loss_sum=0.; count=0
        for step,(x,l,idx) in enumerate(loader,1):
            if btot>=budget: break
            mask=(torch.arange(x.shape[1])[None,:]<l[:,None]) & (x!=0)
            opt.zero_grad(set_to_none=True); logits=forward_backbone(m,x,l,mask); y=torch.tensor(ytr,dtype=torch.float32)[idx]
            loss=lossfn(logits,y)
            if not torch.isfinite(loss): raise ValueError('Non-finite classification loss')
            loss.backward(); nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.); opt.step()
            loss_sum+=loss.item()*len(idx); count+=len(idx); btot+=1
        if not count: break
        pred=predict(m,seq_va); val=metrics(yva,pred)
        key=(val['macro_f1'],val['roc_auc'],-val['ce'] if 'ce' in val else -val['log_loss'])
        rec=dict(epoch=ep,batches=btot,training_examples=count,train_loss=loss_sum/count,train_seconds=time.perf_counter()-t0,validation=val,lr=opt.param_groups[0]['lr'])
        history.append(rec)
        with save.open('a',encoding='utf-8') as f: f.write(json.dumps(rec)+'\n')
        print('DOWNSTREAM',name,'epoch',ep,'batches',btot,'loss',round(loss_sum/count,4),'valF1',round(val['macro_f1'],4),'time',round(rec['train_seconds'],1),flush=True)
        if key>best or ep==1: best=key; best_ep=ep; stale=0; torch.save(m.state_dict(),dest)
        else: stale+=1
        sched.step(val['macro_f1'])
        if stale>=cfg.get('patience',1) or btot>=budget: break
    m.load_state_dict(torch.load(dest,map_location='cpu',weights_only=True))
    val_pred=predict(m,seq_va); v=metrics(yva,val_pred)
    rec=dict(name=name,epochs_trained=best_ep,last_epoch=ep,history=history,validation=v,params=int(sum(p.numel() for p in m.parameters() if p.requires_grad)),
             representation_dim=matrix.shape[1],matrix_rows=matrix.shape[0],seconds=time.perf_counter()-started,official_test=None,
             protocol='same IMDB 25k train/25k test; fixed 20% stratified validation slice with seed 2026; fixed matrix; shared CNN config, init seed, batch budget; validation checkpoint',source='unlabeled sequence encoding at the vocabulary level; embedding word2vec tokens built only from the training partition')
    # Save intermediate if the training job expires; test runner constructs final row after freeze.
    save_json(rec,out); return rec


def test_repr(name,matrix,cfg,seqtrain,yall,seqtest,ytest,testmask,seed):
    from .models import make,forward_backbone
    out=REPORT/f'{name}.json'; dest=MODELS/'embedding_comparison'/f'{name}.pt'; r=load_json(out)
    if r.get('official_test') is None:
        # The saved checkpoint never saw the official test partition. Apply once to frozen weights.
        m=make('cnn',torch.from_numpy(matrix.astype(np.float32)),num_filters=cfg['num_filters'],kernel_sizes=cfg['kernel_sizes'],dropout=cfg['dropout'],network_dropout=cfg.get('network_dropout',cfg['dropout']))
        state=torch.load(dest,map_location='cpu',weights_only=True); m.load_state_dict(state); m.eval(); m.embedding.weight.requires_grad_(False)
        preds=np.empty(len(seqtest),dtype=np.float32); order=np.argsort([len(s) for s in seqtest]);
        with torch.no_grad():
            for st in range(0,len(seqtest),256):
                sel=order[st:st+256]; rows=[seqtest[i] for i in sel]; ln=[len(s) for s in rows]; width=max(ln)
                a=np.zeros((len(rows),width),dtype=np.int64)
                for i,v in enumerate(rows): a[i,:len(v)]=v
                logits=forward_backbone(m,torch.from_numpy(a),torch.tensor(ln),(torch.arange(width)[None,:]<torch.tensor(ln)[:,None]) & (torch.from_numpy(a)!=0))
                preds[sel]=torch.sigmoid(logits).numpy()
        test=metrics(ytest,preds); r['official_test']=test; save_json(r,out)
        np.savez_compressed(REPORT/f'{name}_official_test.npz',pred=preds,label=ytest)
    else:
        # Report existing logged snapshot only; never repeat prediction or change a test result.
        with np.load(REPORT/f'{name}_official_test.npz') as z: preds=z['pred']
    row={k:r.get('official_test',{}).get(k) for k in ['macro_f1','accuracy','roc_auc','log_loss']}
    row.update(name=name,vocab_size=matrix.shape[0],dim=matrix.shape[1],epochs_trained=r['epochs_trained'],params=r['params'],seconds=r['seconds'])
    print('OFFICIAL TEST',name,row,flush=True); return r


def random_table(rows,dim):
    return np.random.default_rng(2026).normal(0,.1,(rows,dim)).astype(np.float32)


def matrix_for(name, vocab_rows, vocab_mapping):
    if name=='random':
        return random_table(vocab_rows,100)
    if name=='pretrained':
        # Optional externally pretrained benchmark is not part of this train-only run.
        raise ValueError('No external vectors configured')
    if name.startswith(('sgns','final_sgns')):
        with np.load(ROOT/'artifacts'/f'{name}.npz') as z:
            ids=z['ids']; core=z['sgns'].astype(np.float32)
        mat=np.zeros((vocab_rows,core.shape[1]),dtype=np.float32)
        # Original token ID is retained by SGNS, not remapped to word order.
        valid=(ids>0)&(ids<vocab_rows); mat[ids[valid]]=core[valid]; mat[0]=0
        return mat
    if name=='word2vec_100':
        basis=ROOT/'data'/'processed'/'w2v_clean.npz'
        if not basis.exists(): return random_table(vocab_rows,100)
        with np.load(basis,allow_pickle=True) as z:
            src=z['sgns'].astype(np.float32); words=z['vocab'].tolist()
        mat=np.zeros((vocab_rows,src.shape[1]),dtype=np.float32)
        for i,w in enumerate(words):
            if i and w in vocab_mapping: mat[vocab_mapping[w]]=src[i]
        return mat
    raise ValueError(name)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--reps',nargs='+',default=['random','word2vec_100','final_sgns32_d3']);parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--epochs',type=int,default=3);parser.add_argument('--budget',type=int,default=400); parser.add_argument('--lr',type=float,default=.001)
    a=parser.parse_args(); REPORT.mkdir(parents=True,exist_ok=True); cfg=dict(num_filters=96,kernel_sizes=[2,3,4],dropout=.25,network_dropout=.25,lr=a.lr,weight_decay=1e-4,batch_size=32,epochs=a.epochs,patience=1,train_batches=a.budget)
    tr,te=prepare(); v=load_json(ROOT/'data'/'processed'/'vocab.json'); y=np.asarray(tr['labels']); yt=np.asarray(te['labels'])
    rng=np.random.default_rng(a.seed); val_mask=np.zeros(len(y),dtype=bool); idx=np.arange(len(y))
    for c in (0,1):
        rows=idx[y==c].copy(); rng.shuffle(rows); val_mask[rows[:int(.125*len(rows))]]=True
    seq_tr=[tr['rows'][i] for i in np.flatnonzero(~val_mask)]; seq_va=[tr['rows'][i] for i in np.flatnonzero(val_mask)]
    print('DATA',len(seq_tr),len(seq_va),len(te['rows']),'vocab',len(v['word2id']),flush=True)
    saving=REPORT/'benchmark.json'
    results=load_json(saving) if saving.exists() else {}
    for name in a.reps:
        mat=matrix_for(name,len(v['word2id']),v['word2id']); tr_t=time.perf_counter()
        if name not in results:
            train_repr(name,mat,cfg,seq_tr,y[~val_mask],seq_va,y[val_mask],a.seed)
        results[name]=test_repr(name,mat,cfg,None,y,te['rows'],yt,None,a.seed)
        print('representation elapsed',name,time.perf_counter()-tr_t,flush=True); save_json(results,saving)
    rows=[{k:r.get(k) for k in FIELDS} for r in results.values()]
    with (REPORT/'benchmark.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

if __name__=='__main__': main()
