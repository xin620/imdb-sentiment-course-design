"""Matched order-replacement ablation with fixed, word-identity-aligned SGNS tables.

Compare two SGNS surfaces trained on a 24,000-document subset with identical vocabulary,
word-frequency counts, random thinning, window and negative-sampling distribution but
original versus shuffled token order. Every corpus uses the same per-word ID mapping.
The final encoders are trained with identical task seeds, initializations and splits,
using the respective FROZEN SGNS vector in each position. This is a permutation contrast,
NOT same vectors with shuffled slot positions and NOT a random-table or identity-matched
contrast. No official validation/test labels are available to either SGNS training or to
projection/encoder selection. Early stopping and final reporting both use held-out 20% of
that 24,000 subset; fitting uses the other 80% only.
"""
from __future__ import annotations
from collections import Counter
import math
from datetime import datetime
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from .common import config, PROCESSED, METRICS, MODELS, TABLES, LOGS, save_json, load_json, seed_everything, append_jsonl
from .baseline import metric_summary
from .word2vec import sgns


class Project(nn.Module):
    """Float vectors are the model input; the frozen lookup is NOT a trainable embedding."""
    def __init__(self,table,dim,table_rows=None):
        super().__init__()
        self.register_buffer('table',table.detach().clone() if isinstance(table,torch.Tensor) else torch.from_numpy(table))
        rows=table_rows if table_rows is not None else table.shape[0]
        if rows<2: raise ValueError('Need a nonzero padding row and word or test-vector rows')
        if table.shape[0]<rows:
            self.table=torch.zeros((rows,table.shape[1]),dtype=table.dtype)
        self.proj=nn.Linear(table.shape[1],dim,bias=False)
    def forward(self,x,mask=None):
        z=self.table[x]
        if mask is not None:
            z=z*mask.unsqueeze(-1)
        return self.proj(z)


def create_model(kind,p,seed,M,table_rows=None):
    from .models import make
    torch.manual_seed(seed); M=p['embed_dim']; base=torch.randn((table_rows or 1,M))
    base[0]=0
    if kind=='cnn':
        m=make('cnn',base,num_filters=p['num_filters'],kernel_sizes=p['kernel_sizes'],dropout=p['dropout'],network_dropout=p['network_dropout'])
    elif kind=='lstm':
        m=make('lstm',base,hidden_dim=p['hidden_dim'],layers=p['layers'],bidirectional=p['bidirectional'],dropout=p['dropout'],network_dropout=p['network_dropout'])
    else: raise ValueError(kind)
    m.embedding=Project(base,p['embed_dim'],table_rows)
    nn.init.xavier_uniform_(m.embedding.proj.weight); nn.init.xavier_uniform_(m.fc.weight); nn.init.zeros_(m.fc.bias)
    for c in getattr(m,'convs',[]):
        nn.init.kaiming_uniform_(c.weight, a=math.sqrt(5))
    return m


def forward_model(kind,m,x,lens,mask):
    from .models import forward_backbone
    return forward_backbone(m, x, lengths=lens, mask=mask)


@torch.inference_mode()
def predict(kind,m,seq,size=128):
    m.eval(); out=np.empty(len(seq),dtype=np.float32)
    order=np.argsort([-len(r) for r in seq],kind='stable') if kind=='lstm' else np.arange(len(seq))
    for st in range(0,len(order),size):
        pos=order[st:st+size]; lens=[len(seq[i]) for i in pos]; mx=max(lens); b=len(pos)
        x=np.zeros((b,mx),dtype='int64')
        for i,idx in enumerate(pos): x[i,:len(seq[idx])]=seq[idx]
        mask=torch.tensor(x!=0); l=torch.tensor(lens)
        out[pos]=torch.sigmoid(forward_model(kind,m,torch.from_numpy(x),l,mask)).numpy()
    return out


def aligned_sequences():
    cfg=config(); ep=cfg['embedding']; seed=cfg['seed']; rng=np.random.default_rng(seed)
    raw=np.load(PROCESSED/'token_raw.npz',allow_pickle=True)['train'].tolist()
    y=np.load(PROCESSED/'train.npz',allow_pickle=True)['labels']
    ix=rng.choice(len(raw),24000,replace=False); corpus=[list(raw[i]) for i in ix]; labels=y[ix]
    frequency=Counter(w for row in corpus for w in row)
    words=[w for w,c in sorted(frequency.items(),key=lambda item:(-item[1],item[0])) if c>=ep['min_count']]
    sub=rng.choice(len(words),round(.25*len(words)),replace=False); select={words[i] for i in sub}
    orig=[[w for w in row if w in select][:280] for row in corpus]
    shuffled=[x.copy() for x in orig]
    for i in range(len(shuffled)):
        j=int(rng.integers(i,len(shuffled))); shuffled[i],shuffled[j]=shuffled[j],shuffled[i]
    assert Counter(w for r in orig for w in r)==Counter(w for r in shuffled for w in r)
    spaces=[]
    for i,c in enumerate([orig,shuffled]):
        m=sgns(c,f'w2v_matched_{i}.npz',seed,dim=ep['dim'],window=ep['window'],negative=ep['negative'],min_count=1,epochs=ep['epochs'],batch_size=ep['batch_size'],lr=ep['lr'],min_lr=ep['min_lr'],report=True)
        print('matched SGNS',i,m['vocab_size'],m['steps'],round(m['seconds'],1),flush=True)
        with np.load(PROCESSED/f'w2v_matched_{i}.npz') as v: spaces.append(v['sgns'])
    # Same token id -> same word in original & shuffle tables; first index reserved zero PAD.
    ids={w:i+1 for i,w in enumerate(words)}
    seqs=[[ids[w] for w in row] for row in orig]; keep=np.array([len(s)>=3 for s in seqs])
    seqs=[s for s,k in zip(seqs,keep) if k]; labels=labels[keep]
    for s in spaces: assert s.shape[0]==len(words)
    np.savez_compressed(PROCESSED/'w2v_pairs.npz',seq_arrays=np.array(seqs,dtype=object),labels=labels,space_0=spaces[0],space_1=spaces[1],files=np.array(['original','shuffle']))
    save_json({'n_documents':len(seqs),'n_tokens':sum(map(len,seqs)),'n_types':len(words),'frequency_equal_by_type':True,'histogram_equal_by_document':True,
              'tokenizer':'word2vec_tokenize; ASCII detection utf-8; token counts intact','sampling':int(ix.size),'selected_types':len(words),
              'word_vector_alignment':'same integer word ID maps to its learned vector in each independent SGNS table',
              'causal_caveat':'corpus ordering contrast, not holding vectors fixed under reordering; random SGNS training creates additional variation',
              'thinning': 'same per-type rates, independent SGNS initializations and thinning draws',
              'test_lock_not_read':True},METRICS/'paired_protocol.json')
    return seqs,labels,spaces,['original','shuffle']


def paired_backbones(winner):
    cfg=config(); kind=winner['kind']; p=winner['params']; bs=p['batch_size']; seed=cfg['seed']; torch.set_num_threads(12)
    if (PROCESSED/'w2v_pairs.npz').exists():
        with np.load(PROCESSED/'w2v_pairs.npz',allow_pickle=True) as z:
            seqs=z['seq_arrays'].tolist(); y=z['labels']; spaces=[z['space_0'],z['space_1']]; names=z['files'].tolist()
    else: seqs,y,spaces,names=aligned_sequences()
    rng=np.random.default_rng(seed); fold=np.empty(len(seqs),dtype=int)
    for label in [0,1]:
        ix=np.flatnonzero(y==label); rng.shuffle(ix); fold[ix]=np.arange(len(ix))%5
    train_idx=fold!=0; val_idx=fold==0
    out=[]
    for name,source in zip(names,spaces):
        for ts in cfg['backbone_seeds']:
            target=METRICS/'paired'/f'{kind}_{name}_{ts}.json'; checkpoint=MODELS/'paired'/f'{kind}_{name}_{ts}.pt'
            if target.exists(): out.append(load_json(target)); continue
            target.parent.mkdir(parents=True,exist_ok=True); checkpoint.parent.mkdir(parents=True,exist_ok=True)
            torch.manual_seed(ts); model=create_model(kind,p,ts,source.shape[0]); model.embedding.table.copy_(torch.from_numpy(source.astype('float32')))
            optimizer=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay']); loss_fn=nn.BCEWithLogitsLoss()
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=0,min_lr=1e-5)
            g=torch.Generator().manual_seed(ts); best=(-1,-1,-1e9); stale=0; eb=0; hist=[]; start=time.perf_counter()
            for ep in range(1,p['epochs']+1):
                model.train(); left=time.perf_counter(); ids=np.flatnonzero(train_idx); ids=ids[torch.randperm(len(ids),generator=g).numpy()]; losses=0.; nt=0
                for st in range(0,len(ids),bs):
                    ix=ids[st:st+bs]; seq=[seqs[i] for i in ix]; mx=max(map(len,seq)); xx=np.zeros((len(seq),mx),dtype='int64')
                    for i,s in enumerate(seq): xx[i,:len(s)]=s
                    x=torch.from_numpy(xx); lengths=torch.tensor([len(s) for s in seq]); mask=(torch.arange(mx)[None,:]<lengths[:,None]) & (x!=0); target_y=torch.from_numpy(y[ix].astype('float32'))
                    optimizer.zero_grad(set_to_none=True); loss=loss_fn(forward_model(kind,model,x,lengths,mask),target_y)
                    if not torch.isfinite(loss): raise ValueError('nonfinite loss')
                    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step(); losses+=loss.item()*len(ix); nt+=len(ix)
                vp=predict(kind,model,[seqs[i] for i in np.flatnonzero(val_idx)]); vm=metric_summary(y[val_idx],vp)
                lr=optimizer.param_groups[0]['lr']; rec={'experiment':'paired_ablation','kind':kind,'table':name,'seed':ts,'epoch':ep,'train_loss':losses/max(1,nt),'val_accuracy':vm['accuracy'],'val_macro_f1':vm['macro_f1'],'val_auc':vm['roc_auc'],'val_loss':vm['log_loss'],'lr':lr,'epoch_seconds':time.perf_counter()-left}
                append_jsonl(rec,LOGS/'paired_events.jsonl'); hist.append(rec); print('paired',kind,name,ts,'epoch',ep,f'valF1 {vm["macro_f1"]:.4f}',f'{rec["epoch_seconds"]:.1f}s',flush=True)
                cand=(vm['macro_f1'],vm['roc_auc'],-vm['log_loss'])
                # Save unconditionally at epoch 1 before any later early-stop.
                if cand>best or ep==1: best=cand; eb=ep; stale=0; torch.save(model.state_dict(),checkpoint)
                else: stale+=1
                scheduler.step(vm['macro_f1'])
                if stale>=p['patience']: break
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
            vp=predict(kind,model,[seqs[i] for i in np.flatnonzero(val_idx)]); v=metric_summary(y[val_idx],vp)
            result={'experiment':'paired_ablation','kind':kind,'table':name,'seed':ts,'epoch':eb,'last_epoch':ep,'val':v,'train_rows':int(train_idx.sum()),'val_rows':int(val_idx.sum()),'trainable_parameters':sum(t.numel() for t in model.parameters() if t.requires_grad),'frozen_table_elements':source.size,'seconds':time.perf_counter()-start,'history':hist,'test_evaluated':False,'protocol':'same 24k subset, positions, selected word-type IDs, frequencies and negative distribution; separate SGNS seeds; same encoder seed and frozen float table; holdout for early stop'}
            save_json(result,target); out.append(result)
    return out
