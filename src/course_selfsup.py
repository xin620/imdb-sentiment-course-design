"""Fit SGNS on the same 22,500 training documents, never test or validation."""
from __future__ import annotations
import sys
import time
from collections import Counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .course_study import V3, PROCESSED, load_json, save_json, words


def train(epochs=2, negative=5, batch_docs=32, dim=100, seed=2026):
    meta = words()
    ids = {w:i for i,w in enumerate(meta['words'])}
    src = load_json(V3.parent / 'v2' / 'train_words.json')
    docs = [[w for w in row][:280] for group in src.values() for row in group]
    assert all(w < len(ids) for row in docs for w in row)
    counts = np.array([0,0] + meta['fit_counts'][2:], dtype=np.float64)
    p = counts**.75; p /= p.sum()
    torch.set_num_threads(4); torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    W = nn.Embedding(len(ids), dim, sparse=True); C = nn.Embedding(len(ids), dim, sparse=True)
    nn.init.normal_(W.weight, mean=0, std=.1/np.sqrt(dim)); nn.init.zeros_(C.weight)
    opt = torch.optim.SparseAdam([W.weight, C.weight], lr=.003)
    begin=time.perf_counter(); sched=torch.optim.lr_scheduler.LambdaLR(opt, lambda j: max(.1, 1-j/max(1,epochs*len(docs)//batch_docs)))
    steps=0; hist=[]; used_tokens=0
    for epoch in range(epochs):
        losses=[]
        for start in range(0, len(docs), batch_docs):
            group=[[0] + row + [0] for row in docs[start:start+batch_docs]]
            # Keep document boundaries: pad=0 is excluded from both centre and context sampling.
            l=torch.tensor([len(r) for r in group]); width=max(l.tolist())
            x=torch.zeros((len(l),width),dtype=torch.int64)
            for j,row in enumerate(group): x[j,:len(row)]=torch.tensor(row)
            span=(torch.arange(width)[None,:]<l[:,None]).long()
            center=torch.randint(0,width,(len(l),),generator=rng)
            delta=torch.randint(-5,6,(len(l),),generator=rng)
            ctx=(center+delta).clamp(0,width-1)
            a=x[torch.arange(len(l)),center]; b=x[torch.arange(len(l)),ctx]
            ok=delta.ne(0) & a.ne(0) & b.ne(1) & b.ne(0)
            # Keep UNK as an eligible context word, but not PAD. Same fit-term p has UNK weight zero.
            a,b=a[ok],b[ok]; total=a.numel()
            if not total: continue
            n=torch.multinomial(torch.from_numpy(p), total*negative, replacement=True, generator=rng).reshape(total,negative)
            pos=(W(a)*C(b)).sum(-1); neg=(W(a).unsqueeze(1)*C(n)).sum(-1)
            loss=(F.softplus(-pos)+F.softplus(neg).sum(-1)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item()); steps+=1; used_tokens+=total
        hist.append(dict(epoch=epoch+1, mean_loss=float(np.mean(losses)), steps=steps, elapsed_seconds=round(time.perf_counter()-begin,2)))
        print('SELFSUP',epochs,negative,dim,hist[-1],flush=True)
    mat=np.zeros((30000,100),dtype=np.float32); mat[0]=0; mat[1]=0
    with torch.no_grad():
        mat[2:]=W.weight[2:].detach().cpu().numpy()
    assert np.isfinite(mat).all() and np.any(mat[2:],axis=1).mean()>.95
    path=V3/f'sgns_d5_k100_k{negative}.npz'
    np.savez_compressed(path,sgns=mat,words=meta['words'])
    save_json(path.with_suffix('.json'),dict(kind='SGNS input vectors W',epochs=epochs,negative=negative,dimensions=dim,window=5,
             sampled_batches_held=(0,),truncated_tokens=280,fit_docs=len(docs),steps=steps,seed=seed,negative_weights='train-only frequencies after removing PAD/UNK, normalized^0.75',optimizer='SparseAdam lr=0.003 decay to 0.0003',
             loss='softplus(-center dot context)+sum softplus(center dot sampled negative)',context_count=negative,positive_pairs=used_tokens,
             elapsed_seconds=round(time.perf_counter()-begin,2),history=hist,train_partition='22500 train only; no validation/test text'))
    return path


if __name__=='__main__':
    # Small dimension sweep, paired under a fixed negative sampling distribution; every entry is train-only.
    train(epochs=int(sys.argv[1]) if len(sys.argv)>1 else 2, negative=int(sys.argv[2]) if len(sys.argv)>2 else 5)
