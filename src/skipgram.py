"""Skip-gram with negative sampling on the encoded IMDB training split only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
PROCESSED=ROOT/'data'/'processed'


def train(output: Path, seed: int, epochs: int, dim: int, window: int, negatives: int, steps: int=0, lr: float=.08, min_count: int=3):
    torch.set_num_threads(int(os.environ.get('SGNS_THREADS','1')))
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed)
    tr=np.load(PROCESSED/'encoded_train_fit.npz')
    raw=tr['values']; offs=tr['offsets']
    counts=np.bincount(raw)
    freq=counts.tolist()
    lengths=np.diff(offs)
    lengths=np.asarray(lengths,dtype=np.int32)
    longer=(lengths>window).tolist()
    kept_docs=int(np.count_nonzero(longer))
    print('SGNS setup',{'rows':kept_docs,'types':len(counts),'tokens':int(raw.size)},flush=True)
    bounds=offs.tolist()
    # Reads one validation-checked row; no Python nested array slicing.
    def read_row(index):
        a=int(bounds[index]); b=int(bounds[index+1]); return raw[a:b].tolist()
    rows=[i for i,j in enumerate(longer) if j]
    selection=torch.tensor([x for x,n in enumerate(freq) if n>=min_count],dtype=torch.int64)
    n=len(selection); assert n>=2 and len(rows)>=2
    weights=torch.tensor([freq[int(i)] for i in selection.tolist()],dtype=torch.float64).pow(.75)
    cdf=torch.cumsum(weights/weights.sum(),dim=0); cdf[-1]=1.
    head=torch.nn.Embedding(n,dim,sparse=True); ctx=torch.nn.Embedding(n,dim,sparse=True)
    torch.nn.init.normal_(head.weight,0.,.05); torch.nn.init.zeros_(ctx.weight)
    op=torch.optim.SparseAdam([head.weight,ctx.weight],lr=lr)
    batch_count=math.ceil(len(rows)*epochs/16)
    total=steps or max(64,64*math.ceil(batch_count/64))
    # Each outer epoch consumes exactly 64 gradient steps, capped at a total step budget.
    max_steps_per_epoch=math.ceil(total/64)
    print('SGNS schedule',{'target_steps':total,'epochs':max_steps_per_epoch},flush=True)
    history=[]; t0=time.perf_counter(); step=0; previous_loss=None; previous_time=t0
    while step<total:
        loss=0.; done=0
        for batch in range(min(64,total-step)):
            picked=torch.randint(0,len(rows),(1,),generator=g).item(); row=read_row(rows[picked])
            seq=torch.tensor([int(x) for x in row],dtype=torch.int64)
            # Valid positions: choose a word index and clamped positive-distance companion in same row.
            length=len(row); center=torch.randint(0,length,(16,),generator=g)
            delta=torch.randint(1,window+1,(16,),generator=g)
            sign=torch.randint(0,2,(16,),generator=g)*2-1
            link=(center+delta*sign).clamp(0,length-1)
            good=link!=center
            center=center[good]; link=link[good]
            if not len(center): continue
            a=seq[center]; b=seq[link]
            a_id=torch.searchsorted(selection,a).clamp(0,n-1); b_id=torch.searchsorted(selection,b).clamp(0,n-1)
            negative=torch.searchsorted(cdf,torch.rand((len(center),negatives),generator=g)).clamp(0,n-1)
            h=head(a_id); c=ctx(b_id); neg=ctx(negative)
            positive=(h*c).sum(dim=1).unsqueeze(1)
            negative_score=(h[:,None,:]*neg).sum(dim=2)
            # Directly optimise a finite pairwise ranking margin. The softplus margin
            # is stable and avoids auxiliary bias/embedding-norm drift from the raw score.
            value=(F.softplus(negative_score-positive+ .5)-F.softplus(negative_score-positive)).mean()
            if not torch.isfinite(value): raise ValueError('nonfinite word-pair loss')
            op.zero_grad(); value.backward(); op.step()
            loss+=value.item(); done+=1; step+=1
            if step%100==0:
                now=time.perf_counter(); print(f'SGNS step={step}/{total} loss={loss/done:.5f} step/sec={100/(now-previous_time):.2f}',flush=True); previous_time=now
        if not done: break
        rec={'epoch':len(history)+1,'mean_loss':loss/done,'steps':step,'seconds':time.perf_counter()-t0}
        history.append(rec)
        print(f'SGNS epoch={rec["epoch"]}/{max_steps_per_epoch} loss={rec["mean_loss"]:.5f} steps={step} seconds={rec["seconds"]:.1f}',flush=True)
        if step>=total: break
    matrix=head.weight.detach().numpy().astype(np.float32)
    norm=np.linalg.norm(matrix,axis=1,keepdims=True); matrix=(matrix/(norm+1e-12)).astype(np.float32)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output, sgns=matrix, ids=selection.numpy().astype(np.int64))
    meta=dict(seed=seed,steps=step,epochs=max_steps_per_epoch,history=history,dim=dim,window=window,negative=negatives,batch_positive_pairs=16,min_count=min_count,rows=len(rows),vocab=len(counts),trainable_rows=int((torch.tensor(freq)>=min_count).sum()),source='official training split only',seconds=time.perf_counter()-t0)
    output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--dim',type=int,default=32)
    p.add_argument('--window',type=int,default=2)
    p.add_argument('--negatives',type=int,default=3)
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--lr',type=float,default=.08)
    p.add_argument('--min-count',type=int,default=3)
    a=p.parse_args()
    print(train(a.output,a.seed,a.epochs,a.dim,a.window,a.negatives,a.steps,a.lr,a.min_count))
