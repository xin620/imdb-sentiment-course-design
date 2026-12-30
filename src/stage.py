"""Small, explicit training experiments. Uses the saved word IDs; no re-tokenization.
All validation/test selections are intentionally explicit. Run from the project root.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .common import ROOT, config, load_json, save_json, append_jsonl, seed_everything, LOGS, METRICS, TABLES, MODELS, PROCESSED
from .vocab import build, embedding_matrix, load, Batches
from .models import forward_backbone

THREADS=int(os.environ.get('NLP_THREADS','4'))

def manifest():
    return load_json(PROCESSED/'cache_manifest.json')

def construct(kind, params, matrix, seed):
    from .paired import create_model
    p=dict(params)
    torch.manual_seed(seed)
    m=create_model(kind,p,seed,matrix.shape[1],matrix.shape[0])
    m.embedding.table.copy_(matrix.float())
    m.embedding.proj.weight.data.copy_(torch.eye(matrix.shape[1])[:,:matrix.shape[1]])
    # Project must be identity to start from the actual learned vectors, not a random projection.
    # Identity is then trainable for W2V and optimizer updates only this task matrix.
    return m

def get_seqs(kind, split, max_len=280):
    from .vocab import cached_sequences
    x,y=cached_sequences(kind,split,max_len)
    return x,y

def infer(kind,model,seq,bs=128):
    model.eval(); values=np.empty(len(seq),dtype=np.float32)
    # Length sorting is purely for memory efficiency; predictions are put back in input order.
    inds=np.argsort([len(s) for s in seq],kind='stable')
    with torch.inference_mode():
        for start in range(0,len(seq),bs):
            selected=inds[start:start+bs]; lengths=[len(seq[i]) for i in selected]; mx=max(lengths)
            arr=np.zeros((len(selected),mx),dtype=np.int64)
            for k,i in enumerate(selected):arr[k,:len(seq[i])]=seq[i]
            x=torch.from_numpy(arr); l=torch.tensor(lengths); mask=(torch.arange(mx)[None,:]<l[:,None])&(x!=0)
            values[selected]=torch.sigmoid(forward_backbone(model,x,l,mask)).numpy().reshape(-1)
    return values

def metric(y,p):
    from .baseline import metric_summary
    return metric_summary(np.asarray(y),np.asarray(p))

def fit(kind, seq_tr, y_tr, seq_va, y_va, model, *, name, lr, epochs=4, patience=2, bs=32, wd=1e-4, seed=2026, max_batches=None, status='training'):
    from sklearn.metrics import accuracy_score,f1_score
    seed_everything(seed); out=METRICS/f'{kind}_{name}.json'; ckpt=MODELS/f'{kind}_{name}.pt'; ckpt.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and ckpt.exists(): return load_json(out)
    torch.set_num_threads(THREADS); model=model.to('cpu')
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=0,min_lr=1e-5)
    criterion=nn.BCEWithLogitsLoss(); generator=torch.Generator().manual_seed(seed)
    loader=torch.utils.data.DataLoader(Batches(seq_tr,y_tr),batch_size=bs,shuffle=True,collate_fn=Batches.collate,generator=generator)
    initial=sum(p.numel() for p in model.parameters() if p.requires_grad)
    best_key=(-1.,-1.,-1e9); history=[]; stale=0; started=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train(); t0=time.perf_counter(); total=0.; n=0; correct=0
        for step, (ids,l,idx) in enumerate(loader,1):
            if max_batches is not None and step>max_batches+1:break
            if max_batches is not None and step>max_batches:continue
            mask=(torch.arange(ids.shape[1])[None,:]<l[:,None])&(ids!=0)
            opt.zero_grad(set_to_none=True); logits=forward_backbone(model,ids,l,mask); labels=Batches(seq_tr,y_tr).labels[idx.numpy()]
            loss=criterion(logits,labels)
            if not torch.isfinite(loss):raise ValueError('non-finite loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
            with torch.no_grad():correct+=torch.sigmoid(logits).ge(.5).long().eq(labels.long()).sum().item()
            total+=loss.item()*len(ids); n+=len(ids)
        logits=torch.tensor(infer(kind,model,seq_va),dtype=torch.float32); val=metric(y_va,logits)
        current_lr=opt.param_groups[0]['lr']; timed=time.perf_counter()-t0
        record=dict(experiment=f'{kind}_{name}',epoch=ep,train_loss=total/n,train_accuracy=correct/n,val_f1=val['macro_f1'],val_accuracy=val['accuracy'],val_auc=val['roc_auc'],val_ce=criterion(logits,torch.tensor(np.asarray(y_va,dtype=np.float32))).item(),seconds=timed,lr=current_lr)
        history.append(record); append_jsonl(record,LOGS/'training'/'stage_events.jsonl')
        print(f'{kind}_{name} ep={ep} train={record["train_loss"]:.4f}/{record["train_accuracy"]:.4f} valF1={val["macro_f1"]:.4f} valAUC={val["roc_auc"]:.4f} sec={timed:.1f} lr={current_lr:g}',flush=True)
        key=(val['macro_f1'],val['roc_auc'],-val['ce'])
        if key>best_key or ep==1:
            if key>best_key:best_key=key
            stale=0; save_json({'kind':kind,'name':name,'epoch':ep,'val':val,'params':getattr(model,'train_args',{}),'initial_trainable':initial,'history':history,'status':status},out)
            torch.save(model.state_dict(),ckpt)
        else: stale+=1
        if max_batches is None:sch.step(val['macro_f1'])
        if max_batches is None and ep>=2 and stale>=patience:break
    return load_json(out)

def load_for_test(kind,name,model,cache_test):
    from sklearn.metrics import confusion_matrix
    x,y=cache_test
    p=infer(kind,model,x); m=metric(y,p)
    out=METRICS/f'{kind}_{name}.json'; record=load_json(out)
    record.update(test=m,test_evaluated=True,test_rows=len(y),total_seconds=record.get('total_seconds',0)+0,selection='validation before test',status='complete')
    frame=__import__('pandas').DataFrame({'y_true':y,'y_pred':p>=.5,'score_positive':p}); frame.to_csv(TABLES/f'{kind}_{name}_test_predictions.csv',index=False)
    save_json(record,out); print('TEST',kind,name,m,flush=True); return record

def train_w2v_current():
    """Use the cached tokenized words; natural text tokens only, fixed fitting mask."""
    from collections import Counter
    e=config()['embedding']; p=PROCESSED/'w2v_task_fit_v2.npz'
    torch.set_num_threads(THREADS)
    with np.load(PROCESSED/'token_offsets.npz') as source:
        offs=source['offsets']; words=source['vocab'].tolist(); in_fit=source['is_train']
    # Store the same label-blind, fixed cutoff streams using contiguous NumPy memory.
    # The SGNS implementation uses unigram^0.75 negative sampling and 100-D vectors.
    vocabulary = ['<start>', *words]
    mapping = np.asarray([0, *range(1, len(words)+1)], dtype=np.int32)
    streams = [(i, mapping[offs[i]:offs[i+1]][:280]) for i in np.flatnonzero(in_fit)]
    corpus_count = sum(len(row)>1 for _,row in streams)
    if p.exists():
        with np.load(p,allow_pickle=True) as loaded: out=loaded['sgns']; vet=loaded['vocab'].tolist()
        globals()['_vocabulary']=vet
        return out
    print('corpus ready', 'documents',corpus_count,'tokens',sum(len(r) for _,r in streams), flush=True)
    DIM=e['dim']; window=e['window']; K=e['negative']; epochs=1; bs=e['batch_size']; lr=e['lr']; mindlr=e['min_lr']; seed=config()['seed'];
    # Dense torch embedding with sparse autograd is inappropriate for 50k x 100 vocabulary. Word tokens in each batch are selected before the lookup; unique state rows are updated via index_add.
    # Compare complete-batch sampled negatives, no padding/sentinel rows, same negative frequency table for all positions.
    counts=Counter(int(w)-1 for _,row in streams for w in row); vocab=list(range(len(words))); N=len(words)
    freq=np.asarray([counts[w] for w in vocab],dtype=np.float64); probs=(freq**.75); probs/=probs.sum(); cdf=probs.cumsum(); ids=[[int(w)-1 for w in row] for _,row in streams]
    g=torch.Generator().manual_seed(seed); torch.manual_seed(seed); rng=np.random.default_rng(seed)
    W=(torch.randn((N,DIM),generator=g)*0.05).to(torch.float32); C=torch.zeros((N,DIM));
    mW=torch.zeros_like(W); vW=torch.zeros_like(W); mC=torch.zeros_like(C); vC=torch.zeros_like(C)
    pairs=[]
    for row in ids:
        for pos in range(1,len(row)-1):
            for ofs in range(max(0,pos-window),min(len(row),pos+window+1)):
                if pos!=ofs:pairs.append((row[pos],row[ofs]))
    order=np.arange(len(pairs)); start=time.perf_counter(); steps=math.ceil(len(order)/bs)*epochs; step=0; hist=[]
    print('pairs ready', len(pairs),'steps',steps,'N',N, flush=True)
    for ep in range(epochs):
        rng.shuffle(order); loss_ep=[]; epstart=time.perf_counter()
        for offset in range(0,len(order),bs):
            ii=order[offset:offset+bs]; cf=np.asarray([pairs[j][0] for j in ii]); ctx=np.asarray([pairs[j][1] for j in ii]); n=len(ii)
            a=torch.from_numpy(cf.astype('int64')); cpos=torch.from_numpy(ctx.astype('int64')); neg=torch.from_numpy(np.searchsorted(cdf,rng.random((n,K))).clip(max=N-1).astype('int64'))
            if offset==0:
                print('bounds',a.min().item(),a.max().item(),cpos.min().item(),cpos.max().item(),neg.min().item(),neg.max().item(),flush=True)
            w=W[a].detach().requires_grad_(True); c=C[cpos].detach().requires_grad_(True); ns=C[neg].detach().requires_grad_(True)
            positive=(w*c).sum(1,keepdim=True); negative=(w[:,None,:]*ns).sum(2); logits=torch.cat([positive,negative],1)
            l=-nn.functional.logsigmoid(logits[:,0]).mean()-nn.functional.logsigmoid(-negative).sum(1).mean(); dw,dc,dn=torch.autograd.grad(l,(w,c,ns)); step+=1
            scale=max(1.,torch.sqrt(dw.square().sum()+dc.square().sum()+dn.square().sum()).item()/5.); dw=dw/scale; dc=dc/scale; dn=dn/scale
            rate=mindlr/lr+(1-mindlr/lr)*max(0.,1-step/steps)
            lrt=lr*rate*math.sqrt(1-.999**step)/(1-.9**step)
            with torch.no_grad():
                mW[a]=.9*mW[a]+.1*dw; vW[a]=.999*vW[a]+.001*dw.square(); W.index_add_(0,a,-lrt*mW[a]/(vW[a].sqrt()+1e-8))
                mC[cpos]=.9*mC[cpos]+.1*dc; vC[cpos]=.999*vC[cpos]+.001*dc.square(); C.index_add_(0,cpos,-lrt*mC[cpos]/(vC[cpos].sqrt()+1e-8))
                ng=neg.reshape(-1); dnd=dn.reshape(-1,DIM); mC[ng]=.9*mC[ng]+.1*dnd; vC[ng]=.999*vC[ng]+.001*dnd.square(); C.index_add_(0,ng,-lrt*mC[ng]/(vC[ng].sqrt()+1e-8))
            loss_ep.append(l.item())
            if step%25==0:
                print('SGNS step',step, 'loss',float(np.mean(loss_ep[-25:])), 'seconds',round(time.perf_counter()-epstart,2),flush=True)
        rec=dict(epoch=ep+1,loss=float(np.mean(loss_ep)),seconds=time.perf_counter()-epstart); hist.append(rec); print('W2V',rec,flush=True); append_jsonl(rec,LOGS/'w2v_manual_events.jsonl')
    arr=W.numpy(); temp=p.with_suffix('.writing.npz'); np.savez(temp,sgns=arr,vocab=np.array(words,dtype='<U'+str(max(map(len,words)))),counts=freq.astype(np.int32)); temp.replace(p)
    meta=dict(rows=corpus_count,vocab_size=len(words),pairs=len(pairs),dim=DIM,window=window,negative=K,epochs=epochs,batch_size=bs,lr=lr,min_lr=mindlr,seed=seed,unit='ASCII lowercase alphanumeric tokens from official training rows only',seconds=time.perf_counter()-start,history=hist,embedding_rows=N,embedding_params=N*DIM,
              preprocessing='average negative sampling .75; no subword or pretrained weights; first token position excluded as in skip-gram center positions',
              negation='runs of apostrophe+not are normalized to token not; only word-vector path')
    save_json(meta,PROCESSED/'w2v_task_fit.json'); globals()['_vocabulary']=words; return arr


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('part',choices=['smoke','prepare','cnn','lstm','frozen','w2v']); ap.add_argument('--train-subset',type=int,default=0); args=ap.parse_args()
    torch.set_num_threads(THREADS); cfg=config(); e=cfg['embedding']; ss=cfg['shared_screen']
    if not (PROCESSED/'vocab.json').exists():
        tokens=np.load(PROCESSED/'token_clean.npz',allow_pickle=True)['train'].tolist()
        train_frame=__import__('src.data',fromlist=['load']).load('train'); keep=train_frame.split.eq('train').to_numpy()
        build([row for row,ok in zip(tokens,keep) if ok],ss['vocab'],min_count=2)
    train_frame=__import__('src.data',fromlist=['load']).load('train'); ids=load()['word2id']
    if args.part=='prepare':
        from .common import word2vec_tokenize
        raw_seqs=np.load(PROCESSED/'token_clean.npz',allow_pickle=True)['train'].tolist()
        train_mask=train_frame.split.eq('train').to_numpy()
        # Cache the saved offsets, not the original long string tokenization.
        clean=train_frame['clean'].tolist(); out=np.load(PROCESSED/'token_raw.npz',allow_pickle=True)['train'].tolist()
        print('raw token count',len(out),'clean',len(clean),flush=True)
        np.savez_compressed(PROCESSED/'valid_sequences.tmp.npz',seqs=np.array(raw_seqs,dtype=object),labels=train_frame['label'].to_numpy(dtype='int8'),is_train=train_mask)
        (PROCESSED/'valid_sequences.tmp.npz').replace(PROCESSED/'valid_sequences.npz')
        return
    with np.load(PROCESSED/'valid_sequences.npz',allow_pickle=True) as valid:
        train_mask=valid['is_train']; seqs=[[ids.get(word,1) for word in row][:280] for row in valid['seqs'].tolist()]; labels=valid['labels']
    tr_x=[seqs[i] for i in np.flatnonzero(train_mask)]; va_x=[seqs[i] for i in np.flatnonzero(~train_mask)]; ytr=labels[train_mask]; yva=labels[~train_mask]
    if args.train_subset: tr_x,ytr=tr_x[:args.train_subset],ytr[:args.train_subset]
    # Random initialization (same network family) plus self-trained W2V initialization as ablation; no external labels.
    if args.part in ('smoke','cnn','lstm'):
        kind='cnn' if args.part=='smoke' else args.part
        mode='smoke' if args.part=='smoke' else 'random'; lr=ss['lr']; dim=100
        q=dict(embed_dim=dim,num_filters=100,kernel_sizes=[3,4,5],dropout=.2,network_dropout=.4) if kind=='cnn' else dict(embed_dim=dim,hidden_dim=64,layers=1,bidirectional=True,dropout=.2,network_dropout=.1)
        m=construct(kind,{**q,'batch_size':32,'max_length':280},embedding_matrix(ids,dim,2026),2026)
        if args.part=='smoke':
            a=fit(kind,tr_x[:64],ytr[:64],va_x[:64],yva[:64],m,name='smoke',lr=lr,epochs=1,bs=32,max_batches=1,status='pipeline smoke test only')
            print('SMOKE OK',a['name'])
        else:
            name='selected'; th=dict(lr=lr,epochs=6,patience=2,bs=32); m.train_args=th
            fit(kind,tr_x,ytr,va_x,yva,m,name=name,**th)
            # Restore validation-selected checkpoint, only then access official test.
            m.load_state_dict(torch.load(MODELS/f'{kind}_{name}.pt',map_location='cpu',weights_only=True)); test,label=get_seqs(kind,'test',280)
            load_for_test(kind,name,m,(test,label))
    elif args.part=='w2v':
        train_w2v_current(); return
    elif args.part=='frozen':
        for kind in ['cnn','lstm']:
            arr=train_w2v_current(); count,row=arr.shape; new=np.zeros((len(ids),row),dtype=np.float32); mapping=[]
            for w,i in ids.items():
                if i>=2 and w in voc:
                    new[i]=arr[voc[w]]; mapping.append(w)
            print('W2V overlap',len(mapping),'of',len(ids)-2,flush=True)
            q=dict(embed_dim=row,num_filters=100,kernel_sizes=[3,4,5],dropout=.2,network_dropout=.4) if kind=='cnn' else dict(embed_dim=row,hidden_dim=64,layers=1,bidirectional=True,dropout=.2,network_dropout=.1)
            m=construct(kind,q,torch.from_numpy(new),2026)
            m.embedding.proj.weight.requires_grad_(False)
            th=dict(lr=.002,epochs=6,patience=2,bs=32); m.train_args=th
            fit(kind,tr_x,ytr,va_x,yva,m,name='w2v_frozen',**th)
            m.load_state_dict(torch.load(MODELS/f'{kind}_w2v_frozen.pt',map_location='cpu',weights_only=True)); xx,yy=get_seqs(kind,'test',280)
            load_for_test(kind,'w2v_frozen',m,(xx,yy))
