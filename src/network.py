"""CPU training: validation-only selection, early stopping and locked final test."""
from __future__ import annotations
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from .common import PROCESSED, MODELS, METRICS, LOGS, save_json, load_json, append_jsonl, config, seed_everything
from .data import load
from .vocab import encode, Batches, build, embedding_matrix
from .models import make, initialize, update_embedding_weight
from .baseline import metric_summary

ENGINE_VERSION='1.1'


def prepare():
    if all((PROCESSED / f'{s}.npz').exists() for s in ['train','val']):
        audit=load_json(PROCESSED/'audit.json')
        if audit.get('chosen_seed')==config()['seed'] and audit.get('protocol_version')==ENGINE_VERSION:
            return audit
    if (METRICS/'lr_selected.json').exists(): raise RuntimeError('Cannot rebuild split after baseline was selected')
    tr,va=load('train'),load('val')
    tokens={s: [__import__('src.common',fromlist=['word2vec_tokenize']).word2vec_tokenize(x) for x in tr[s].tolist()] for s in ['clean','raw']}
    tokens['val']=[__import__('src.common',fromlist=['word2vec_tokenize']).word2vec_tokenize(x) for x in va['clean'].tolist()]
    for kind,rows in tokens.items():
        np.savez_compressed(PROCESSED/f'token_{kind}.npz',train=np.array(rows,dtype=object),**{f'val_{kind}':np.array(tokens['val'],dtype=object)})
    word2id=build(tokens['clean'],max_vocab=config()['shared_screen']['vocab'],name='vocab')
    for s,df in [('train',tr),('val',va)]:
        np.savez_compressed(PROCESSED/f'{s}.npz',x=np.array(encode(tokens['clean'],word2id),dtype=object),labels=df['label'].values.astype('int8'))
    audit={**load_json(PROCESSED/'audit.json'),'protocol_version':ENGINE_VERSION}
    save_json(audit,PROCESSED/'audit.json')
    return audit


def load_seqs(split, kind='vocab', max_len=None):
    from .vocab import cached_sequences
    return cached_sequences(kind,split,max_len)


def model_seed(exp_id, seed):
    return (seed + sum((i+1)*ord(c) for i,c in enumerate(exp_id))) % 997


def build_model(params, embedding, freeze=None, exp_id='', seed=0):
    p=dict(params)
    if p['type']=='cnn':
        p.setdefault('num_filters',100); p.setdefault('kernel_sizes',[3,4,5]); p.setdefault('network_dropout',.4); p.setdefault('dropout',.2)
    elif p['type']=='lstm':
        p.setdefault('hidden_dim',64); p.setdefault('layers',1); p.setdefault('bidirectional',True); p.setdefault('dropout',.2); p.setdefault('network_dropout',.1)
    kind=p.pop('type')
    model=make(kind, embedding, **p)
    with torch.no_grad():
        model.embedding.weight[0].zero_()
    return initialize(model, exp_id=exp_id, seed=model_seed(exp_id,seed), freeze=bool(freeze))


@torch.inference_mode()
def predict(model,seq,lengths=None,batch_size=128,kind='lstm',return_repr=False):
    model.eval()
    # Sorted lengths here are only to reduce padding in validation; training is always shuffled.
    order=np.argsort([-len(s) for s in seq],kind='stable') if kind=='lstm' else np.arange(len(seq))
    probs=np.empty(len(seq),dtype=np.float32); reprs=[]
    for start in range(0,len(order),batch_size):
        ids=order[start:start+batch_size]
        if lengths is None:
            items=[(seq[int(i)],[0]) for i in ids]
        else:
            items=[(seq[int(i)],[0]) for i in ids if seq[int(i)][0]!=0 and lengths[int(i)]==len(seq[int(i)])]
            if len(items)!=len(ids):
                raise ValueError('Inconsistent lengths or left padding')
        x,l,_=Batches.collate(items)
        mask=(torch.arange(x.shape[1])[None,:]<l[:,None]) & (x!=0)
        if return_repr:
            if kind=='cnn':
                z=model.dropout(model.embedding(x)).transpose(1,2)
                h=z*(torch.exp(mask).unsqueeze(1))
                h=model.convs[0](h).mean(dim=2)
            else:
                imp,pk=nn.utils.rnn.pack_padded_sequence(model.embedding(x),l,batch_first=True,enforce_sorted=False)
                h,_=model.lstm(imp); h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=x.shape[1])
                k=(torch.arange(h.shape[1])[None,:]<l[:,None])
                length_weights=model.attn(h).squeeze(-1).masked_fill(~k,-1e4).softmax(dim=1)
                h=(h*length_weights.unsqueeze(-1)).sum(dim=1)
            reprs.append(h.detach().cpu())
        logits=model(x,l,mask)
        probs[ids]=torch.sigmoid(logits.float()).numpy().reshape(-1)
    return (probs,reprs) if return_repr else probs


def train(params, seq_tr, y_tr, seq_va, y_va, *, exp_id, seed, freeze=False, embedding=None, basis=None,
          epochs=8, patience=2, min_epochs=2, batch_size=32, lr=.002, weight_decay=1e-4, lengths_tr=None,
          dirname=None, once=False, scheduler=True, grad_clip=1., kind='lstm'):
    """A network receives only the fitting split in train(), and validation in score()."""
    cfg=config(); paths_dir=MODELS/(dirname or ('tmp' if once else 'runs'))
    pdir=paths_dir/'predictions'; pdir.mkdir(parents=True,exist_ok=True)
    checkpoint=paths_dir/f'{exp_id}.pt'; logfile=LOGS/'training'/'events.jsonl'
    target=METRICS/(dirname or 'test')/f'{exp_id}.json'
    if once and target.exists():
        return load_json(target)
    if not once and checkpoint.exists():
        return load_json(checkpoint.parent/f'{exp_id}.json')
    seed_everything(seed)
    time_init=time.perf_counter()
    if embedding is None:
        ids=load_json(PROCESSED/'vocab.json')['word2id']
        embedding=embedding_matrix(ids,params['embed_dim'],seed,basis=basis)
    params={**params,'_kind':kind,'_basis':basis}
    model=build_model(params,embedding,freeze,exp_id,seed)
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='max',factor=.5,patience=0,min_lr=1e-5) if scheduler else None
    loss_fn=nn.BCEWithLogitsLoss()
    dataset=Batches(seq_tr if lengths_tr is None else list(zip(seq_tr,lengths_tr)),y_tr)
    loader=torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=True,collate_fn=Batches.collate,
                                      generator=torch.Generator().manual_seed(seed),num_workers=0)
    best=(-1.,-1.,-1e9); stale=0; done=0; history=[]; optim_steps=0
    logfile=METRICS/(dirname or 'runs')/f'{exp_id}.json'
    limit = min(epochs, int(params.get('maximum_epochs', epochs)))
    if checkpoint.exists() and not once:
        prev=torch.load(checkpoint,map_location='cpu',weights_only=True); model.load_state_dict(prev)
        prior=load_json(logfile) if logfile.exists() else {}
        previous=prior.get('history',[])
        history=[r for r in previous if r['epoch']<limit]
        done=min(len(previous),limit)
        if len(history)!=done: raise ValueError(f'Incomplete previous history for {exp_id}')
        print(f'Resume {exp_id}: {done}/{limit}',flush=True)
        best_key=prior.get('best_score_at_checkpoint',[-1,-1,-1e9])
    event={'id':exp_id,'seed':seed,'params':params,'train_rows':len(seq_tr),'dim':params['embed_dim'],'basis':basis,'fit_only':'train',
           'epochs':epochs,'patience':patience,'min_epochs':min_epochs,'batch_size':batch_size,'lr':lr,'weight_decay':weight_decay,
           'freeze':freeze,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'embedding_parameters':model.embedding.weight.numel()}
    if history:
        best=tuple(best_key)
        optim_steps=len(loader)*done
        for _ in range(optim_steps): schedule.step(.5)
        for prev_item in history:
            improved=prev_item['val_macro_f1']>best[0] or (prev_item['val_macro_f1']==best[0] and (prev_item['val_roc_auc'],-prev_item['val_loss'])>best[1:])
            if improved: best=(prev_item['val_macro_f1'],prev_item['val_roc_auc'],-prev_item['val_loss']); stale=0
            else: stale+=1
    for ep in range(done+1,limit+1):
        model.train(); epoch_start=time.perf_counter(); tot=0.; correct=0; n=0; active=0
        for bx,bl,ix in loader:
            if lengths_tr is None:
                mask=(torch.arange(bx.shape[1])[None,:]<bl[:,None]) & (bx!=0)
            else:
                ll=bl
                mask=(torch.arange(bx.shape[1])[None,:]<ll[:,None]) & (bx!=0)
            optim.zero_grad(set_to_none=True)
            logits=model(bx,bl,mask)
            loss=loss_fn(logits,dataset.labels[ix.numpy()])
            if not torch.isfinite(loss): raise ValueError(f'nonfinite loss {exp_id} epoch {ep}')
            loss.backward(); clip_grad_norm_(model.parameters(),grad_clip)
            optim.step(); bs=len(bx); tot+=loss.item()*bs; n+=bs
            with torch.no_grad(): correct+=(torch.sigmoid(logits)>=.5).long().eq(torch.from_numpy(dataset.labels[ix.numpy()]).long()).sum().item()
        with torch.no_grad():
            vprobs=predict(model,seq_va,kind=kind)
        vpred=vprobs>=.5; va_acc=accuracy_score(y_va,vpred); va_f1=f1_score(y_va,vpred,average='macro'); va_auc=roc_auc_score(y_va,vprobs)
        lr_now=optim.param_groups[0]['lr']; done=ep
        elapsed=time.perf_counter()-epoch_start
        rec={'exp_id':exp_id,'phase':'fit' if once else 'validation','seed':seed,'epoch':ep,'train_loss':tot/n,'train_accuracy':correct/n,
             'val_accuracy':va_acc,'val_macro_f1':va_f1,'val_roc_auc':va_auc,'val_loss':log_loss(y_va,vprobs),'lr':lr_now,'seconds':elapsed}
        history.append(rec); append_jsonl(rec,logfile)
        print(f'{exp_id} {seed} {ep:02}  train {tot/n:.4f}/{correct/n:.4f} val {va_f1:.4f} auc {va_auc:.4f} {elapsed:.1f}s {lr_now:.2g}',flush=True)
        optim_steps+=1
        improved=va_f1>best[0] or (va_f1==best[0] and (va_auc,-rec['val_loss'])>best[1:])
        if improved:
            best=(va_f1,va_auc,-rec['val_loss']); stale=0
            save_json({'exp_id':exp_id,'best_epoch':ep,'val':rec,'checkpoint':checkpoint.as_posix(),'params':params,'best_score_at_checkpoint':list(best)},checkpoint.with_suffix('.json'))
            if once:
                torch.save({'weights':model.state_dict(),'epoch':ep,'params':params,'embedding_frozen':freeze},checkpoint)
            else:
                torch.save(model.state_dict(),checkpoint)
        else:
            stale+=1
            save_json({'experiment':'network','name':exp_id,'params':params,'history':history,'partial':True,'best_score_at_checkpoint':list(best)},METRICS/(dirname or 'runs')/f'{exp_id}.json')
        if not once and schedule: schedule.step(va_f1)
        if (not once and ep>=min_epochs and stale>=patience) or (schedule and not once and lr_now<=1.01e-5 and stale>=1):
            break
    if once:
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(state['weights'])
    else:
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    v=metric_summary(y_va,predict(model,seq_va,kind=kind))
    out={'experiment':'network','name':exp_id,'params':params,'seed':seed,'fit_rows':len(seq_tr),
         'best_epoch':min(range(len(history)),key=lambda i: (-history[i]['val_macro_f1'],-history[i]['val_roc_auc'],history[i]['val_loss']))+1,
         'epochs_completed':done,'val':v,'trainable_at_init':event['trainable_parameters'],'embedding_parameters':event['embedding_parameters'],'seconds':time.perf_counter()-time_init,'history':history,'embedding':basis,'freeze':freeze,'kind':kind}
    if once:
        test_seq,y_te=load_seqs('test',params['_kind'],params['max_length'])
        te_probs=predict(model,test_seq,kind=kind)
        out['test']=metric_summary(y_te,te_probs); out['test_evaluated']=True
        # Only after the checkpoint is frozen and evaluation happened are audit artifacts materialized.
        from .common import TABLES
        TABLES.mkdir(parents=True,exist_ok=True)
        pred_df=load('test')[['source','label']].copy(); pred_df['y_pred']=te_probs>=.5; pred_df['score_positive']=te_probs
        pred_df.to_csv(TABLES/f'{exp_id}_test_predictions.csv',index=False)
    else:
        save_json({k:v for k,v in out.items() if k!='history'},checkpoint.with_suffix('.json'))
        if lengths_tr is not None:
            export_representation(model,params,seq_tr,seq_va,exp_id,freeze,dirname=dirname,seed=seed)
    if once:
        np.savez_compressed(TABLES/f'{exp_id}_test_probs.npz',probs=te_probs,labels=y_te)
    save_json(out,target)
    return out


def export_representation(model,params,seq_tr,seq_va,exp_id,freeze,dirname,seed):
    # Artifacts are for representation diagnostics, not checkpoint selection.
    model.eval(); dim=model.embedding.embedding_dim
    weights=model.embedding.weight.detach().numpy().copy(); weights[0]=0
    mask=np.linalg.norm(weights,axis=1)>0; mask[0]=False
    norm_sq=float((mask[:,None]*weights*weights).sum(axis=1).mean())
    if freeze: delta=float('nan'); relative=float('nan')
    else:
        with np.load(PROCESSED/params['_basis']) as archive:
            orig=archive['sgns'].astype(np.float32)
            source_vocab=archive['vocab'].tolist()
        ids=load_json(PROCESSED/'vocab.json')['word2id']
        pairs=[(weights[ids[w]],orig[j]) for j,w in enumerate(source_vocab) if w in ids]
        if not pairs: raise ValueError('no embedding overlap')
        current,reference=np.stack([x[0] for x in pairs]),np.stack([x[1] for x in pairs])
        delta=float(np.linalg.norm(current-reference,axis=1).mean())
        relative=float(np.linalg.norm(current,axis=1).mean()/np.linalg.norm(reference,axis=1).mean())
    x,y=load_seqs('train',params['_kind'],params['max_length'])
    # Compute mean-pooled hidden representations for independent held-out linear probes.
    va,val_labels=load_seqs('val',params['_kind'],params['max_length'])
    _,tr_res=predict(model,x,kind=params['type'],return_repr=True); _,va_res=predict(model,va,kind=params['type'],return_repr=True)
    tr_res=np.vstack(tr_res); va_res=np.vstack(va_res)
    probe=LogisticRegression(C=1.,max_iter=1000,solver='lbfgs',random_state=seed).fit(tr_res/tr_res.shape[1],y)
    probe_probs=probe.predict_proba(va_res/va_res.shape[1])[:,1]
    p=metric_summary(val_labels,probe_probs)
    save_json({'exp_id':exp_id,'embedding_mean_squared_norm':norm_sq,'changed_word_fraction':float('nan') if freeze or not basis else float((np.linalg.norm(weights-orig,axis=1)>1e-6).mean()),
               'mean_embedding_l2_change':delta,'mean_embedding_norm_ratio':relative,'probe':'held-out validation, train on training-split mean hidden representations','probe_val':p},METRICS/(dirname or 'probes')/f'{exp_id}.json')


def representation_diagnostics(train_mode,ids,final='train',seed=2026):
    # Optional diagnostic probe for selected architecture and trainable/frozen. Never used for selection.
    if train_mode=='random':
        assert not Path('vague').exists() if False else True
    from .vocab import load as vocab_load
    vocab=vocab_load()['word2id']
    a=np.load(PROCESSED/'token_clean.npz',allow_pickle=True); b=np.load(PROCESSED/'token_raw.npz',allow_pickle=True)
    seq=encode(a['train'].tolist(),vocab,280)
    if train_mode=='random':
        mat=embedding_matrix({'w':i for i in range(len(vocab))},100,seed)
    elif train_mode=='w2v': mat=embedding_matrix({'w':i for i in range(len(vocab))},100,seed,basis='w2v_clean_f10.npz')
    elif train_mode=='tfidf_svd':
        from sklearn.decomposition import TruncatedSVD
        c=load('train')
        vec=TfidfVectorizer(tokenizer=__import__('src.common',fromlist=['tokenize']).tokenize,token_pattern=None,
                            lowercase=False,min_df=2,sublinear_tf=True,stop_words=None)
        v=vec.fit_transform(c['raw']); ndim=100
        svd=TruncatedSVD(n_components=ndim,random_state=seed).fit(v)
        rng=np.random.default_rng(seed); mat=torch.from_numpy(rng.normal(0,0.1,(len(vocab),ndim)).astype('float32'))
        m=[i for w,i in vocab.items() if w in vec.vocabulary_]
        ww=[vec.vocabulary_[w] for w,i in vocab.items() if w in vec.vocabulary_]
        with torch.no_grad(): mat[m]=torch.from_numpy(svd.components_[:,ww].T.copy())
    else: raise ValueError(train_mode)
    model=make('cnn',mat,num_filters=100,kernel_sizes=(3,4,5)); initialize(model,seed=seed,freeze=False)
    x,y=load_seqs('train', 'vocab', 280); va,vl=load_seqs('val','vocab',280)
    # Resampling-free representation mean contrasts between labels; does not select the model.
    _,tr_r=predict(model,x,kind='cnn',return_repr=True); _,va_r=predict(model,va,kind='cnn',return_repr=True)
    tr_r=np.vstack(tr_r).mean(axis=1); va_r=np.vstack(va_r).mean(axis=1)
    clf=LogisticRegression(C=1.,max_iter=1000).fit(tr_r,y)
    vp=clf.predict_proba(va_r)[:,1]; return metric_summary(vl,vp)
