"""Read-only integrity audit of saved SGNS artifacts and embedding comparison."""
import json
from pathlib import Path
import numpy as np
from .common import ROOT, METRICS, TABLES, LOGS, save_json, load_json

a=ROOT/'artifacts'
out=METRICS/'embedding_comparison'

def main():
    report={'word_vectors':{},'downstream':{},'notes':['SGNS frequency vocabulary, IDs and count align to encoded_train_fit; dense task vocabulary is separately indexed.','Margin-ranking SGNS substitutes for cross-entropy negative sampling; this is not a full softmax Skip-gram baseline.','100-d baseline and 32-d SGNS use the same downstream topology but different input width; this is a practical comparison, not width-matched causal isolation.','All columns of the saved SGNS matrices are trained. External comparisons are limited to output slots matching the task vocabulary; weights of padding/UNK are zero.']}
    with np.load(ROOT/'data'/'processed'/'encoded_train_fit.npz') as z:
        raw=z['values']; ofs=z['offsets']; lens=np.diff(ofs).tolist(); ids_source=set(raw.tolist()); rows_expected=sum(n>2 for n in lens); tokens=len(raw); types=int(raw.max())+1; count=np.bincount(raw)
    report['source']=dict(tokens=tokens,rows_expected=rows_expected,max_id=types-1,min_id=int(raw.min()))
    from .vocab import load
    vocab=load(); word2id=vocab['word2id']; assert len(word2id)==30000
    assert word2id['<pad>']==0 and word2id['<unk>']==1
    task=vocab['counts']; compatible_ids={i for w,i in word2id.items() if w in task and i>=2};
    for k in [1,3,10]:
        stem=a/f'final_sgns32_d{k}'; meta=load_json(stem.with_suffix('.json')); z=np.load(stem.with_suffix('.npz'))
        mat=z['sgns']; vecids=z['ids']; norms=np.linalg.norm(mat,axis=1)
        assert vecids.shape==(32128,) and mat.shape==(32128,32) and vecids.dtype==np.int64
        kept_ids=set(vecids.tolist()); assert len(kept_ids)==len(vecids)
        assert all(ids_source.__contains__(int(i)) and count[i]>=3 for i in vecids)
        assert not (0 in kept_ids or 1 in kept_ids)
        assert meta['steps']==450048 and meta['rows']==rows_expected and meta['trainable_rows']==32128 and meta['negative']==k and meta['window']==2
        assert meta['batch_positive_pairs']==16 and meta['dim']==32 and meta['vocab']==types and meta['min_count']==3
        assert np.isfinite(mat).all() and np.allclose(norms,1.0,atol=1e-5)
        assert ids_source <= kept_ids and kept_ids=={int(i) for i in np.flatnonzero(count>=3)}
        report['word_vectors'][f'final_sgns32_d{k}']=dict(config={key:meta[key] for key in ('seed','steps','epochs','dim','window','negative','min_count','batch_positive_pairs','rows','vocab','trainable_rows','seconds')},matrix_shape=list(mat.shape),matrix_dtype=str(mat.dtype),norm_min=float(norms.min()),norm_max=float(norms.max()),task_id_intersection=len(kept_ids&compatible_ids),first16_columns_active=int(np.any(mat[:,:16]!=0,axis=1).sum()),last16_columns_active=int(np.any(mat[:,16:]!=0,axis=1).sum()),loss_first=meta['history'][0]['mean_loss'],loss_last=meta['history'][-1]['mean_loss'])
    for key in ['random','word2vec_100','final_sgns32_d3','final_sgns32_d1','final_sgns32_d10']:
        p=out/f'{key}.json'
        if p.exists():
            rec=load_json(p)
            if rec.get('official_test') is None: continue
            z=np.load(out/f'{key}_official_test.npz'); y=z['label']; pred=z['pred']; assert y.shape==(25000,) and len(np.unique(y))==2 and np.isfinite(pred).all()
            reported=rec['official_test']; positive=pred>=.5
            f1=2*((y==1)&positive).sum()/(positive.sum()+(y==1).sum()); acc=((y==positive)).mean(); assert abs(reported['accuracy']-acc)<1e-8 and abs(reported['macro_f1']-f1)<1e-8
            assert reported['confusion_matrix']==[[int(((y==0)&(pred<.5)).sum()),int(((y==0)&positive).sum())],[int(((y==1)&(pred<.5)).sum()),int(((y==1)&positive).sum())]]
            assert rec['history'][-1]['batches']==400 and rec['history'][-1]['training_examples']==12800
            report['downstream'][key]=dict(reported={'macro_f1':reported['macro_f1'],'accuracy':reported['accuracy'],'roc_auc':reported['roc_auc'],'log_loss':reported['log_loss'],'confusion_matrix':reported['confusion_matrix']},validation_macro_f1=rec['history'][-1]['validation']['macro_f1'],matrix_rows=rec['matrix_rows'],dim=rec['representation_dim'],trainable_params=rec['params'],best_epoch=rec['epochs_trained'],training_examples_epoch=rec['history'][-1]['training_examples'],prediction_rows=len(pred),n_finite=int(np.isfinite(pred).sum()),threshold=.5)
    save_json(report,METRICS/'selection1_audit.json')
    print('AUDIT',len(report['word_vectors']),'SGNS tables and',len(report['downstream']),'comparisons',flush=True)


if __name__=='__main__': main()
