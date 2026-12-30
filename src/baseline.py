"""TF-IDF + LR: train-only grid, refit, and one-shot locked evaluation."""
from __future__ import annotations
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, log_loss, roc_auc_score
from .common import RAW, PROCESSED, MODELS, METRICS, TABLES, LOGS, save_json, append_jsonl, config, seed_everything, tokenize, clean_text
from .data import load


def metric_summary(y, probs):
    pred = (probs >= .5).astype(int)
    return {'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro'),'balanced_accuracy':balanced_accuracy_score(y,pred),
            'roc_auc':roc_auc_score(y,probs),'log_loss':log_loss(y,probs),'confusion_matrix':pd.crosstab(pd.Series(y,name='true'),pd.Series(pred,name='pred'),dropna=False).reindex(index=[0,1],columns=[0,1],fill_value=0).values.tolist()}


def search():
    cfg=config(); tr,va=load('train'),load('val')
    # Input contract: labels cannot enter any learner or feature extractor.
    print('train/val',len(tr),len(va),flush=True)
    old_prefix = MODELS / 'tfidf(1, 1)'
    for p in list(METRICS.glob('lr*')) + list(MODELS.glob('tfidf*')):
        if p.is_file():
            p.rename(p.with_suffix(p.suffix + '.stale'))
    rows=[]
    cached=pd.read_csv(METRICS/'lr_search.csv',usecols=['ngram','C','macro_f1']) if (METRICS/'lr_search.csv').exists() else pd.DataFrame()
    import ast
    rows=[{'ngram':list(ast.literal_eval(a)), 'C':b, 'macro_f1':c} for a,b,c in cached.itertuples(index=False,name=None)]
    if not len(rows):
        from scipy.sparse import save_npz
        for ngram in map(tuple,cfg['baseline_grid']['ngram_range']):
            vec=TfidfVectorizer(tokenizer=tokenize,token_pattern=None,lowercase=False,norm='l2',use_idf=True,smooth_idf=True,
                                sublinear_tf=True,min_df=2,ngram_range=ngram,stop_words='english',max_df=0.98,dtype=np.float32)
            start=time.perf_counter(); x=vec.fit_transform(tr['clean']); v=vec.transform(va['clean'])
            save_npz(MODELS/f'tfidf_{"_".join(map(str,ngram))}.npz',x); save_npz(MODELS/f'tfidf_val_{"_".join(map(str,ngram))}.npz',v)
            joblib.dump(vec,MODELS/f'tfidf_{"_".join(map(str,ngram))}.joblib',compress=3)
            for C in cfg['baseline_grid']['C']:
                scores=[]
                for seed in cfg['baseline_seeds']:
                    model=LogisticRegression(C=C,max_iter=1600,solver='lbfgs',random_state=seed)
                    seed_everything(seed)
                    model.fit(x,tr['label'].values); probs=model.predict_proba(v)[:,1]
                    m=metric_summary(va['label'].values,probs)
                    row={'ngram':list(ngram),'C':C,'seed':seed,'features':x.shape[1],'train_seconds':time.perf_counter()-start,**m}
                    rows.append(row); append_jsonl({'experiment':'lr_search',**row},LOGS/'lr_search.jsonl'); scores.append(m['macro_f1'])
                print(ngram,C,x.shape[1],np.round(np.mean(scores),5),flush=True)
        pd.DataFrame([{**r,'ngram':str(r['ngram']),'confusion_matrix':str(r['confusion_matrix'])} for r in rows]).to_csv(METRICS/'lr_search.csv',index=False)
    score_df=pd.DataFrame(rows)
    ranked=score_df.assign(key=score_df['ngram'].map(str),C_id=score_df['C']).groupby('key',as_index=False).agg(macro_f1=('macro_f1','mean'),ngram=('ngram','first'),C=('C_id','first'))
    ranked=ranked.sort_values(['macro_f1','C'],ascending=[False,True])
    best=ranked.iloc[0]; winner=next(r for r in rows if r['ngram']==best['ngram'] and r['C']==best['C'])
    # Refit on all fitting data with the same serialized vectorizer, no new tuning.
    seed_everything(2026)
    fit_text=pd.concat([tr['clean'],va['clean']],ignore_index=True); y=pd.concat([tr,va])['label'].values
    vec=TfidfVectorizer(tokenizer=tokenize,token_pattern=None,lowercase=False,norm='l2',use_idf=True,smooth_idf=True,
                        sublinear_tf=True,min_df=2,ngram_range=tuple(winner['ngram']),stop_words='english',max_df=0.98,dtype=np.float32)
    fit_x=vec.fit_transform(fit_text)
    clf=LogisticRegression(C=winner['C'],max_iter=1600,solver='lbfgs',random_state=2026).fit(fit_x,y)
    joblib.dump({'vectorizer':vec,'classifier':clf,'protocol':{'ngram':winner['ngram'],'C':winner['C']}},MODELS/'lr_best.joblib',compress=3)
    selected={'experiment':'tfidf_lr','name':'TF-IDF + LR','params':{'ngram':winner['ngram'],'C':winner['C']},'vocab_size':len(vec.vocabulary_),'val':{k:v for k,v in winner.items() if k not in ['ngram','C','seed','train_seconds']},'val_mean_f1':best['macro_f1'],'selected_with_validation_only':True,'fit_rows':int(fit_x.shape[0]),'threshold':.5,'parameter_count_clf':len(clf.coef_[0]),'feature_matrix_nnz':int(fit_x.nnz)}
    save_json(selected,METRICS/'lr_selected.json')
    # Cost reference is measured on an external, cached-neutral text corpus (no task labels).
    neutral=[]
    for p in (RAW/'aclImdb'/'README').glob('*'):
        if p.is_file():
            neutral.append(p.read_text(encoding='utf-8',errors='ignore'))
    if len(neutral):
        b=vec.transform(neutral[:3]); t=time.perf_counter()
        if not len(neutral):
            b=vec.transform(['The film had characters, scenes and a story.']*3)
        for _ in range(20): clf.predict_proba(b)
        latency=(time.perf_counter()-t)*1000/20/len(b)
        fitted_int=clf.coef_[0]@clf.coef_[0] + clf.intercept_[0]**2
        save_json({'input':'neutral README documents, not IMDB test reviews','batch_size':len(b),'binary_probs_per_review_ms':latency,
                   'trainable_parameters':len(clf.coef_[0]),'feature_based_norm_squared_including_intercept':float(fitted_int),'note':'LR has no fixed-size dense embedding matrix; norms are not architecture-matched.'},METRICS/'lr_cost.json')
    return selected


def evaluate():
    from src.common import load_json, save_json, MODELS
    tr,va,te=load('train'),load('val'),load('test')
    ckpt=joblib.load(MODELS/'lr_best.joblib'); vec,clf=ckpt['vectorizer'],ckpt['classifier']
    sel=load_json(METRICS/'lr_selected.json')
    if sel.get('test_evaluated'):
        raise RuntimeError('Test evaluated for selected baseline. Report existing output instead of rerunning for model selection.')
    probs={}
    for name,df in [('val',va),('test',te)]:
        probs[name]=clf.predict_proba(vec.transform(df['clean']))[:,1]
    full=metric_summary(te['label'].values,probs['test'])
    out={**sel,'val':metric_summary(va['label'].values,probs['val']),'test':full,'test_evaluated':True}
    y=te['label'].values; pred=(probs['test']>=.5).astype(int)
    frame=pd.DataFrame({'source':te['source'].reset_index(drop=True),'y_true':y,'y_pred':pred,'score_positive':probs['test']})
    frame.to_csv(TABLES/'lr_test_predictions.csv',index=False)
    confidence=np.maximum(probs['test'],1-probs['test']); err=frame.y_true!=frame.y_pred
    idx=frame[err].assign(edge=confidence[err],abs_margin=np.abs(probs['test'][err]-.5)).sort_values(['abs_margin','source']).index
    idx2=frame[~err].assign(edge=confidence[~err]).sort_values(['edge','source']).index
    sample_ids=[('error_low_margin',i,er) for i,er in zip(idx[:20],err[idx[:20]])]+[('correct_endpoint',i,er) for i,er in zip(idx2[:20],err[idx2[:20]])]
    with (TABLES/'analysis_queue.csv').open('w',encoding='utf-8-sig') as f:
        import csv
        writer=csv.writer(f); writer.writerow(['model','y_true','text','source_id'])
        for _,i,er in sample_ids:
            for model in ['lr','cnn','lstm']:
                writer.writerow([model,int(y[i]),te['raw'].iloc[i],te['source'].iloc[i]])
    out['analysis_queue_rows']=len(sample_ids)*3
    save_json(out,METRICS/'lr_final.json')
    return out
