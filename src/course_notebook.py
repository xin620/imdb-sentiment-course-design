"""Execute the frozen-artifact acceptance notebook, without refitting or retraining.

Use ``python -m src.course_notebook --execute`` from the project root using the
project's PyTorch environment. Outputs are saved only after every assertion passed.
For a static inspection without execution, omit --execute.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from platform import python_version as cells_version
from time import perf_counter
from pathlib import Path
import textwrap

import nbformat as nbf
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks' / 'IMDB课程设计_完整复现.ipynb'


def build():
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
    def code(title, body):
        cells.append(nbf.v4.new_code_cell('# ' + title + '\n' + textwrap.dedent(body).strip()))

    md('''
        # IMDB 电影评论情感分类 · 课程设计完整复现

        这份 Notebook **重新读取冻结的预测与检查点，逐项核验可见结果**：确认文件、数组长度与概率值，重算指标和配对表，对部分样本检查保存的模型输出，核对代表性案例分析，并展示训练证据。它不在单元格中重训；下方给出完整训练的入口和边界。

        **运行环境与范围**：本 Notebook 需要 `pandas`、`numpy`、`scikit-learn`、`joblib` 和 `torch`，本次在 CPU 的 `torch 2.15.0+cpu` 环境执行。从仓库根目录启动 Jupyter Lab，不需要联网。结果文件已随项目保存；下列训练入口会另写产物，**不要为核验而运行重训命令**。
    ''')
    code('设置路径、随机种子和运行设备，读取统一数据划分。', '''
        from pathlib import Path
        import sys
        import joblib
        ROOT = Path.cwd().resolve()
        if not (ROOT / 'src/course_study.py').exists():
            ROOT = ROOT.parent
        assert (ROOT / 'src/course_study.py').exists(), '请从项目根目录启动 Jupyter Lab'
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from IPython.display import display, Markdown
        import hashlib
        import json
        import numpy as np
        import pandas as pd
        import torch
        import sklearn
        from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
            log_loss, roc_auc_score, confusion_matrix, roc_curve)
        pd.set_option('display.max_colwidth', 155)
        pd.set_option('display.max_columns', 12)
        torch.set_num_threads(2)
        df = pd.read_parquet(ROOT / 'data/processed/imdb_split.parquet', columns=['split','raw','label'])
        counts = df.groupby(['split','label']).size().unstack().rename(columns={0:'负面',1:'正面'})
        expected = {'train':[11250,11250], 'val':[1250,1250], 'test':[12500,12500]}
        assert {s: counts.loc[s].tolist() for s in expected} == expected
        train, val, test = [df.query('split == @p').reset_index(drop=True) for p in ('train','val','test')]
        print(f'python {sys.version.split()[0]} | torch {torch.__version__} | sklearn {sklearn.__version__}')
        display(counts)
    ''')
    code('核验测试重复口径：保留全部测试，分别标明跨集合同文与测试内重复。', '''
        occurrences = df.raw.value_counts()
        other = df.query('split != "test"').raw.value_counts()
        foreign = test.raw.isin(other.index).to_numpy()
        repeated_in_test = test.raw.map(occurrences).gt(1).to_numpy()
        assert (foreign.sum(), (~foreign).sum()) == (123, 24877)
        assert repeated_in_test.sum() == 315
        assert (repeated_in_test & ~foreign).sum() == 192
        assert (repeated_in_test & foreign).sum() == 123
        print('与训练/验证逐字符相同的测试记录:', int(foreign.sum()))
        print('其余测试行:', int((~foreign).sum()), '；其中另有测试内部重复的行:', int((repeated_in_test & ~foreign).sum()))
        print('所有重复文本的测试行（含跨集同文）:', int(repeated_in_test.sum()))
        print('按文本去重后的测试文本数:', test.raw.nunique(), '（与训练/验证不同的文本数:', int(test.raw[~foreign].nunique()), '）')
        print('冻结汇总的 raw_unseen/exact_seen_ci 按所有重复文本分组，不能用其名称把 315 行都当作跨集同文。')
        print('unseen 是固定测试的子集核对，不是重新训练/盲测。')
    ''')
    code('检查自训练语料来源和配置，确认进程用训练嵌入而非独立上下文词向量。', '''
        from src.course_study import words, vector_table
        vocab = words()['words']
        source = json.loads((ROOT / 'artifacts/v3/sgns_d5_k100_k5.json').read_text(encoding='utf-8'))
        assert source['fit_docs'] == 22500 and source['epochs'] == 3 and source['negative'] == 5
        assert source['dimensions'] == 100 and source['window'] == 5
        assert vocab[:2] == ['<pad>','<unk>'] and len(vocab) == 30000
        raw_train = json.loads((ROOT / 'artifacts/v2/train_words.json').read_text(encoding='utf-8'))
        ids = {word:i for i,word in enumerate(vocab)}
        train_words = [r for label in ['0','1'] for r in raw_train.get(label, [])]
        assert len(train_words) == 22500
        assert all(0 <= t < len(ids) for row in train_words for t in row)
        table = vector_table('sgns_d5_k100_k5')
        assert table.shape == (30000,100) and np.isfinite(table).all()
        assert np.all(table[:2] == 0)
        print('词表占用:',len(vocab),'；仅用训练词序列:',len(train_words),'条；截断至280词后仍有文字的文档:',sum(bool(row[:280]) for row in train_words))
        print('SGNS 基本设置:',{k:source[k] for k in ['dimensions','epochs','window','negative','truncated_tokens','positive_pairs']})
    ''')
    code('查看 TF-IDF 的 8 组超参数（每组 3 个种子），核对均值、标准差与验证集最优规则。', '''
        choices, records = [], []
        for p in sorted((ROOT / 'artifacts/v3/tfidf').glob('lr_*.json')):
            item = json.loads(p.read_text(encoding='utf-8'))
            runs = item['runs']
            assert len(runs) == 3 and len({r['seed'] for r in runs}) == 3
            assert all(r['ngram'] == runs[0]['ngram'] and r['C'] == runs[0]['C'] for r in runs)
            acc, f1 = [r['accuracy'] for r in runs], [r['macro_f1'] for r in runs]
            record = dict(file=p.name, val_acc=float(np.mean(acc)), val_std=float(np.std(acc)),
                          macro_f1=float(np.mean(f1)), f1_std=float(np.std(f1)), C=runs[0]['C'], gram=tuple(runs[0]['ngram']))
            choices.append(record); records.append((round(record['macro_f1'],12), -record['C'],record['gram'],record['C']))
            assert all(r['fit_rows']==22500 and r['fitted_features']>0 for r in runs)
            assert np.isclose(item['mean_val_accuracy'], record['val_acc'])
            assert p.stem == f'lr_{record["gram"][0]}_{record["gram"][1]}_C{record["C"]}'
        assert len(choices) == 8 and len({g['gram'] for g in choices}) == 2 and len({g['C'] for g in choices}) == 4
        selected = json.loads((ROOT / 'artifacts/v3/tfidf/selection.json').read_text(encoding='utf-8'))
        best = max(records)
        assert selected['fit_rows'] == 25000 and selected['C'] == best[3]
        assert tuple(selected['ngram_range']) == best[2]
        assert selected['fitted_features'] == joblib.load(ROOT/'artifacts/v3/tfidf/selected.joblib')['vectorizer'].transform(test.raw).shape[1]
        for gram in sorted({g['gram'] for g in choices}):
            span = np.round(np.ptp([g['val_acc'] for g in choices if g['gram']==gram]), 4)
        display(pd.DataFrame(choices).assign(跨C的验证Acc极差=span).sort_values('macro_f1',ascending=False).round(6))
        print('按验证均值选中:',{k:selected[k] for k in ['ngram_range','C','fit_rows','fitted_features']})
    ''')
    code('从保存的切分器和分类器重新计算结果，核验词向量、权重和冻结状态。', '''
        from src.course_study import SequenceModel, batch_predict, load_json
        def load_saved_model(kind, spec):
            rel = spec
            saved = ROOT / 'artifacts/v3' / kind / rel
            m = SequenceModel(kind, vector_table(spec), True, 30000, 2026)
            cached_ev = json.loads((saved / 'evaluation.json').read_text(encoding='utf-8'))
            cfg = json.loads((saved / 'checkpoint.json').read_text(encoding='utf-8')) if (saved / 'checkpoint.json').exists() else cached_ev['params']
            ckpt = saved / cfg['selected_checkpoint']
            m.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
            m.eval()
            n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
            assert not m.embedding.weight.requires_grad and np.array_equal(m.embedding.weight.detach().numpy(), vector_table(spec))
            assert np.array_equal(m.embedding.weight.detach().numpy()[0], np.zeros(100,dtype=np.float32))
            print(kind, spec, f'学习率 {cfg["lr"]}，选中 epoch {cfg["selected_epoch"]}，可训练参数 {n_trainable:,}，取自 {ckpt.name}')
            return m,cached_ev,cfg,n_trainable
        neural = {(kind, spec): load_saved_model(kind,spec) for kind in ['cnn','lstm'] for spec in ['random','w2v100','sgns_d5_k100_k5']}
        assert sum(neural['cnn','random'][2]['selected_epoch'] for _ in [0]) == 2
        assert sum(neural['lstm','random'][2]['selected_epoch'] for _ in [0]) == 2
        assert neural['lstm','random'][3] == 85250
        m0,e0,cfg0,_ = neural['cnn','random']
        fitted=joblib.load(ROOT/'artifacts/v3/tfidf/selected.joblib')
        vec, clf = fitted['vectorizer'],fitted['classifier']
        assert vec.transform(train.raw[:15]).shape[0]==15 and len(clf.coef_[0])==vec.transform(val.raw).shape[1]
        p0 = clf.predict_proba(vec.transform(val.raw[:15]))[:,1]
        p_lr = clf.predict_proba(vec.transform(test.raw.iloc[:128]))[:,1]
        assert np.isfinite(p_lr).all() and ((0<=p_lr)&(p_lr<=1)).all()
        revnt=json.loads((ROOT/'artifacts/v3/tfidf/evaluation.json').read_text(encoding='utf-8'))
        assert np.allclose(p_lr, revnt['test_score'][:128], rtol=2e-5,atol=1e-6)
        print('TF-IDF 验证前五条保存模型输出:',np.round(p0[:5],6).tolist())
        print('TF-IDF 128 行测试子集重新推理与冻结概率一致。')
    ''')
    code('重新加载冻结序列模型，逐项检查可训练参数数和输入是否被意外更新。', '''
        # results.json 有重复的基线文件指针；按各模型的 evaluation.json 和模型目录逐项对账。
        pred_paths=['tfidf/test_predictions.npy','cnn/random/test_predictions.npy','lstm/random/test_predictions.npy',
                    'cnn/w2v100/test_predictions.npy','lstm/w2v100/test_predictions.npy',
                    'cnn/sgns_d5_k100_k5/test_predictions.npy','lstm/sgns_d5_k100_k5/test_predictions.npy']
        arrays=[np.load(ROOT/'artifacts/v3'/p) for p in pred_paths]
        arrays_by_folder = {Path(p).parent.as_posix():a for p,a in zip(pred_paths,arrays)}
        assert all(len(a)==25000 and np.isfinite(a).all() for a in arrays)
        saved_results = load_json(ROOT/'artifacts/v3/results.json')['results']
        y_test = test.label.to_numpy()
        rows=[]
        for label, p in zip(['TF-IDF + LR','随机100维 · CNN','随机100维 · BiLSTM','本地100维 · CNN','本地100维 · BiLSTM','自训练SGNS · CNN','自训练SGNS · BiLSTM'],arrays):
            assert p.min()>=0 and p.max()<=1 and p.std()>0
            cm = confusion_matrix(y_test,p>=0.5,labels=[0,1])
            rows.append(dict(表示=label, Acc=accuracy_score(y_test,p>=0.5), MacroF1=f1_score(y_test,p>=0.5,average='macro'),
                             AUC=roc_auc_score(y_test,p), LogLoss=log_loss(y_test,p,labels=[0,1]), 完整行数=len(p)))
        results=pd.DataFrame(rows)
        assert (results['完整行数']==25000).all()
        for number, row in enumerate(saved_results):
            name = row['label']
            folder = ROOT/'artifacts/v3'/Path(row['meta_file']).parent
            archive_p = np.asarray(json.loads((folder/'evaluation.json').read_text(encoding='utf-8'))['test_score'])
            array_p = np.load(folder/'test_predictions.npy')
            assert np.isfinite(archive_p).all() and (archive_p>=0).all() and (archive_p<=1).all() and len(archive_p)==len(y_test)
            assert np.allclose(archive_p, array_p,atol=2e-6,rtol=0), name
            assert np.allclose(archive_p, arrays_by_folder[Path(row['meta_file']).parent.as_posix()],atol=2e-6,rtol=0), name
            observed = dict(accuracy=accuracy_score(y_test,archive_p>=.5), macro_f1=f1_score(y_test,archive_p>=.5,average='macro'),
                            balanced_accuracy=balanced_accuracy_score(y_test,archive_p>=.5), roc_auc=roc_auc_score(y_test,archive_p),
                            log_loss=log_loss(y_test,archive_p,labels=[0,1]), confusion_matrix=confusion_matrix(y_test,archive_p>=.5,labels=[0,1]).tolist())
            expected = row['test']
            assert np.array_equal(expected['confusion_matrix'], observed['confusion_matrix'])
            assert max(abs(expected[k]-observed[k]) for k in ['accuracy','macro_f1','balanced_accuracy'])<=1e-6
            assert np.isclose(expected['roc_auc'],observed['roc_auc'],rtol=1e-9,atol=1e-9)
            assert np.isclose(expected['log_loss'],observed['log_loss'],rtol=1e-6,atol=1e-8)
            print(f'{name}：存档评分的 AUC {expected["roc_auc"]:.6f}，LogLoss {expected["log_loss"]:.6f}')
        display(results.set_index('表示').round(4))
    ''')
    code('查看验证集的历史训练记录并重新核对检查点的选择规则。', '''
        histories = []
        for kind, spec in [('cnn','random'),('lstm','random')]:
            here=ROOT/'artifacts/v3'/kind/spec
            chosen = neural[kind, 'random'][2]
            for item in ['a','b']:
                data=json.loads((here/f'{item}.json').read_text(encoding='utf-8'))
                assert len(data['history'])==2 and [x['epoch'] for x in data['history']]==[1,2]
                assert data['epochs'] == 2 and data['batch_size'] == 64
                assert np.isfinite([x['train_loss'] for x in data['history']]).all()
                if data['lr'] == chosen['lr']:
                    assert chosen['candidate'] == item and chosen['candidate_epoch'] == 2
                    assert np.isclose(data['history'][-1]['val']['accuracy'], chosen['val']['accuracy'])
                    assert np.isclose(data['history'][-1]['val']['macro_f1'], chosen['val']['macro_f1'])
                    assert np.isclose(data['history'][-1]['val']['log_loss'], chosen['candidate_loss'])
                for x in data['history']:
                    histories.append(dict(模型=kind.upper(), 配置=item, 学习率=data['lr'], 轮次=x['epoch'],
                        训练损失=x['train_loss'], 验证Acc=x['val']['accuracy'], 验证MacroF1=x['val']['macro_f1'], 验证LogLoss=x['val']['log_loss']))
        display(pd.DataFrame(histories).round(4))
        for kind in ['cnn','lstm']:
            here=ROOT/'artifacts/v3'/kind/'random'
            ev=json.loads((here/'evaluation.json').read_text(encoding='utf-8'))
            sel=neural[kind,'random'][2]
            assert sel['candidate_epoch']==2 and sel['selected_checkpoint']==f'{sel["candidate"]}.pt'
            raw_candidates = [json.loads((here / f'{item}.json').read_text(encoding='utf-8')) for item in ['a','b']]
            scores = [(c['history'][-1]['val']['macro_f1'], -c['history'][-1]['val']['log_loss'], key) for c,key in zip(raw_candidates,['a','b'])]
            assert (sel['val']['macro_f1'], -sel['val']['log_loss'], sel['candidate']) == max(scores)
            assert np.allclose(ev['test_score'],arrays[1 if kind=='cnn' else 2])
        print('择优只使用验证集 Macro-F1，均值相同时用较低的验证 Log-Loss。')
    ''')
    code('用保存的网络检查点重算 TF-IDF、CNN 与 BiLSTM 的部分测试分数。', '''
        examples = (ROOT/'artifacts/v3/error_examples.json').read_text(encoding='utf-8')
        case_rows=[]
        for ex in json.loads(examples):
            j=ex['test_index']
            case_rows.append(j)
            assert test.raw.iloc[j] == ex['text'] and ex['true'] == y_test[j]
        assert len(case_rows) == 3 and len(set(case_rows))==3
        from src.course_study import load_json
        # 按冻结预测中的原 row index 排列，不能把“0 在前”的重排掩码混用。
        repeated_in_test = np.asarray(test.raw.map(df['raw'].value_counts()).gt(1))
        foreign = np.asarray(foreign)
        assert len(repeated_in_test) == len(foreign) == len(test)
        assert repeated_in_test.sum() == 315 and foreign.sum() == 123
        assert (repeated_in_test & ~foreign).sum() == 192 and (repeated_in_test & foreign).sum() == 123
        test_cached=json.loads((ROOT/'artifacts/v2/test_words.json').read_text(encoding='utf-8'))
        token_seqs = {w: [row[:w] for label in ['0','1'] for row in test_cached[label]] for w in [220,280]}
        stored_label_order=np.r_[np.zeros(12500,int),np.ones(12500,int)]
        assert all(len(rows)==len(test) for rows in token_seqs.values()) and np.array_equal(stored_label_order,y_test)
        display(pd.DataFrame([dict(模型='TextCNN',最大截断长度=280,主干='3种卷积核 × 64 通道，按有效长度卷积'),dict(模型='BiLSTM',最大截断长度=220,主干='64 隐藏维、1 方向双向层和按有效长度池化')]))
        reference={'cnn':1,'lstm':2}
        local_results={}
        torch.set_num_threads(1)
        for kind in reference:
            m,e,cfg,_=neural[kind,'random']
            candidate_words=token_seqs[280 if kind=='cnn' else 220]
            sample_scores=batch_predict(m,[candidate_words[j] for j in case_rows])
            replica=batch_predict(m,candidate_words,64)  # 使用实际评估批大小；不使用其他批大小的分数作核验。
            err=float(np.max(np.abs(replica-arrays[reference[kind]])))
            print(kind,'batch64 全文重放与冻结数组最大差',round(err,9))
            assert err<2e-6, f'{kind} 检查点未能复现冻结分数，差 {err}'
            local_results[kind]=replica[case_rows]
            print(kind,'批大小64的三个行重算:',np.round(local_results[kind],6).tolist(),'三例另成一批:',np.round(sample_scores,6).tolist())
            print('局部相对原批次最大绝对差',round(float(np.max(np.abs(sample_scores-local_results[kind]))),7))
            assert np.allclose(sample_scores,local_results[kind],atol=.007)
            del replica, candidate_words
        tfidf_scores=clf.predict_proba(vec.transform(test.raw.iloc[case_rows]))[:,1]
        assert np.allclose(tfidf_scores,arrays[0][case_rows],rtol=2e-5,atol=1e-6)
        print('TF-IDF 三个典型样本重算:',np.round(tfidf_scores,6).tolist())
    ''')
    code('将预测数组与报告的指标和配对表逐项对账，同时核对两类重复口径。', '''
        results = load_json(ROOT/'artifacts/v3/results.json')
        paired = load_json(ROOT/'artifacts/v3/paired_metrics.json')['comparisons']
        assert len(results['results']) == 9 and len(arrays) == 7
        seen_in_other = foreign  # 跨集合同文；冻结 metrics_uaf 的 seen_in_other_split 实为测试内/全表重复 315 行。
        for idx,row in enumerate(results['results']):
            arr=arrays_by_folder[Path(row['meta_file']).parent.as_posix()]
            earlier = next((other['test'] for other in results['results'][:idx] if other['label']==row['label']), None)
            if earlier is not None:
                assert all(np.isclose(earlier[k],row['test'][k]) for k in ['accuracy','macro_f1','balanced_accuracy','roc_auc','log_loss'])
            expected=row['test']
            assert len(expected['confusion_matrix']) == 2
            full_observed=dict(accuracy=accuracy_score(y_test,arr>=0.5),macro_f1=f1_score(y_test,arr>=.5,average='macro'),balanced_accuracy=balanced_accuracy_score(y_test,arr>=.5),roc_auc=roc_auc_score(y_test,arr),log_loss=log_loss(y_test,arr,labels=[0,1]),confusion_matrix=confusion_matrix(y_test,arr>=.5,labels=[0,1]).tolist())
            full_delta=float(max(abs(expected[k]-full_observed[k]) for k in ['accuracy','macro_f1','balanced_accuracy']))
            if full_delta>1e-6 or not np.isclose(expected['roc_auc'],full_observed['roc_auc'],rtol=1e-9,atol=1e-9) or not np.isclose(expected['log_loss'],full_observed['log_loss'],rtol=1e-6,atol=1e-8):
                raise AssertionError((row['label'], full_delta, expected['roc_auc']-full_observed['roc_auc'], expected['log_loss']-full_observed['log_loss']))
            assert np.array_equal(expected['confusion_matrix'], full_observed['confusion_matrix'])
            for key, mask in [('unseen',~repeated_in_test),('seen_in_other_split',repeated_in_test)]:
                observed = row['metrics_uaf'][key]
                assert np.isclose(observed['accuracy'],accuracy_score(y_test[mask],arr[mask]>=.5))
                assert np.isclose(observed['macro_f1'],f1_score(y_test[mask],arr[mask]>=.5,average='macro'))
                assert np.isclose(observed['balanced_accuracy'],balanced_accuracy_score(y_test[mask],arr[mask]>=.5))
                assert np.isclose(observed['roc_auc'],roc_auc_score(y_test[mask],arr[mask]))
                assert np.isclose(observed['log_loss'],log_loss(y_test[mask],arr[mask],labels=[0,1]))
                assert np.array_equal(observed['confusion_matrix'],confusion_matrix(y_test[mask],arr[mask]>=.5,labels=[0,1]))
            assert len(arr[~repeated_in_test])==24685 and len(arr[repeated_in_test])==315
            assert (~foreign).sum()==24877 and foreign.sum()==123
        assert len(paired)==3
        folded_models = [
            ('cnn/random','lstm/random','TextCNN | BiLSTM'),
            ('cnn/w2v100','lstm/w2v100','本地 Word2Vec (100 维) · CNN | 本地 Word2Vec (100 维) · BiLSTM'),
            ('cnn/sgns_d5_k100_k5','lstm/sgns_d5_k100_k5',None),
        ]
        shown=[]
        count_table=[]
        for cnn_folder,lstm_folder,key in folded_models:
            a=(arrays_by_folder[cnn_folder]>=.5)==y_test; b=(arrays_by_folder[lstm_folder]>=.5)==y_test
            v=[int((a&b).sum()),int((a&~b).sum()),int((b&~a).sum()),int((~a&~b).sum())]
            if key is not None:
                p=paired[key]; shown.append(key)
                assert [p[k] for k in ['both_correct','cnn_correct_only','other_correct_only','both_wrong']] == v
                assert sum(v)==len(y_test)
            assert sum(v)==len(y_test)
            count_table.append(dict(对照组=f'{cnn_folder} / {lstm_folder}',都正确=v[0],CNN独对=v[1],BiLSTM独对=v[2],都错=v[3]))
        assert len(shown)==2
        display(pd.DataFrame(count_table).set_index('对照组'))
        print('全部模型的 Acc/MacroF1/AUC/混淆矩阵与冻结表一致。SGNS 配对计数从预测重算，未写入冻结表；三个配对只用于本章节，不能冒充事前预注册。')
        print('冻结 metrics_uaf 的重复分组实际是 315/24685，对应全表重复文本；严格跨集合同文仅 123 行 / 另一组 24877 行。两者保留原测试全集，不能互相替代或把 315 行均解释为跨集见文。')
    ''')
    code('展示典型错误案例的原文节选与正面概率，保留原测试标签。', '''
        errors=json.loads((ROOT/'artifacts/v3/error_examples.json').read_text(encoding='utf-8'))
        for case in errors:
            j=case['test_index']
            assert case['text']==test.raw.iloc[j] and case['true']==test.label.iloc[j]
            if case['quote'].endswith(' […]'):
                assert case['text'].startswith(case['quote'].removesuffix(' […]'))
                assert len(case['text']) > len(case['quote']) - 4
            else:
                assert case['quote'] in case['text']
            actual_scores=np.r_[arrays[0][j],arrays[1][j],arrays[2][j],arrays[3][j],arrays[5][j]]
            assert np.allclose(case['model_scores'],actual_scores,rtol=0,atol=5e-7)
            assert case['architecture_predictions']==(np.r_[arrays[0][j],arrays[1][j],arrays[2][j],arrays[3][j],arrays[5][j]]>=.5).astype(int).tolist()
            print(case['short'], ' | test_index',j,'label',case['true'])
            print(case['quote'])
            print('TF-IDF、随机CNN、随机BiLSTM、本地CNN、自训练CNN概率：',np.round(np.r_[arrays[0][j],arrays[1][j],arrays[2][j],arrays[3][j],arrays[5][j]],6).tolist())
            assert [int(p>=.5) for p in actual_scores] == case['architecture_predictions']
            print('按保存概率重算阈值分类 0=负面 / 1=正面：',case['architecture_predictions'])
            print('冻结案例说明（解释性文字；本页按上方实际概率判断）：',case['reader_note'], '\\n')
        assert [c['pred'] for c in errors]==(arrays[1][case_rows]>=.5).astype(int).tolist()
        wrong = [int(arrays[1][j]>=.5) != int(y_test[j]) for j in case_rows]
        assert wrong == [True, True, False]
        assert all(case['predictions'] == {name:int(score>=.5) for name,score in zip(
            ['TFIDF','CNN_random','BiLSTM_random','CNN_w2v100','CNN_sgns'],case['model_scores'])} for case in errors)
        display(pd.DataFrame({'test_index':case_rows,'真实标签':y_test[case_rows],'CNN随机阈值预测':[c['pred'] for c in errors],'是否错误':wrong}))
        print('error_examples 的逐模型 predictions 已按各模型冻结概率和原报告阈值复核（仅修正索引/字段，不改预测）。')
        print('第 1、2 例的引文为原文开头节选，末尾 […] 标示省略；只在未截断的精读引文中做原文子串核对。冻结阈值输出中 TF-IDF 对第 3 例判正面，与正文首句肯定一致；不把该输出用于训练或重打分。')
        print('第 3 例是 CNN_w2v100 的局部分类边界观测，不是随机 CNN 的错误例；保留原文并显示实际分数与标签。')
    ''')
    code('重新核验角色矩阵与 ROC 的数组来源，展示最终图表。', '''
        from IPython.display import Image
        rocs=[]
        for name,p in [('TF-IDF + 逻辑回归',arrays[0]),('TextCNN（随机100维）',arrays[1]),('BiLSTM（随机100维）',arrays[2])]:
            a,b,_=roc_curve(y_test,p)
            auc_recomputed=float(np.trapezoid(b,a))
            assert np.isclose(auc_recomputed,roc_auc_score(y_test,p))
            rocs.append(dict(模型=name,重算AUC=auc_recomputed))
        display(pd.DataFrame(rocs).round(5))
        print('自训练 CNN/BiLSTM 词向量为独立命名的 100 维对照，不是旧 32 维实验。')
        for figure in ['classifiers.png','cnn_embeddings.png','lstm_embeddings.png','training_diagnostics.png','roc.png']:
            display(Markdown('**'+figure+'**'))
            display(Image(filename=str(ROOT/'results/figures/final'/figure),width=700))
    ''')
    code('保留运行记录，并列明范围与本机重训入口。', '''
        accepted=json.loads((ROOT/'artifacts/v3/audit.json').read_text(encoding='utf-8'))
        print('已保存的审计记录数',len(accepted['checks']),'；评分条数',len(json.loads((ROOT/'artifacts/v3/results.json').read_text(encoding='utf-8'))['results']))
        boundary_lines = [
            '**运行与复现边界**', '',
            '- 本次 Notebook 检查数据与指标对齐、检查点参数冻结、代表性样本的局部推理及原文字段，不等价于从头重新训练。已报告的模型指标来自保存的逐行打分；没有改写冻结的预测。',
            '- 在已安装依赖的 `dl` Python 环境，于项目根目录运行如下命令可执行完整重训；会覆盖对应配置的产物，请先在克隆目录重训，保留原始冻结产物。',
            '', '  ```text', '  python -m src.course_selfsup 3 5',
            '  python -m src.course_study lr',
            '  python -m src.course_study cnn --spec random',
            '  python -m src.course_study lstm --spec random',
            '  python -m src.course_study cnn --spec w2v100',
            '  python -m src.course_study lstm --spec w2v100',
            '  python -m src.course_study cnn --spec sgns_d5_k100_k5',
            '  python -m src.course_study lstm --spec sgns_d5_k100_k5',
            '  ```', '',
            '- 训练缓存词表、TF-IDF、Word2Vec 仅使用训练原文，待选超参数依据验证集，完整测试集用于最终报告与验收。重复审计使用两个不同口径，不能把删重复指标混到原始测试得分里；错误个案不等于因果诊断。',
        ]
        display(Markdown(chr(10).join(boundary_lines)))
    ''')
    md('''
        ### 文件与运行命令

        训练主入口在 `src/course_selfsup.py` 和 `src/course_study.py`；这页对应 `src/course_notebook.py` 的已执行快照。依赖、实验边界、原表、图表及公开数据集来源说明仍以报告附录和结果文件为准。课堂选做的另一份已执行 Notebook 是 `notebooks/选做1_Word2Vec词向量与情感分析.ipynb`，其中是旧版冻结的 32 维/词袋对照，请与本 Notebook 的 100 维版本分开引用。
    ''')
    return cells


def execute(path=NOTEBOOK):
    nb = nbf.v4.new_notebook(cells=build())
    nb.metadata.kernelspec = {'display_name': 'dl / CPU (python3)', 'language': 'python', 'name': 'python3'}
    nb.metadata.language_info = {'name': 'python'}
    nb.metadata.course_runtime = 'dl CPU: torch 2.15.0+cpu; no refit during verification'
    client = NotebookClient(nb, timeout=180, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}})
    started = datetime.now().astimezone().isoformat(timespec='seconds')
    tic = perf_counter()
    client.execute()
    elapsed = perf_counter()-tic
    code_cells = [cell for cell in nb.cells if cell.cell_type == 'code']
    assert all(cell.execution_count is not None and any(o.get('data') or (o.output_type == 'stream' and o.name == 'stdout') for o in cell.outputs) for cell in code_cells)
    assert all(not any(o.output_type == 'error' or (o.output_type == 'stream' and o.name == 'stderr') for o in cell.outputs) for cell in code_cells)
    nbf.validate(nb)
    nbf.write(nb, path)
    receipt = dict(checked_at=started, python=cells_version(), nbformat=nbf.__version__, notebook=path.relative_to(ROOT).as_posix(), code_cells=len(code_cells), executed_code_cells=sum(c.execution_count is not None for c in code_cells), errors=0, elapsed_seconds=round(elapsed,2), scope='Frozen-artifact inference and consistency checks only; no retraining or refitting.')
    (ROOT/'artifacts/v3'/'notebook_execution.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return len(code_cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    options = parser.parse_args()
    print((f'Executed and validated {execute()} code cells' if options.execute else f'Static build has {len(build())} cells'))
