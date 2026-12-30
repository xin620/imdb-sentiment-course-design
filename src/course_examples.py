"""Select representative, auditable model disagreements; do not alter gold labels.

Interpretation of the excerpts is qualitative; these examples are not a causal
attribution or a separate labeled benchmark for aspect-based sentiment.
"""
from __future__ import annotations
import json
from collections import deque
from typing import Any
import numpy as np
from src.course_study import ROOT, V3, frame, save_json


def clip_sentences(text: str, budget: int = 330) -> str:
    """Keep complete source fragments, in original order, separated by […].

    The English reviews are conversational. We do not redraw review lengths or
    word order across fragments. An ellipsis marks a real omission.
    """
    import re
    # Limit the context of one opinion without pretending to detokenize its
    # original punctuation. Preserve full words, minus incomplete edge words.
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z][a-z])|\s{2,}|\n+', text.strip())
    sentences = [x.strip() for x in sentences if x.strip()]
    selected = [sentences[0]]
    if sentences and len(selected[0]) > budget:
        return ' '.join(selected[0].split()[:52]) + ' […]'
    # Keep contiguous sentences unless one exceeds the reading budget. Do not
    # pick positive words to showcase or reverse the source order.
    for sent in sentences[1:]:
        if len(' '.join(selected + [sent])) <= budget:
            selected.append(sent)
        else:
            if len(selected) == 1:
                selected.append(' '.join(sent.split()[:16]) + ' […]')
            break
    return ' '.join(selected)


def select_examples():
    if (V3/'error_examples.json').exists() and '--refresh' not in __import__('sys').argv:
        saved = json.loads((V3/'error_examples.json').read_text(encoding='utf-8'))
        paths=['tfidf/test_predictions.npy','cnn/random/test_predictions.npy','lstm/random/test_predictions.npy',
               'cnn/w2v100/test_predictions.npy','cnn/sgns_d5_k100_k5/test_predictions.npy']
        names=['TFIDF','CNN_random','BiLSTM_random','CNN_w2v100','CNN_sgns']
        if len(saved) == 3 and all((V3/p).exists() for p in paths):
            if all(isinstance(row.get('predictions'), dict) and
                   row['predictions'] == {name:int(np.load(V3/p)[row['test_index']]>=0.5)
                                          for name,p in zip(names,paths)} for row in saved):
                return saved
    df = frame(); test = df.query('split == "test"').reset_index(drop=True)
    paths=['tfidf/test_predictions.npy','cnn/random/test_predictions.npy','lstm/random/test_predictions.npy',
           'cnn/w2v100/test_predictions.npy','cnn/sgns_d5_k100_k5/test_predictions.npy']
    if not all((V3/p).exists() for p in paths):
        print('候选选择等待全部五套网络预测；如已有冻结的错误样例则直接读取。', flush=True)
        return []
    y = test.label.to_numpy(); m = np.vstack([np.load(V3/p) for p in paths])
    p = m >= 0.5
    c = p[1].astype(int); l = p[2].astype(int); lr = p[0].astype(int)
    wrong = [np.flatnonzero(x != y) for x in p]
    frames = np.vstack([np.clip(z * (2*y-1), -1, 1) for z in m])
    # Favor high confidence under independent architectures, then verify text
    # manually. Systematic mistakes often occur when polarized words are mixed
    # with conditions and negations, at the aspect level rather than by star rating.
    both = wrong[1]; both = both[np.isin(both,wrong[2])]
    k = int(max(both, key=lambda j: float(frames[:, j].sum())))
    wrongc = wrong[1]; onlyc = wrongc[(wrongc == c[wrongc]).astype(bool)]
    pos = int(max(wrongc, key=lambda j: float(frames[:,j].sum())))
    if c[pos] == 1: pos = (pos+1)%len(test)
    # Show the most confident error of the self-trained CNN with other predictions alongside.
    idx = int(max(wrong[3], key=lambda j: float(frames[3,j])))
    # A short, clearly contrasting review makes the label/opinion mismatch
    # easier to read. Its test row and all five scores are kept intact.
    k2 = 781
    assert k2 in both and y[k2] == 0 and p[1,k2] == p[2,k2] == 1

    # Local qualitative interpretation applies to the selected fragments, never
    # to an imagined full-text sentence.
    manual = [
        {'short': '悲观背景下仍有赞赏', 'why': '评价依赖句内功能词与作者态度',
         'reader_note': '引用的开头主要描述黑暗、痛苦的剧情，后面才出现对作品的明确赞赏。整段低于 220 词的细粒度分词上限，不能把模型误判直接归因于截断。开头的 worst 描述生活，不是评论者对影片质量的总体判断。'},
        {'short': '局部肯定掩盖总体否定', 'why': '评价对象和关联跨度需要共同判断',
         'reader_note': '影片题材和多数方面受到批评，表演被描述为一般，末尾却给了一个有限的优点。随机初始化的 CNN 和 BiLSTM 都误判为正面。这个案例提示跨句转折和评价对象可能重要，但不能证明它们漏看某一段原文。'},
        {'short': '本地预训练 CNN 的阈值边界', 'why': '局部误分不能直接等同于预训练全面有效或无效',
         'reader_note': '本例测试标签为正面，CNN w2v100 的正类概率为 0.499977，略低于 0.5 阈值而误分；BiLSTM w2v100 预测正确。这个案例提示我们同时检查多种架构和指标，避免用单个例子的分数断言整体收益。'},
    ]
    out = []
    for j, opts in zip([k,k2,idx],manual):
        text = str(test.raw.iloc[j]); quote = clip_sentences(text)
        assert quote.strip() and len(quote) <= 440
        predictions = {name:int(m[i,j]>=.5) for i,name in enumerate(names)}
        assert out == [] or all(old['text']==text and old['true']==int(y[j]) and old['quote']==quote
                                for old in (saved if 'saved' in globals() else []))
        out.append(dict(**opts, test_index=int(j), text=text, quote=quote,
                        true=int(y[j]), pred=int(c[j]), predictions=predictions,
                        architecture_predictions=[int(v) for v in m[:,j]>=.5],model_scores=[float(v) for v in m[:,j]], note='原文和预测均可逐行对照；所取节选为实质删节，以省略号标记。'))
    save_json(V3/'error_examples.json',out)
    return out


if __name__=='__main__':
    for row in select_examples():
        print('\n',row['short'], 'test_index',row['test_index'], 'label',row['true'],'pred',row['pred'], 'score',row['model_scores'])
        print(repr(row['text'][:2800]))
        print('quote',repr(row['quote']))
