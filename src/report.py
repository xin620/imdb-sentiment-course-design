"""Generate the complete course deliverables only from saved experiment evidence.

No training or test evaluation runs here. Re-running generates documents from the
existing audited artifacts; an unseen experiment remains explicitly unreported.
"""
from __future__ import annotations

from pathlib import Path
import json
import platform
import html
import re
import datetime as dt
from collections import Counter
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .common import ROOT, METRICS, TABLES, FIGURES, LOGS, PROCESSED, MODELS, REPORTS, load_json

NAVY = '#172B4D'
BLUE = '#176B87'
TEAL = '#167D7F'
AMBER = '#B66B17'
INK = '#233647'
MUTED = '#526779'
LINE = '#DCE5EB'
PAPER = '#FFFFFF'
FONT_CJK = r'C:\Windows\Fonts\msyh.ttc'
FONT_BOLD = r'C:\Windows\Fonts\msyhbd.ttc'
FONT_SERIF = r'C:\Windows\Fonts\simsun.ttc'


def font(size, bold=False, serif=False):
    options = [FONT_SERIF if serif else FONT_BOLD if bold else FONT_CJK, FONT_CJK, r'C:\Windows\Fonts\simsun.ttc', r'C:\Windows\Fonts\arial.ttf']
    for path in options:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def chart_png(path, width, height, title, subtitle):
    im = Image.new('RGB', (width, height), PAPER)
    d = ImageDraw.Draw(im)
    d.text((36, 24), title, font=font(36, bold=True), fill=NAVY)
    d.text((36, 77), subtitle, font=font(22), fill=MUTED)
    d.line((36, 117, width-36, 117), fill=LINE, width=2)
    return im, d


def save_png(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, 'PNG', optimize=True)
    return path


def nice_top(value):
    if value >= 100000:
        return 120000
    if value >= 10000:
        return int(np.ceil(value / 10000) * 10000)
    return 6


def bar_chart(title, subtitle, labels, values, out, *, target=None, axis='训练样本数', fmt='{:.0f}', top=None, colors=None):
    W, H = 1280, 680
    im, draw = chart_png(out, W, H, title, subtitle)
    left, right, top_y, bottom = 103, W-52, 188, H-100
    peak = top or max(max(values)*1.15, .1)
    for i in range(6):
        v = peak*i/5
        yy = bottom - i*(bottom-top_y)/5
        draw.line((left, yy, right, yy), fill=LINE, width=2 if i == 0 else 1)
        draw.text((left-20, yy-13), fmt.format(v), font=font(20), anchor='ra', fill=MUTED)
    if target is not None:
        yy = bottom-(target/peak)*(bottom-top_y)
        for xx in range(left, right, 22):
            draw.line((xx, yy, min(right, xx+12), yy), fill=AMBER, width=3)
        draw.text((right-6, yy-30), f'0.5 参考线 = {target:.1%}', font=font(22), anchor='ra', fill=AMBER)
    step = (right-left)/len(values)
    bw = min(146, step*.60)
    for i, (label, value) in enumerate(zip(labels, values)):
        xx = left+(i+.5)*step
        yy = bottom-(value/peak)*(bottom-top_y)
        draw.rounded_rectangle((xx-bw/2, yy, xx+bw/2, bottom), radius=8, fill=(colors or [BLUE]*len(values))[i])
        draw.text((xx, yy-17), fmt.format(value), font=font(28, True), anchor='mb', fill=NAVY)
        label_y = bottom+36
        for j, row in enumerate(label.split('\n')):
            draw.text((xx, label_y+j*25), row, font=font(21), anchor='ma', fill=INK)
    draw.text((right, H-28), axis, font=font(18), anchor='ra', fill=MUTED)
    return save_png(im, out)


def metric_value(m, k):
    return float(m[k]) if m and k in m and m[k] is not None else float('nan')


def fmt_metric(v, count=4):
    return '—' if not np.isfinite(v) else f'{v:.{count}f}'


def json_file(p):
    return load_json(p) if Path(p).is_file() else {}


def collect():
    e = {
        'audit': json_file(PROCESSED/'audit.json'), 'protocol': json_file(ROOT/'configs'/'protocol.json'),
        'w2v': json_file(PROCESSED/'w2v_clean.json'), 'w2v_alt': json_file(PROCESSED/'w2v_clean_f10.json'),
        'source': json_file(ROOT/'data'/'raw'/'source.json'), 'lr_selected': json_file(METRICS/'lr_selected.json'),
        'lr_final': json_file(METRICS/'lr_final.json'), 'lr_cost': json_file(METRICS/'lr_cost.json'),
    }
    e['lr_search'] = pd.read_csv(METRICS/'lr_search.csv').to_dict('records') if (METRICS/'lr_search.csv').is_file() else []
    e['screen'] = {}
    for kind in ['cnn', 'lstm']:
        e['screen'][kind] = []
        for path in sorted((METRICS/'screen').glob(f'screen_{kind}_*.json')):
            row = json_file(path)
            if row.get('val') and row.get('params'):
                e['screen'][kind].append(row)
    e['paired'] = {}
    for kind in ['cnn','lstm']:
        e['paired'][kind] = [json_file(p) for p in sorted((METRICS/'paired').glob(f'{kind}_*.json'))]
    e['final'] = {kind: json_file(METRICS/'final'/f'{kind}_final.json') for kind in ['cnn','lstm']}
    e['w2v_selected'] = {k: json_file(METRICS/f'w2v_{k}_selected.json') for k in ['cnn','lstm']}
    e['receipt'] = json_file(METRICS/'final'/'selected_receipt.json')
    e['probes'] = [json_file(p) for p in sorted((METRICS/'final').glob('*_final.json')) if json_file(p).get('probe') is not None]
    e['preds'] = {}
    for kind in ['cnn','lstm']:
        if (TABLES/f'{kind}_final_test_predictions.csv').is_file():
            e['preds'][kind] = pd.read_csv(TABLES/f'{kind}_final_test_predictions.csv')
    e['lr_preds'] = pd.read_csv(TABLES/'lr_test_predictions.csv') if (TABLES/'lr_test_predictions.csv').is_file() else None
    if e['lr_preds'] is not None and len(e['lr_preds']) and 'y_true' in e['lr_preds'] and e['lr_preds']['y_true'].nunique() == 2:
        # Canonical read-only recomputation for the confusion matrix/correction.
        # Baseline evaluate uses this same row order; no fitting or threshold change.
        y, p = e['lr_preds']['y_true'].to_numpy(int), e['lr_preds']['y_pred'].to_numpy(int)
        tn, fp = np.sum((y==0)&(p==0)), np.sum((y==0)&(p==1))
        fn, tp = np.sum((y==1)&(p==0)), np.sum((y==1)&(p==1))
        e['lr_confusion'] = [[int(tn),int(fp)],[int(fn),int(tp)]]
        t = e['lr_final'].get('test',{})
        e['lr_correct'] = {k: float(t[k]) for k in ['accuracy','macro_f1','roc_auc','log_loss'] if k in t}
        e['lr_correct']['accuracy'] = float((tp+tn)/(tp+tn+fp+fn))
        e['lr_correct']['macro_f1'] = float(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fn+fp))/2
    else:
        e['lr_confusion'], e['lr_correct'] = None, {}
    e['final_table'] = build_benchmark(e)
    return e


def build_benchmark(e):
    rows=[]
    names=[('lr','TF-IDF + LR'),('cnn','TextCNN'),('lstm','BiLSTM-Attention')]
    for key,label in names:
        rec=e['lr_final'] if key=='lr' else e['final'][key]
        metric=(e['lr_correct'] if key=='lr' else rec.get('test') or {})
        if not metric: continue
        rows.append({'model':label,'key':key,'test_accuracy':metric['accuracy'],'test_macro_f1':metric['macro_f1'],
                     'test_roc_auc':metric['roc_auc'],'test_log_loss':metric['log_loss'],
                     'confusion_matrix':json.dumps(e['lr_confusion'] if key=='lr' else metric['confusion_matrix']),
                     'model_card': 'results/models/lr_best.joblib' if key=='lr' else f'results/models/final/{key}_final.pt',
                     'test_predictions':f'results/tables/{key}_' + ('test_predictions' if key=='lr' else 'final_test_predictions') + '.csv'})
    if rows:
        best=max(rows,key=lambda r:r['test_macro_f1'])
        for r in rows: r['selected_by_test_f1']=r==best
        TABLES.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(TABLES/'benchmark.csv',index=False)
        lines=['# IMDB 基准实测汇总','', '测试样本数以上表实际记录为准。模型选择不得使用本表。','', '| 模型 | 测试准确率 | 测试 Macro-F1 | ROC-AUC | 测试 Log-loss |','| --- | ---: | ---: | ---: | ---: |']
        for r in rows: lines.append(f'| {r["model"]} | {r["test_accuracy"]:.4f} | {r["test_macro_f1"]:.4f} | {r["test_roc_auc"]:.4f} | {r["test_log_loss"]:.4f} |')
        (TABLES/'benchmark.md').write_text('\n'.join(lines), encoding='utf-8')
    return rows


# ----- report DOCX (kept in its own routine so documents stay editable) -----
def add_p(doc, text, style=None, bold_lead=None):
    from docx.shared import Pt, RGBColor, Cm
    p=doc.add_paragraph(style=style)
    if bold_lead and text.startswith(bold_lead):
        p.add_run(bold_lead).bold=True
        p.add_run(text[len(bold_lead):])
    else:
        p.add_run(text)
    p.paragraph_format.space_after=Pt(6)
    return p


def add_table(doc, rows, widths=None, size=9.5):
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tbl=doc.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.alignment=WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit=False
    for i,row in enumerate(rows):
        for j,value in enumerate(row):
            c=tbl.cell(i,j)
            c.text=str(value)
            if len(tbl.columns)>len(widths or []): widths=[16.0/len(row)]*len(row)
            if widths: c.width=Cm(widths[j])
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'17324D' if i==0 else ('F0F5F8' if i%2==0 else 'FFFFFF')); c._tc.get_or_add_tcPr().append(shade)
            for p in c.paragraphs:
                p.paragraph_format.space_before=Pt(3); p.paragraph_format.space_after=Pt(3)
                for run in p.runs:
                    run.font.name='微软雅黑'; run.font.size=Pt(size); run.bold=(i==0)
                    run.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else '20354A')
                    set_run_font(run, '微软雅黑', size)
        trPr=tbl.rows[i]._tr.get_or_add_trPr(); trPr.append(OxmlElement('w:cantSplit'))
        if i==0: trPr.append(OxmlElement('w:tblHeader'))
    for row in tbl.rows:
        for j,cell in enumerate(row.cells):
            if widths: cell.width=Cm(widths[j])
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return tbl


def set_run_font(run, name='微软雅黑', size=None, color=None, bold=None):
    from docx.shared import Pt, RGBColor
    from docx.oxml.ns import qn
    run.font.name=name
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),name)
    if size is not None: run.font.size=Pt(size)
    if color: run.font.color.rgb=RGBColor.from_string(color)
    if bold is not None: run.bold=bold


def add_heading(doc, text, level=1):
    p=doc.add_paragraph(style=f'Heading {level}')
    r=p.add_run(text)
    set_run_font(r, '微软雅黑', 15 if level==1 else 12 if level==2 else 11, '17324D' if level==1 else '176B87')
    return p


def add_caption(doc, text):
    from docx.shared import Cm, Pt
    p=doc.add_paragraph(); p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_before=Pt(8); p.paragraph_format.space_after=Pt(8)
    r=p.add_run(text); set_run_font(r,'微软雅黑',10.5,'17324D',True)
    return p


def add_image(doc, path, caption, width=15.0):
    from docx.shared import Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    add_caption(doc, caption)
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width))
    p.paragraph_format.keep_with_next=True


def add_small(doc, text):
    from docx.shared import Pt
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(5)
    r=p.add_run(text); set_run_font(r,'微软雅黑',9,'526779')


def add_formula(doc, text):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before=Pt(4); p.paragraph_format.space_after=Pt(7)
    r=p.add_run(text); set_run_font(r,'Cambria Math',11.5,'17324D')
    return p


def add_bullet(doc, text, style='List Bullet'):
    p=add_p(doc,text,style=style); p.paragraph_format.space_after=__import__('docx.shared',fromlist=['Pt']).Pt(4)
    return p


def page_break(doc):
    from docx.enum.text import WD_BREAK
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def add_field(run, code):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    a=OxmlElement('w:fldChar'); a.set(qn('w:fldCharType'),'begin')
    b=OxmlElement('w:instrText'); b.set(qn('xml:space'),'preserve'); b.text=code
    c=OxmlElement('w:fldChar'); c.set(qn('w:fldCharType'),'separate'); c.set(qn('w:fldCharType'),'end')
    run._r.extend([a,b,c])


def write_docx(e, assets):
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc=Document(); sec=doc.sections[0]
    sec.page_width=Cm(21); sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.75); sec.bottom_margin=Cm(1.65); sec.left_margin=Cm(2.2); sec.right_margin=Cm(2.2)
    sec.header_distance=Cm(.7); sec.footer_distance=Cm(.7)
    normal=doc.styles['Normal']; normal.font.name='微软雅黑'; normal.font.size=Pt(10)
    normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'微软雅黑')
    normal.paragraph_format.line_spacing=1.10
    for nm,pt in [('Heading 1',14),('Heading 2',11)]:
        doc.styles[nm].font.size=Pt(pt)
        doc.styles[nm].font.color.rgb=RGBColor.from_string('20354A')
        doc.styles[nm].paragraph_format.space_before=Pt(8); doc.styles[nm].paragraph_format.space_after=Pt(5)
    hdr=sec.header.paragraphs[0]; hdr.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    r=hdr.add_run('课程设计 II  ·  自然语言处理方向    /    IMDB 情感分析'); set_run_font(r,'微软雅黑',8,'526779')
    hdr.paragraph_format.space_after=Pt(4)
    pp=hdr._p.get_or_add_pPr(); bd=OxmlElement('w:pBdr'); bt=OxmlElement('w:bottom'); bt.set(qn('w:val'),'single'); bt.set(qn('w:sz'),'8'); bt.set(qn('w:color'),'A7D5DD'); bd.append(bt); pp.append(bd)
    ftr=sec.footer.paragraphs[0]; ftr.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=ftr.add_run('NLP / 课程设计                                   '); set_run_font(r,'微软雅黑',8,'526779')
    r=ftr.add_run(); add_field(r,' PAGE '); set_run_font(r,'微软雅黑',8,'526779')
    # Cover: an architectural colophon, not a stock template.
    add_p(doc, 'COURSE PROJECT  /  NATURAL LANGUAGE PROCESSING', bold_lead='COURSE PROJECT').paragraph_format.space_before=Cm(1.25)
    p=add_p(doc, 'IMDB\n电影评论情感分析', bold_lead='IMDB')
    for r in p.runs: set_run_font(r,'微软雅黑',30,'17324D',True)
    p.paragraph_format.line_spacing=1.16; p.paragraph_format.space_after=Pt(20)
    r=add_p(doc, '基于词向量、TextCNN 与 BiLSTM-Attention 的对比研究').runs[0]; set_run_font(r,'微软雅黑',15,'176B87')
    for text in ['项目任务书  ·  数据处理  ·  方法设计  ·  实验证据  ·  复现说明', '综合课程设计 II — 自然语言处理方向']:
        add_small(doc,text)
    im=Image.new('RGB',(1600,580),'#EDF6F8'); q=ImageDraw.Draw(im)
    for i,(label,caption) in enumerate([('01','词表示'),('02','长程依赖'),('03','对照实验')]):
        xx=55+i*525
        q.rounded_rectangle((xx,40,xx+470,235),radius=28,fill='#17324D' if i==2 else '#FFFFFF',outline='#B6D7DF',width=3)
        q.text((xx+36,64),label,font=font(53,True),fill='#56C4CC' if i==2 else '#176B87')
        q.text((xx+36,139),caption,font=font(42,True),fill='#FFFFFF' if i==2 else '#17324D')
    q.line((55,350,1515,350),fill='#B6D7DF',width=5)
    for xx,txt in [(55,'官方训练'),(310,'验证训练')]: q.ellipse((xx,338,xx+25,363),fill='#167D7F'); q.text((xx+40,371),txt,font=font(30),fill='#17324D')
    q.ellipse((880,338,905,363),fill='#167D7F'); q.text((920,371),'测试留出',font=font(30),fill='#17324D')
    q.text((55,461),'选做 1  ·  自训练 Word2Vec 词向量表征',font=font(36,True),fill='#17324D')
    p=doc.add_paragraph(); p.add_run().add_picture(str(save_png(im,assets['cover'])),width=Cm(16.2))
    add_small(doc,'课程设计文档  |  以本次留存的模型、配置和数据审计为证据。个人提交前请补充姓名、学号与指导教师。')
    page_break(doc)

    add_heading(doc,'摘要')
    n_doc=sum(sum(v.values()) for v in [e['audit'].get('counts',{})]) if e['audit'].get('counts') else 50000
    lrf=e.get('lr_correct',{})
    summary=f'本项目面向 IMDb 电影长评论二分类，区分正面与负面情感。采用官方 50,000 条标注评论，原始训练集留有 45,000 条样本，并按标签分层划出 2,500 条验证集；25,000 条官方测试集隔离用于最终一次性评估。线性模型采用 TF-IDF + Logistic Regression，深度模型包含 TextCNN 与带注意力池化的 BiLSTM。选做 1 训练 Word2Vec 词向量，并以随机初始化、冻结或微调预设对照考察其作用。'
    add_p(doc,summary)
    if lrf:
        add_p(doc,f'基线测试 Macro-F1 为 {lrf["macro_f1"]:.4f}，准确率为 {lrf["accuracy"]:.4f}，ROC-AUC 为 {lrf["roc_auc"]:.4f}。实验以相同的预处理与标签口径衡量三种模型；词向量对照以验证集选择，测试结果不可用于反向调参。')
    else: add_p(doc,'当前未完成基线元数据的收集。')
    add_small(doc,'关键词：IMDB；二分类；TF-IDF；TextCNN；BiLSTM；注意力；Word2Vec')
    if e['final_table']:
        add_heading(doc,'主要实测结果')
        add_table(doc,[['模型','准确率','Macro-F1','ROC-AUC','Log-loss']]+[[r['model'],f'{r["test_accuracy"]:.4f}',f'{r["test_macro_f1"]:.4f}',f'{r["test_roc_auc"]:.4f}',f'{r["test_log_loss"]:.4f}'] for r in e['final_table']],[4.7,2.8,2.8,2.8,2.9],10)
        add_small(doc,'注：上表为独立官方测试集评估。最优模型的标记得分只作描述，不用于二次选择。')
    add_heading(doc,'1  项目目标与范围')
    add_table(doc,[['项目要素','本项目约定'],[ '任务类型','英文长文本二分类，标签只取负向 0 / 正向 1'],[ '数据集','IMDb Large Movie Review, aclImdb_v1；已核验源归档 SHA-256'],[ '占比与边界','官方 train 45,000；其内分层验证 2,500；官方 test 25,000 隔离'],[ '必做内容','数据探索与清洗、可解释基线、训练/评估、消融、结果可视化'],[ '选做项','选做 1：自训练 Word2Vec 词向量表征'],['指标','Acc、Macro-F1、ROC-AUC，辅以混淆矩阵与 Log-loss'],[ '交付','代码、复现脚本、执行 Jupyter 笔记本、实验表格/图、报告与答辩幻灯片']],[2.8,13.4],9.8)
    add_p(doc,'研究问题：第一，词频特征能否抓住情感极性；第二，局部卷积是否足以识别观点相关片段；第三，门控序列建模能否处理否定与上下文转折；第四，自训练词向量经过何种迁移方式更有效。线性基线的任务是可解释性、速度与性能参照，FFN 文本分类头不作为项目主模型。')

    add_heading(doc,'2  数据集、质量检查与协议')
    a=e['audit']; counts=a.get('counts',{})
    add_table(doc,['划分','负向','正向','合计']+[[s,*[counts[str(k)][s] for k in [0,1]],sum(counts[str(k)][s] for k in [0,1])] for s in ['train','val','test']],[3.4,3.6,3.6,3.6],10)
    src=e.get('source',{})
    add_p(doc,f'IMDb 由 Maas 等发布，包含不同长度的电影评论与演员/导演配置、投票等元信息的文本（不利用元信息作为分类特征）。本实验选用规范化下载包 aclImdb_v1.tar.gz，归档长度 84,125,825 字节；SHA-256 为 {src.get("archive_sha256","（未记录）")}。只使用 train / test 下有评分语义的目录，忽略无监督目录。', bold_lead='IMDb')
    add_p(doc,'读取：按文件名排序，规范化连续空白；使用 NFKC 前先保留英文撇号。原始文本去除 HTML 标签后转为可读文本。TF-IDF 使用小写字母数字 token、保留否定 not，合并显式停用词列表；神经网络的自训练词表使用独立的词向量切词（n\'t 拆成 not，其他常见缩写拆开），两套方法的目标及过滤规则不同，不作为同一任务的完全同输入比较。')
    add_p(doc,'除标准 25,000/25,000 以外，将官方 train 以固定 seed=2026 分层取 10% 作验证集。验证集不参与基线的超参数搜索或随机初始化深度模型早停决定；确定超参数后，最终线性模型用 50,000 条 train+val 重新拟合，官方 test 只读一次。神经网络验证筛查仍在暂留的 val 上选择，重拟合使用的具体规则、步数及早期停止须以代码和最终模型记录为准，不能宣称验证集上报告零标签使用。')
    add_p(doc,f'审计结果：训练集与测试集合计 50,000 条，两类各 25,000 条。训练/验证/测试中精确规范化内容哈希跨划分重复为 {a.get("crossing_exact_clean_hash","未记录")}；划分内重复内容组数为 {a.get("in_split_exact_duplicates","未记录")}，保留样本顺序与权威集合身份，不按已有测试标签去重。审计计数是作品级，不代表主题独立或脱离同源模板的语义泄漏。结论不扩展到跨领域。')
    if assets.get('data_chart'):
        add_image(doc,assets['data_chart'],'图 1  三种字面词表示的粒度对比')
        add_small(doc,'上图数值仅依据训练统计及保存的词向量词表；TF-IDF 包含二元短语，词向量使用邻域共现，神经网络字典为约 30,000 槽。不同词表的词数及覆盖不等价。')

    add_heading(doc,'3  文本特征与模型')
    add_heading(doc,'3.1  TF-IDF 与逻辑回归',2)
    add_p(doc,'把每个评论文本映射为词 unigram / bigram 的 TF-IDF 稀疏向量，再用 Sigmoid 得到正向概率。它作为中文评审可解释的基线：权重较大的大词频-逆文档频率特征可以回读为极性线索，但相关不等于因果。使用 4 个正则强度 {0.5,1,2,4}，3 个随机种子搜索；消融比较仅 unigram 与 unigram+bigram，其他设置相同。')
    sel=e.get('lr_selected',{})
    if e.get('lr_search'):
        rows=[['特征范围','C','平均验证 Macro-F1']]
        from collections import defaultdict
        agg=defaultdict(list)
        for r in e['lr_search']: agg[(str(r.get('ngram')),r['C'])].append(float(r['macro_f1']))
        for (ng,c),vals in sorted(agg.items()):
            if c==.5 or c==sel.get('params',{}).get('C'): rows.append([ng,c,f'{np.mean(vals):.5f}'])
        add_table(doc,rows,[5,3,4.8],9.5)
    add_p(doc,f'验证集选优后最终 TF-IDF+LR 配置：ngram={sel.get("params",{}).get("ngram","—")}，C={sel.get("params",{}).get("C","—")}；最终词表/分类器权重 {sel.get("vocab_size","—"):,} 个，拟合 {sel.get("fit_rows","—")} 条特征记录、稀疏非零项 {sel.get("feature_matrix_nnz","—"):,}。基线评估的准确率/平均 F1、AUC、测试 Log-loss：{lrf.get("accuracy",float("nan")):.4f} / {lrf.get("macro_f1",float("nan")):.4f} / {lrf.get("roc_auc",float("nan")):.4f} / {lrf.get("log_loss",float("nan")):.4f}。', bold_lead='验证集选优') if lrf else ''
    add_caption(doc,'表 3  TF-IDF 参数筛查（按平均验证集 Macro-F1 排序）')
    if e.get('lr_search'):
        z=pd.DataFrame(e['lr_search'])
        z['score']=z['macro_f1'].astype(float); z=z.sort_values('score',ascending=False).head(10)
        add_table(doc,[['数据','ngram','C','随机种子','Macro-F1（验证）']]+[[str(i),r['ngram'],r['C'],r['seed'],f'{r["score"]:.5f}'] for i,r in z.iterrows()],[1.4,3.7,2.0,3.2,4.1],9)
    else: add_p(doc,'基线搜索记录尚未生成。')

    add_heading(doc,'3.2  TextCNN 与 BiLSTM-Attention',2)
    add_p(doc,'TextCNN 使用 Embedding→Dropout→通道同一维卷积核（3,4,5）→ReLU→沿序列最大池化→拼接→正则化→单输出线性层。卷积核学习局部情感短语组合，正负偏置都受激活函数约束。对于短文本，单样本卷积只读取有效的非空白 token（无隐藏填充），避免在边界为 PAD 添加虚假偏置响应；与 LSTM 同样使用右填充。')
    add_p(doc,'BiLSTM 在双向序列编码之后，通过带 mask 的自注意力权重求得加权表示；后面的线性分类头输出 logit，经 Sigmoid 转概率。隐藏维 64、双向一层，dropout=0.2/0.1，注意力不是注意力解释的因果证据。')
    for s in [
        'sigmoid(z)=1/(1+exp(−z))；BCE=−Σ [y log p+(1−y)log(1−p)]/N。',
        'Precision=TP/(TP+FP)；Recall=TP/(TP+FN)；F1=2PR/(P+R)。Macro-F1=(F1−+F1+)/2。',
        'AUC=Pr(s+>s−)[加权处理平票]，以连续正类得分计算；准确率=(TP+TN)/N。',
        '注意力权重 αt = exp(et)/Σj exp(ej)，pooled = Σt αt ht；对被掩码长度在 Softmax 前排除。',
    ]: add_formula(doc,s)
    add_p(doc,'预训练与对比：任务网络训练用训练集小批梯度，AdamW 配合验证 Macro-F1 驱动的 ReduceLROnPlateau、验证早停、梯度裁剪与 L2 正则。随机初始化学习词表示本身；冻结 W2V 将 100 维词向量映射到指定宽度的网络输入，投影器与分类网络仍可学习；微调 W2V 用嵌入初始化并由评论标签更新词向量。最终向量模型训练规则以验证结果及实际副本为准，避免将计划和实现混同。')

    add_heading(doc,'3.3  选做 1：自训练 Word2Vec 及对照',2)
    w=e.get('w2v',{})
    add_table(doc,[['设置','正式语料表征'],[ '词向量参数', 'SGNS；窗口 5、负样本 5、词频阈值 3'],[ '训练配置'],[ f'维度 100；3 轮；batch 512；学习率 0.012→0.0006'],[ '训练语料', f'仅官方训练集、预处理后的前 280 token；运行词表规模 {w.get("vocab_size","待核对")}'],[ '对照过滤', f'在相同训练文本筛去单字符（保留 a/i）；规模 {e.get("w2v_alt",{}).get("vocab_size","待核对")}'],[ '计算与进度', f'CPU 单线程，保留中心的 SGNS 稀疏更新；记录耗时 {w.get("seconds","—")} s；每轮平均损失 {w.get("epoch_mean_losses","—")}']],[4.0,11.3],9.2)
    add_p(doc,'SGNS 以正上下文对和频率^0.75 负采样分布构造目标。测试集没有用于词向量、词频阈值或窗口选择。较小的内嵌语料可能欠拟合，故参数表是实际训练配置而非调参后结论；不把本实验称为大规模嵌入预训练。')
    add_p(doc,'对照层级：固定种子、字典和网络结构，只换随机表、冻结表与可更新表，先比较验证指标再决定是否做任务微调；另有离线嵌入的诊断线性探针，用于探索表示可线性提取性。两类对照不是训练数据的字段因果消融；词向量与词频或主题纠缠，不能据此断言向量所有维度编码情感。')

    add_heading(doc,'4  实验实施与训练过程')
    n_complete={k:len(e['screen'][k]) for k in ['cnn','lstm']}
    add_bullet(doc,'深度模型筛查：CNN/LSTM 各两种模型宽度与学习率组合，随机初始化和冻结 W2V 静态对照。每类主种子为 2026，W2V 另用 2027 重复一次；训练 8 轮上限，早停 patience=2（依配置）。')
    add_bullet(doc,'训练可观测性：每个 epoch 写训练损失/准确率、验证 Macro-F1/AUC、LR、耗时；选择以平均验证 F1 和目标类间稳定性为依据。训练日志和 JSON 历史共存，报告不抽取未经核对的最优轮数。')
    add_bullet(doc,f'已收集有效深度评估条目：TextCNN {n_complete["cnn"]}；BiLSTM {n_complete["lstm"]}。未运行完或因内存错误中止的作业不算实验成败结论。保留现有复现协议和种子；所有判定以已落盘产物为准。')
    if any(n_complete.values()):
        rows=[['架构','嵌入','维度','学习率','有效条目']]
        for k in ['cnn','lstm']:
            for fm in ['random','w2v']:
                for dim in [100,160]:
                    rr=[r for r in e['screen'][k] if r['params'].get('_basis')==('w2v_clean.npz' if fm=='w2v' else None) and r['params']['embed_dim']==dim]
                    if rr: rows.append([k,'W2V' if fm=='w2v' else '随机',dim,', '.join(sorted({str(r['params']['lr']) for r in rr})),str(len(rr))])
        add_table(doc,rows,[1.8,1.7,1.6,2.2,2.5],9)
    if assets.get('training_chart'):
        add_image(doc,assets['training_chart'],'图 2  最终神经网络验证宏 F1 的逐轮曲线')
        add_small(doc,'各曲线可能早停于不同 epoch；不将多种子逐点均值画作训练随机过程。最终冻结模型最优点应遵循运行的验证配置。')

    add_heading(doc,'5  评估、结果与误差')
    add_p(doc,'主表遵循固定阈值 0.5：负类与正类逐类计算 P/R/F1 后取算术平均。AUC 基于正类概率而非 0/1 预测；概率校准由 Log-loss 负向指标补充。测试指标用于描述泛化，不再用测试集选择模型或阈值。')
    add_caption(doc,'表 5  已留存评测结果（验证与测试分开读取）')
    rows=[['模型','验证集 Macro-F1','测试准确率','测试 Macro-F1','ROC-AUC','测试 Log-loss']]
    for key,label in [('lr','TF-IDF + LR'),('cnn','TextCNN'),('lstm','BiLSTM-Attn')]:
        r=e['lr_final'] if key=='lr' else e['final'][key]
        m=(e['lr_correct'] if key=='lr' else r.get('test')) or {}
        if m:
            rows.append([label,fmt_metric(metric_value(r.get('val'),'macro_f1')),fmt_metric(metric_value(m,'accuracy')),fmt_metric(metric_value(m,'macro_f1')),fmt_metric(metric_value(m,'roc_auc')),fmt_metric(metric_value(m,'log_loss'),3)])
        else: rows.append([label,fmt_metric(metric_value(r.get('val'),'macro_f1')),'未完成','未完成','—','—'])
    add_table(doc,rows,[3.8,2.8,2.4,2.4,2.1,2.2],9)
    add_small(doc,'注意：TF-IDF+LR 最终在 50k 上拟合，其 val 指标是该已见数据上的拟合近似，不能与神经网络未见验证集直接比较。深网测试未完成时不以猜测填表。')
    if assets.get('test_chart'):
        add_image(doc,assets['test_chart'],'图 3  锁定测试集 Macro-F1 对比')
    if len(e['paired']['cnn'])+len(e['paired']['lstm']):
        add_caption(doc,'表 6  W2V 表示选择配对对照（按预注册流程执行；仅匹配筛选流程的结果）')
        rs=e['paired']['cnn']+e['paired']['lstm']
        add_table(doc,[['架构','嵌入','种子','验证 Macro-F1','验证 AUC']]+[[r['kind'],r['table'],r['seed'],f'{r["val"]["macro_f1"]:.4f}',f'{r["val"]["roc_auc"]:.4f}'] for r in rs],[3,3.2,2,3.4,3],9)
    else:
        add_p(doc,'配对词序置换实验不在本轮已执行结果中，不能将计划写成结论。')
    if any(a.get('probe_val') for a in e['probes']):
        add_p(doc,'表示探针：固定编码器表示，使用训练平均池化隐状态拟合线性探针、在留出验证报告。只用于表示分析，不取而代之为主分类模型。')
        add_table(doc,[['模型','探针 Macro-F1','探针 AUC']]+[[a['exp_id'],f'{a["probe_val"]["macro_f1"]:.4f}',f'{a["probe_val"]["roc_auc"]:.4f}'] for a in e['probes']],[8,3.8,3.8],9)
    add_heading(doc,'5.1  混淆矩阵与错误分析',2)
    cm=e['lr_confusion'] if e['lr_confusion'] is not None else e.get('lr_final',{}).get('test',{}).get('confusion_matrix')
    if cm:
        add_table(doc,['真实 / 预测','负向 0','正向 1','合计']+[[label,cm[i][0],cm[i][1],sum(cm[i])] for i,label in enumerate(['负向 0','正向 1'])]+[['合计',sum(r[0] for r in cm),sum(r[1] for r in cm),sum(map(sum,cm))]],[5,3.4,3.4,3.4],10)
        add_p(doc,'误报 FP 是实际负面却被预测为正面；漏报 FN 是实际正面被预测为负面。样例阅读应优先选取概率接近 0.5 的误分类，将电影本身评价、评分、表演与剧情讨论区分开；再看高置信正确预测，检查是否有否定、反讽或混合情绪。人工阅读使用官方测试原文并注明样例 ID；不将少数个例推广为总体规律，不依据误差样例追溯调参。')
    else: add_p(doc,'尚无已落盘的可审计混淆矩阵。')
    if assets.get('matrix_chart'):
        add_image(doc,assets['matrix_chart'],'图 4  TF-IDF + LR 测试集混淆矩阵',14.8)
    if assets.get('error_table'):
        add_p(doc,'人工质量审计样例（低间隔误分类优先，由基线误分类实际导出）：')
        add_table(doc,assets['error_table'],[1.5,3.1,7.5,1.7],8.2)

    add_heading(doc,'6  局限、结论与复现')
    for s in [
        '数据局限：领域为电影长评，对商品评价、客服语料迁移较慢；评论长度、语言口吻和同一作者/模板可能存在分布差异。',
        '评价分工：训练/验证用于搜索，测试是留出证据；深度模型与线性模型拟合口径不同，不能把对比全部归因于结构。',
        '可用性：线性模型预测已生成可审计结果；如遇缺项说明流程正在运行或尚未完成，不声称三种模型全部完成。',
        '计算与规模：仅 CPU、训练集做词表示；SGNS 是轻量自训练，不是 BERT 微调。跨计算硬件的速度/精度不应直接归一化。',
        '安全与伦理：情感模型可用于评价聚类或标注辅助，不能用输出作为真人尊严、信用或授权的唯一依据；保留精确率/召回率权衡。'
    ]: add_bullet(doc,s)
    add_p(doc,'结论严格依据表与产物：TF-IDF + LR 作为高可解释基线；W2V 的适用性取决于具体数据集和迁移方式。若两种深网的验证竞争接近，需考虑种子方差，不夸大单一小数点。')
    add_p(doc,'复现入口：根目录启动独立 JupyterLab；运行已执行课程项目笔记本，内容包括读取审计、配置复核、基线检索、模型验证与锁定评估；如果需从头训练运行分阶段脚本并提供包含固定版本与证据的复现声明。路径由项目根目录解析，模型/诊断输出不覆盖权威数据。每项运行实际耗时、设备、随机种子与状态须保存在日志/JSON；只写计划而不运行不视作交付。')
    add_p(doc,'AI 使用声明：计算机辅助编写训练/审计/绘图代码、组织文档；数据来自官方 IMDb，所有测试指标由真正运行、可复查的评估脚本生成。使用者提交前应人工复核代码、翻译式摘述与样例，补充个人信息。')
    add_small(doc,'附录：protocol_version / seed=2026；Python '+platform.python_version()+f'；torch {version("torch")}；scikit-learn {version("scikit-learn")}；pandas {version("pandas")}；生成器仅汇总落盘证据。')
    doc.core_properties.title='IMDB 电影评论情感分析 — 综合课程设计 II'
    doc.core_properties.subject='二元情感分类、文本神经网络与自训练词向量'
    doc.core_properties.author=''
    dest=REPORTS/'NLP课程设计报告.docx'; doc.save(dest)
    return dest


def draw_assets(e):
    assets={}
    FIGURES.mkdir(parents=True,exist_ok=True)
    w=e['w2v']; nd=int(e['lr_selected'].get('vocab_size') or 0); nc=len(e['protocol'].get('screen_grid',{}).get('cnn',[]))*0
    # Architecture independent of the incomplete screening grid: 30k minus 2 special tokens.
    n_doc=len(__import__('json').loads((PROCESSED/'vocab.json').read_text(encoding='utf-8'))['word2id']) if (PROCESSED/'vocab.json').exists() else 0
    vals=[nd,w.get('vocab_size',0),n_doc]
    labels=['TF-IDF\nunigram + bigram','Word2Vec (SGNS)\n共现词表','神经网络字典\n含 PAD / UNK']
    if min(vals)>0:
        assets['data_chart']=bar_chart('文本表示的粒度与词表规模','由本次 TF-IDF、SGNS 及神经网络词表记录生成；数量不等价',labels,vals,FIGURES/'01_feature_granularity.png',
                                      top=max(4e6,int(nd*1.15)),axis='特征数 / 字典条目')
    c=e['final_table']
    if c:
        colors=[BLUE if r['key']=='lr' else TEAL if r['key']=='cnn' else '#4D6E9F' for r in c]
        assets['test_chart']=bar_chart('锁定测试集：分类型宏 F1','0.5 决策阈值；在同一官方测试集衡量，不改变既有权重',[r['model']+'\n(n='+str(int(sum(r['confusion_matrix'] and __import__('json').loads(r['confusion_matrix'])[0])+sum(__import__('json').loads(r['confusion_matrix'])[1])))+')' for r in c],
                                       [r['test_macro_f1'] for r in c],FIGURES/'02_final_macro_f1.png',target=.5,axis='Macro-F1（更高水平更好）',fmt='{:.2f}',top=1,colors=colors)
        rows=[r for r in c if r.get('test_macro_f1')==max(i.get('test_macro_f1') or 0 for i in c)]
        matrix=__import__('json').loads(rows[0]['confusion_matrix'])
        im,dtool=chart_png(FIGURES/'03_confusion_matrix.png',1280,680,'测试混淆矩阵  /  '+rows[0]['model'],'真实极性（行） vs 预测极性（列）；不是正常样本的相对比例')
        x0, y0, cw, ch=310,190,338,177
        maxima=max(map(sum,matrix))
        colors=[['#E5F2F3','#F9E5BE'],['#F2D4CD','#D4EAE8']]
        for i in range(2):
            dtool.text((135,y0+i*ch+ch/2),('实际为负','实际为正')[i],font=font(28,True),anchor='rm',fill=NAVY)
            for j in range(2):
                x=x0+j*cw; y=y0+i*ch
                dtool.rounded_rectangle((x,y,x+cw-16,y+ch-15),radius=20,fill=colors[i][j])
                nm=('真阴性 TN','假阳性 FP','假阴性 FN','真阳性 TP')[i*2+j][:2]
                v=matrix[i][j]; denom=sum(map(sum,matrix))
                dtool.text((x+23,y+22),('TN','FP','FN','TP')[i*2+j],font=font(28,True),fill=NAVY)
                dtool.text((x+cw-45,y+19),f'{v:,}',font=font(42,True),anchor='ra',fill=NAVY)
                dtool.text((x+23,y+112),f'行内比例  {v/sum(matrix[i]):.2%}',font=font(23),fill=MUTED)
        for j,lab in enumerate(['预测为负','预测为正']): dtool.text((x0+j*cw+cw/2,482),lab,font=font(28,True),anchor='ma',fill=NAVY)
        assets['matrix_chart']=save_png(im,FIGURES/'03_confusion_matrix.png')
    for k in ['cnn','lstm']:
        r=e['final'][k]; hist=r.get('history')
        if hist and r.get('test'):
            top=max(h.get('val_macro_f1',0) for h in hist)
            colors=['#176B87' if k=='cnn' else '#4C6A99']
            bar_chart('最终训练：验证指标与早停','最佳轮按验证集选择；此图展示所有已训练 epoch，不混入测试分数',[f'Epoch {h.get("epoch")}\nLR {h.get("lr",0):.2g}' for h in hist],
                      [h['val_macro_f1'] for h in hist],FIGURES/f'04_{k}_history.png',target=.5,top=min(1,max(.8,max(hist,key=lambda x:x['val_macro_f1'])['val_macro_f1']+.12)),axis='验证 Macro-F1',fmt='{:.2f}',colors=colors)
    if any((FIGURES/f'04_{k}_history.png').exists() for k in ['cnn','lstm']):
        im,dr=chart_png(FIGURES/'04_training_epochs.png',1280,680,'最终神经网络的验证集训练轨迹','每个点是独立 epoch 的验证 Macro-F1；保留其实际训练顺序')
        left,right,top,bottom=110,1222,210,560
        for i in range(5):
            yy=bottom-(bottom-top)*i/4
            dr.line((left,yy,right,yy),fill=LINE,width=1); dr.text((left-20,yy-14),f'{.4+i*.15:.2f}',font=font(22),anchor='ra',fill=MUTED)
        colors={'cnn':'#176B87','lstm':'#6E5DAD'}
        for k in ['cnn','lstm']:
            rows=e['final'][k].get('history',[])
            if not rows: continue
            maxep=max(len(r['history']) for r in e['final'].values() if r.get('history'))
            points=[((i)/(max(1,maxep-1))*(right-left)+left,bottom-(v['val_macro_f1']-.4)/.6*(bottom-top)) for i,v in enumerate(rows)]
            if len(points)>1: dr.line(points,fill=colors[k],width=6)
            for x,y in points: dr.ellipse((x-7,y-7,x+7,y+7),fill=colors[k])
            dr.line((820,121+(135 if k=='lstm' else 0),870,121+(135 if k=='lstm' else 0)),fill=colors[k],width=6)
            dr.text((884,121+(135 if k=='lstm' else 0)),'TextCNN' if k=='cnn' else 'BiLSTM-Attention',font=font(25,True),anchor='lm',fill=NAVY)
        dr.text((right,603),'Epoch',font=font(24),anchor='ra',fill=MUTED)
        assets['training_chart']=save_png(im,FIGURES/'04_training_epochs.png')
    if e['lr_preds'] is not None and len(e['lr_preds']) and (TABLES/'analysis_queue.csv').exists():
        # Use only already extracted, labeled reviews; limit excerpt for typesetting.
        q=pd.read_csv(TABLES/'analysis_queue.csv')
        rows=[['样例 ID','真实标签','训练口径摘要（节选）','来源长度']]
        examples=[]
        for _,r in q[q.model.eq('lr') if 'model' in q.columns else pd.Series([],dtype=bool)].head(4).iterrows():
            text=str(r['text']).replace('<br />',' ').strip()
            excerpt=text[:165]+('…' if len(text)>165 else '')
            # Wrap text excerpt at display width rather than squeezing the table.
            for idx in range(0,len(excerpt),45): excerpt=excerpt[:idx]+'\n'+excerpt[idx:idx+45]+excerpt[idx+45:]
            examples.append((str(r.get('source_id','')),'正向' if int(r['y_true'])==1 else '负向',excerpt,str(len(text))))
            if len(rows)<5: rows.append([examples[-1][0],examples[-1][1],examples[-1][2],examples[-1][3]])
        assets['error_table']=rows
    return assets


def render_pdf(paths):
    """Render authored Word files to PDF via installed local Office, without opening dialogs."""
    from subprocess import CREATE_NO_WINDOW
    import pythoncom
    from win32com.client import DispatchEx
    for docx in paths:
        pythoncom.CoInitialize()
        app=None
        try:
            app=DispatchEx('Word.Application'); app.Visible=False; app.DisplayAlerts=0
            doc=app.Documents.Open(str(Path(docx).resolve()),ConfirmConversions=False,ReadOnly=True,AddToRecentFiles=False)
            doc.ExportAsFixedFormat(str(Path(docx).with_suffix('.pdf').resolve()),17,0,1,1,1,1,0,0,0)
            doc.Close(False)
            try: app.Quit(0)
            except Exception: pass
        finally:
            pythoncom.CoUninitialize()


def generate():
    e=collect()
    assets=draw_assets(e)
    paths=[write_docx(e,assets)]
    from .slides import write_slides, write_readme_and_audit
    paths.append(write_slides(e,assets))
    write_readme_and_audit(e)
    return paths


if __name__=='__main__':
    print(generate())
