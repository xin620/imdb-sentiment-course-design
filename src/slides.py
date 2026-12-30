"""Source-driven, editable PPTX. Only completed experiments appear as results."""
from __future__ import annotations
from pathlib import Path
import json
from .common import ROOT, REPORTS, TABLES, METRICS, FIGURES, LOGS, version if False else ROOT
from .report import chart_png, save_png, font, NAVY, PAPER, BLUE, MUTED, TEAL, LINE, AMBER, collect, fmt_metric


def box(slide,x,y,w,h,fill,line=None,radius=True):
    from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
    from pptx.util import Inches
    from pptx.dml.color import RGBColor
    sh=slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE,
                              Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=RGBColor.from_string(fill.lstrip('#'))
    if line:
        sh.line.color.rgb=RGBColor.from_string(line.lstrip('#')); sh.line.width=12000
    else: sh.line.fill.background()
    if radius:
        try: sh.adjustments[0]=0.06
        except Exception: pass
    return sh


def text(s, x, y, w, h, content, *, small=17, color=NAVY, bold=False, align=None, font_name='Microsoft YaHei', line_spacing=1.15, valign=None):
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=sh.text_frame; tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(.01); tf.margin_top=tf.margin_bottom=Inches(.01)
    if valign is not None: tf.vertical_anchor={'center':MSO_ANCHOR.MIDDLE,'bottom':MSO_ANCHOR.BOTTOM}[valign]
    for idx,line in enumerate(content.split('\n')):
        p=tf.paragraphs[0] if idx==0 else tf.add_paragraph()
        p.text=line; p.space_before=Pt(0); p.space_after=Pt(4); p.font.name=font_name
        p.font.size=Pt(small); p.font.bold=bold; p.font.color.rgb=RGBColor.from_string(color.lstrip('#')); p.line_spacing=line_spacing
        if align=='center': p.alignment=PP_ALIGN.CENTER
        elif align=='right': p.alignment=PP_ALIGN.RIGHT
        p.font.name='Microsoft YaHei'
        # Append East Asian font for editable CJK paragraphs.
        from pptx.oxml.xmlchemy import OxmlElement
        rpr=p._p.get_or_add_pPr(); default=rpr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}defRPr')
        if default is not None:
            for tag in ['a:ea','a:latin']: 
                if default.find('{http://schemas.openxmlformats.org/drawingml/2006/main}'+tag.split(':')[1]) is None:
                    el=OxmlElement(tag); el.set('typeface',font_name); default.append(el)
    return sh


def create_slide(prs, number, title, subtitle=''):
    from pptx.util import Inches
    from pptx.dml.color import RGBColor
    s=prs.slides.add_slide(prs.slide_layouts[6])
    bg=s.background.fill; bg.solid(); bg.fore_color.rgb=RGBColor.from_string('FFFFFF')
    box(s,0,0,13.333,.11,'#17324D',radius=False)
    text(s,.57,.23,11.9,.19,'IMDB   /   NLP COURSE PROJECT',small=9,color='#176B87',bold=True)
    text(s,.555,.57,12.18,.58,title,small=28,bold=True)
    if subtitle: text(s,.57,1.18,12,.32,subtitle,small=13,color=MUTED)
    box(s,.57,7.05,12.2,.012,'#DCE5EB',radius=False)
    text(s,.57,7.10,10,.17,'NATURAL LANGUAGE PROCESSING  ·  课程设计 II',small=8,color='#526779')
    text(s,11.58,7.10,.96,.18,f'{number:02d} / 09',small=9,color='#176B87',align='right',bold=True)
    return s


def image(slide, png, x, y, width):
    from pptx.util import Inches
    return slide.shapes.add_picture(str(png), Inches(x), Inches(y), width=Inches(width))


def notes(slide, content):
    slide.notes_slide.notes_text_frame.text=content


def write_slides(e,assets):
    from pptx import Presentation
    from pptx.util import Inches
    REPORTS.mkdir(parents=True,exist_ok=True)
    prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
    # 1 — cover, generous asymmetry, three structural cues.
    s=prs.slides.add_slide(prs.slide_layouts[6])
    box(s,0,0,7.39,7.5,'#17324D',radius=False); box(s,7.39,0,5.94,7.5,'#EDF6F8',radius=False)
    text(s,.65,.50,6.3,.35,'综合课程设计 II  ·  自然语言处理方向',small=15,color='#71D5DF')
    text(s,.61,1.55,6.55,2.30,'IMDB\n电影评论情感分析',small=41,color='FFFFFF',bold=True,line_spacing=1.24)
    box(s,.68,4.83,1.0,.07,'#53C2CC',radius=False)
    text(s,.68,5.12,6.30,.79,'TF-IDF + LR    /    TextCNN\nBiLSTM-Attention   /    Word2Vec',small=17,color='#CFDDE9')
    text(s,.68,6.62,5.6,.27,'选做 1   ·   自训练词向量表征',small=15,color='#FFFFFF')
    text(s,7.87,.70,4.4,.4,'研究路线',small=15,color='#176B87',bold=True)
    for i,(num,lab,desc) in enumerate([('01','词表示','TF-IDF 与 SGNS'),('02','结构','卷积 / 双向序列'),('03','证据','留出验证 / 测试锁定')]):
        yy=1.43+i*1.52
        box(s,7.87,yy,4.49,1.22,'#FFFFFF' if i<2 else '#17324D',line='#A7D5DD',radius=True)
        text(s,8.08,yy+.18,.72,.62,num,small=28,color='#56C4CC' if i==2 else '#176B87',bold=True)
        text(s,8.89,yy+.23,3.22,.36,lab,small=21,color='#FFFFFF' if i==2 else '#17324D',bold=True)
        text(s,8.91,yy+.67,3.18,.32,desc,small=13,color='#C5D7E5' if i==2 else '#526779')
    text(s,7.88,6.64,4.40,.40,'数据：官方 IMDb   /   50,000 条标注长评',small=12,color='#526779')
    notes(s,'围绕三个问题：用哪些文本特征、带来哪些偏差、怎样判定泛化。详细说明见项目报告。')

    # 2 — task snapshot
    a=e['audit']; counts=a.get('counts',{}); total=lambda split: sum(int(counts[str(k)][split]) for k in [0,1])
    s=create_slide(prs,2,'任务与评价协议','两条数据边界：可用于选择模型，和只能评估最终权重')
    n_val=total('val'); n_train=total('train'); n_test=total('test')
    text(s,.65,1.83,6.01,1.6,'从电影的叙事文本中推断整体极性，\n而不是根据电影、演员身份做主观评分。',small=26,bold=True)
    labels=[('训练池',str(n_train)),('训练池中的验证集',str(n_val)),('测试留出',str(n_test))]
    vals=[n_train,n_val,n_test]
    colors=['#176B87','#59B9C4','#6E5DAD']
    for i,(lab,value) in enumerate(labels):
        xx=.64+i*1.98
        text(s,xx,3.58,1.87,1.10,value,small=28,color=colors[i],bold=True)
        text(s,xx,4.60,1.83,.62,lab,small=14,color=NAVY)
        box(s,xx,5.38,1.82,.055,colors[i],radius=False)
    box(s,6.64,1.89,6.10,4.70,'#EDF5F7',line='#B6D7DF')
    text(s,6.91,2.12,5.48,.4,'指标与分工',small=20,color='#17324D',bold=True)
    rows=[('准确率','正确判断数 / 全部样本'),('Macro-F1','负向、正向 F1 等权平均'),('ROC-AUC','仅依赖排序，不依赖固定阈值'),('Log-loss','对过度自信错误加罚')]
    for i,(a1,a2) in enumerate(rows):
        text(s,6.92,2.73+i*.75,1.61,.31,a1,small=16,color='#176B87',bold=True)
        text(s,8.52,2.73+i*.75,3.98,.35,a2,small=14,color='#334B5B')
    text(s,.67,6.40,12.04,.31,'审计：'+str(a.get('crossing_exact_clean_hash','—'))+' 条规范化文本哈希跨划分重复；保留官方集合边界。模型测试分数不用于再选型。',small=12,color=MUTED)
    notes(s,'明确官方训练集被分成训练与验证，官方测试集不参与拟合和早停。不同类别的F1等权平均适合关注两类错误。')

# 3 — representations
    s=create_slide(prs,3,'统一任务，分层表示','TF-IDF 看显式词组；SGNS 看共现；分类网络学习上下文组合')
    box(s,.64,1.75,12.03,1.64,'#17324D')
    text(s,.83,2.13,2.15,.51,'评价文本',small=24,color='#FFFFFF',bold=True)
    text(s,3.08,2.22,1.12,.38,'“电影”',small=20,color='#D0E6EB') if False else None
    for i,(tag,detail) in enumerate([('文本输入','长短不一 / 不同口吻'),('表示层','稀疏计数或学习向量'),('分类输出','正面概率 p ∈ [0,1]')]):
        xx=3.13+i*3.05
        if i: text(s,xx-.36,2.18,.30,.43,'→',small=22,color='#58C4CE')
        text(s,xx,2.04,2.72,.44,tag,small=21,color='#FFFFFF',bold=True)
        text(s,xx,2.64,2.8,.36,detail,small=13,color='#C5D7E5')
    cards=[('TF-IDF + Logistic Regression','词与二元短语 · 显式特征权重','线性分类器适合长评词袋；可检查重要特征。\n无法原生学习词序与新词表示。','#176B87'),
           ('TextCNN','局部 n-gram 组合 · 最大池化','三组卷积宽度聚合不同局部窗口；\n使用训练时学到的词嵌入或词向量。','#167D7F'),
           ('BiLSTM-Attention','顺序更新 · 双向聚合','前向、反向状态包含不同上下文；\n注意力按位置权重汇总，不由人工指定。','#52638F')]
    for i,(title,tag,desc,c) in enumerate(cards):
        xx=.66+i*4.09
        box(s,xx,3.81,3.81,2.80,'#FFFFFF',line='#B8D0DC')
        box(s,xx,3.81,3.81,.08,c,radius=False)
        text(s,xx+.19,4.13,3.42,width:=.29,tag,small=12.5,color=c,bold=True)
        text(s,xx+.19,4.61,3.39,.72,title,small=19,color=NAVY,bold=True)
        text(s,xx+.19,5.41,3.39,.88,desc,small=14,color='#334B5B',line_spacing=1.27)
    notes(s,'TF-IDF单独保留否定not。预处理中的stop-words、词干化和网络切分依据各自方法定义。三层模型不共享完全相同的词表或样本拟合范围。')

# 4 theory and ablations
    s=create_slide(prs,4,'三种结构，三个可检验的问题')
    items=[('01','卷积核','哪些情感词组可以在局部出现？', 'ReLU → 最大池化 → 拼接\n核宽 (3,4,5)；过滤短评不读取填充','#176B87'),
           ('02','门控与注意力','否定和转折是否需要远距离上下文？', 'pack → LSTM(双向) → 掩码注意力\n对字面向量与常数门控保持单列区分','#6E5DAD'),
           ('03','词向量迁移','预训练词表需要冻结还是任务微调？', '静态投影与节点迁移对照\n独立随机表、自训练词表、嵌入微调','#167D7F')]
    for i,(num,title,question,detail,c) in enumerate(items):
        xx=.67+i*4.09
        box(s,xx,1.91,3.79,.77,'#EDF6F8')
        text(s,xx+.15,2.09,2.97,.40,num+'   '+title,small=20,color=c,bold=True)
        text(s,xx+.08,3.03,3.58,.94,question,small=19,color=NAVY,bold=True)
        box(s,xx+.10,4.21,3.50,.03,'#DCE5EB',radius=False)
        text(s,xx+.08,4.53,3.60,.89,detail,small=15,color='#334B5B',line_spacing=1.32)
    text(s,.71,6.37,11.83,.40,'区分三种证据：显式特征能解释什么、结构带来何种比较、词向量和训练样本是否使用了同一数据口径。',small=13,color=MUTED)
    notes(s,'模型比主要是研究结构。数据删除、词序置换与嵌入迁移是不同的操作，应该按操作命名对照。')

# 5 evidence outcomes; renders actual finalized scores only
    s=create_slide(prs,5,'测试证据：只保留已经锁定的权重','先看验证选择，再看独立评估；结果不是调参输入')
    rows=e['final_table']
    if rows:
        metric_keys=[('test_accuracy','准确率'),('test_macro_f1','Macro-F1'),('test_roc_auc','AUC'),('test_log_loss','Log-loss')]
        for i,key in enumerate(metric_keys):
            xx=.66+i*3.06
            box(s,xx,1.79,2.85,1.09,'#EDF6F8',line='#C1D5DF')
            text(s,xx+.19,1.92,2.46,.25,key[1]+'  /  测试',small=13,color='#526779')
            best=max(rows,key=lambda r:r[key[0]] if key[0]!='test_log_loss' else -r[key[0]])
            text(s,xx+.19,2.30,2.45,.37,f'{best[key[0]]:.4f}',small=25,color='#176B87',bold=True)
        x0=.66; widths=[2.62,2.17,2.20,2.17,2.16]; ys=3.27
        headers=['模型']+[m[1] for m in metric_keys]
        rowscolors=['#17324D','#176B87','#6E5DAD','#14696B']
        for j,h in enumerate(headers):
            box(s,x0+sum(widths[:j]),ys,widths[j]-.035,.58,'#17324D',radius=False); text(s,x0+sum(widths[:j])+.11,ys+.16,widths[j]-.20,.29,h,small=15,color='FFFFFF',bold=True)
        for i,r in enumerate(rows):
            for j,(key,_) in enumerate([('model','模型')]+metric_keys):
                value=r['model'] if key=='model' else f'{r[key]:.4f}'
                box(s,x0+sum(widths[:j]),ys+.62+i*.63,widths[j]-.035,.54,'#EDF3F7' if i%2==0 else '#F7FAFC',radius=False)
                text(s,x0+sum(widths[:j])+.15,ys+.62+i*.63+.14,widths[j]-.20,.33,value,small=17,color='#176B87' if key=='test_macro_f1' else '#263F52',bold=(key=='test_macro_f1'))
        text(s,.70,6.32,11.86,.38,'锁定模型权重后一次读取测试标签；表中数值仅作结果描述。验证和测试的不同拟合口径另见报告。',small=13,color=MUTED)
    else:
        text(s,.71,2.47,11.94,.74,'当前无可报告的锁定测试评估。',small=29,color=NAVY,bold=True)
        text(s,.71,3.51,11.8,.80,'先验证方法，再评测最终权重。\n不能将尚未运行的项目写成性能结论。',small=20,color=MUTED)
    notes(s,'优先念实际宏F1，提醒指标并非超过0.8才算交付，也不能拿验证对已见数据拟合的准确率横向排名与神经网络未见验证直接竞争。')

# 6 W2V design
    w=e['w2v']
    s=create_slide(prs,6,'选做 1：用同一 IMDb 语料学习词表示','SGNS 共现训练，以对照实验决定迁移方式')
    text(s,.73,1.76,5.1,.38,'训练信号',small=17,color='#176B87',bold=True)
    text(s,.73,2.31,4.98,1.64,'一个中心词同时对应\n真实邻居与随机负例。',small=27,color=NAVY,bold=True)
    text(s,.73,4.17,5.02,1.17,'上下文窗口：5      负样本：5\n阈值：3              嵌入：100 维',small=17,color=MUTED,line_spacing=1.45)
    box(s,6.26,1.81,6.48,4.75,'#17324D')
    text(s,6.58,2.12,5.86,.37,'已完成的训练设置',small=19,color='#FFFFFF',bold=True)
    stats=[('语料','训练集评论前 280 token'),('平均池特征','向量表维数 '+str(w.get('vocab_size','—'))),('优化','稀疏更新；SGNS 3 个 epoch'),('对照','按相同属性筛去单字符')]
    for i,(k,v) in enumerate(stats):
        text(s,6.58,2.84+i*.76,1.53,.34,k,small=13,color='#71D5DF',bold=True)
        text(s,8.12,2.84+i*.76,4.14,.39,v,small=15,color='#FFFFFF')
    text(s,.74,6.42,11.95,.36,'比较的是任务控制下的迁移；共现结构不直接等于情感极性，词向量训练也没有读取测试标签。',small=13,color=MUTED)
    notes(s,'此页说明已执行的自训练，非下载静态 GloVe 权重。冻结与微调要分别比较并报告小语料召回或过拟合。')

# 7 chart + reading
    s=create_slide(prs,7,'误差形态决定下一步如何验证','开发集用于改进，测试集用于最终报告')
    cw=4.69
    if assets.get('matrix_chart'):
        image(s,assets['matrix_chart'],.66,1.60,cw)
        text(s,.69,4.29,4.58,.3,'TF-IDF + LR：测试混淆矩阵',small=14,color='#526779')
    else:
        text(s,.73,2.3,4.5,1.5,'尚无可绘制的混淆矩阵',small=20,color=MUTED)
    items=[('误报','本质：负面；模型给了高正概率。','需留意反讽、褒义词或作者苛刻但总体积极。'),
           ('漏报','本质：正面；模型给了低正概率。','需留意否定修饰局部线索，及结尾反转。'),
           ('边界样例','接近 0.5 的预测更利于发现可纠正错误。','保留原始 ID 与原文，人工标注原因。')]
    for i,(title,lead,ex) in enumerate(items):
        yy=1.86+i*1.40
        box(s,5.85,yy,.079,.85,'#176B87' if i!=1 else '#B66B17',radius=False)
        text(s,6.14,yy,6.34,.34,title+'    /    '+lead,small=16,color=NAVY,bold=True)
        text(s,6.14,yy+.49,6.25,.38,ex,small=14,color=MUTED)
    if assets.get('test_chart'): image(s,assets['test_chart'],.75,4.47,4.27)
    else:
        box(s,.86,4.64,4.42,1.53,'#EDF6F8'); text(s,1.06,4.91,4.01,.94,'在测试集上只叙述已见误差，\n不追逐样例调参。',small=19,color=NAVY)
    text(s,.73,6.53,12,.28,'误分类优先阅读，再读高置信正确；定性样本用于提出假设，不替代留出评估。',small=12,color=MUTED)
    notes(s,'如果最终三种模型没有全部完成，在第5页标明未完成；误差实例来自已经生成的TFIDF注释队列，不替换其预测为模型的预测。')

# 8 limits and work plan
    s=create_slide(prs,8,'局限与下一步','把结果写成有边界的证据，而不是一张孤立的高分表')
    columns=[('适用域','电影长评；自然语言和标签由作者总体立场定义。\n跨商店评论、短推文或客服场景需重测。','#176B87'),
             ('比较边界','线性最终重拟合与深度验证筛查口径不同。\n小差异上的排序不可只归因于结构升级。','#6E5DAD'),
             ('计算边界','CPU 环境与训练集自训练小语料。\n未将计划中的外部大型预训练迁移写成结果。','#B66B17')]
    for i,(title,detail,c) in enumerate(columns):
        xx=.67+i*4.10
        text(s,xx,1.93,3.71,.53,title,small=23,color=c,bold=True)
        box(s,xx,2.70,3.53,.04,c,radius=False)
        text(s,xx,3.06,3.59,1.48,detail,small=16,color=NAVY,line_spacing=1.38)
    box(s,.70,5.14,12.02,.96,'#EDF6F8',line='#B6D7DF')
    text(s,.90,5.37,11.61,.42,'下一步优先级   /   固定口径 → 审计源码与测试 → 完整模型 → 重跑报告',small=20,color=NAVY,bold=True)
    text(s,.70,6.47,12.00,.31,'复现入口：独立 JupyterLab；保留数据、种子、模型和结果。速度/结果与设备配置一起报告。',small=12,color=MUTED)
    notes(s,'结束时从原理、证据、局限三方面答辩。只在已出现时可称模型完成，否则先关闭训练进程/完成稳定验证后再发布最终数值。')

# 9 closing
    s=create_slide(prs,9,'从词表示，到可复现的判断','三种模型、一个任务、同一组评估指标')
    box(s,.65,1.93,12.04,2.65,'#17324D')
    text(s,.98,2.29,11.31,1.56,'数据边界清楚    /    方法可解释\n结果有留出证据    /    结论不越界',small=30,color='#FFFFFF',bold=True,line_spacing=1.43)
    for i,(k,v) in enumerate([('基线','TF-IDF + LR'),('局部模型','TextCNN'),('序列模型','BiLSTM + Attention'),('选做 1','自训练 Word2Vec')]):
        xx=.72+i*3.10
        text(s,xx,5.01,2.85,.31,k,small=12,color='#176B87',bold=True)
        text(s,xx,5.43,2.89,.46,v,small=18,color=NAVY,bold=True)
    text(s,.79,6.31,11.61,.40,'感谢聆听  ·  欢迎交流',small=17,color=MUTED)
    notes(s,'展示可编辑幻灯片和课程项目笔记本。将真实测试指标放在第5页，避免在封面列预定成绩。')
    path=REPORTS/'NLP课程设计答辩.pptx'; prs.save(path); return path


def write_readme_and_audit(e):
    rows=[['模型','测试 Accuracy','测试 Macro-F1','测试 ROC-AUC','测试 Log-loss']]
    for r in e['final_table']: rows.append([r['model'],f'{r["test_accuracy"]:.4f}',f'{r["test_macro_f1"]:.4f}',f'{r["test_roc_auc"]:.4f}',f'{r["test_log_loss"]:.4f}'])
    import pandas as pd
    path=TABLES/'benchmark.md'
    if not path.exists():
        TABLES.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows[1:],columns=rows[0]).to_csv(TABLES/'benchmark.csv',index=False)
        path.write_text('# 已完成的独立测试评估\n\n'+'\n'.join('| '+' | '.join(r)+' |' for r in rows[::1]),encoding='utf-8')
    audit={'report_generated':__import__('datetime').datetime.now().isoformat(timespec='seconds'),'complete_screen_records':{k:len(v) for k,v in e['screen'].items()},
           'final_receipt':bool(e['receipt']),'final_metrics_present':list(e['final_table']),'test_samples':len(e['lr_preds']) if e['lr_preds'] is not None else 0,
           'note':'汇总仅采用已保存的指标、实验日志和预测文件；不把未完成的模型臆造为成功。'}
    import json
    (LOGS/'report_evidence.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
