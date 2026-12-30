"""Build a focused revised report and a classroom deck from verified v2 evidence.

Run in the document environment with python-pptx / python-docx / Pillow installed.
"""
from __future__ import annotations
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / 'artifacts' / 'v2'
FIG = ROOT / 'results' / 'figures' / 'v2'
OUT = ROOT / 'reports' / 'v2'


def data():
    r = json.loads((V2/'final_comparison.json').read_text(encoding='utf-8'))
    assert len(r) == 5
    return r


def make_deck(path, results):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.shapes import MSO_SHAPE
    import numpy as np
    from PIL import Image

    P = Presentation(); P.slide_width=Inches(13.333); P.slide_height=Inches(7.5)
    blank=P.slide_layouts[6]
    BG='F8FAFC'; INK='142C45'; MUTED='536B80'; TEAL='137A76'; AMBER='A8612B'; NAVY='173E66'; SOFT='E7F1F1'; LINE='D4E0E8'
    FONT='Microsoft YaHei'
    def rgb(h): return RGBColor.from_string(h)
    def box(s,x,y,w,h,fill=None,line=None,radius=False):
        sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
        sh.fill.solid(); sh.fill.fore_color.rgb=rgb(fill or BG)
        if line: sh.line.color.rgb=rgb(line)
        else: sh.line.fill.background()
        if radius: sh.adjustments[0]=0.07
        return sh
    def tx(s,x,y,w,h,content,size=20,color=INK,bold=False,align=PP_ALIGN.LEFT,font=FONT,mt=4):
        tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.clear(); tf.word_wrap=True
        tf.margin_left=tf.margin_right=Inches(.02); tf.margin_top=tf.margin_bottom=Inches(.02)
        for i,ln in enumerate(content.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=ln;p.alignment=align;p.space_after=Pt(mt)
            for r in p.runs: r.font.name=font; r.font.size=Pt(size);r.font.bold=bold; r.font.color.rgb=rgb(color)
            # East-Asian theme font
            from pptx.oxml.xmlchemy import OxmlElement
            ea=OxmlElement('a:ea'); ea.set('typeface',FONT); p.runs[0]._r.get_or_add_rPr().append(ea)
        return tb
    def pic(s,p,x,y,w,h,pw=1.,ph=1.):
        iw,ih=Image.open(p).size; ratio=min(w/iw,h/ih); ww,hh=iw*ratio,ih*ratio; left=x+(w-ww)/2;top=y+(h-hh)/2
        s.shapes.add_picture(str(p),Inches(left),Inches(top),Inches(ww),Inches(hh))
    def base(idx,tag,title,subtitle):
        s=P.slides.add_slide(blank);box(s,0,0,13.333,7.5,BG);box(s,.58,.54,.15,.32,TEAL)
        tx(s,.86,.49,10,.35,tag,13,TEAL,True);tx(s,.66,1.0,12,1,title,35,INK,True)
        tx(s,.70,1.88,11.9,.4,subtitle,16,MUTED)
        box(s,.68,7.01,11.96,.014,LINE);tx(s,.7,7.09,10,.22,'IMDb 电影评论 · 选做 1 自训练 Word2Vec / SGNS',11,MUTED)
        tx(s,11.62,7.07,1.03,.23,f'{idx:02d}',12,NAVY,True,PP_ALIGN.RIGHT)
        return s
    def card(s,x,y,w,h,title,body,fill=None,accent=TEAL,body_size=18):
        box(s,x,y,w,h,fill or 'EEF4F7',radius=True);box(s,x,y+.16,.06,h-.32,accent)
        tx(s,x+.25,y+.18,w-.48,.45,title,23 if body_size>17 else 20,accent,True)
        tx(s,x+.25,y+.82,w-.52,h-.92,body,body_size,INK,mt=8)
    def takeaway(s,text,y=6.14,color=TEAL):
        box(s,.72,y,11.92,.63,SOFT,radius=True);tx(s,.94,y+.11,11.5,.43,text,20,color,True)
    def table_slide(idx,tag,title,subtitle,headers,rows,widths=None,fontsize=17):
        s=base(idx,tag,title,subtitle); cols=len(headers); tab=s.shapes.add_table(len(rows)+1,cols,Inches(.7),Inches(2.54),Inches(11.97),Inches(3.32)).table
        if widths:
            for c,w in zip(tab.columns,widths): c.width=Inches(w)
        for i,row in enumerate([headers]+rows):
            for j,val in enumerate(row):
                c=tab.cell(i,j); c.text=str(val);c.fill.solid();c.fill.fore_color.rgb=rgb(NAVY if i==0 else ('EEF4F7' if i%2 else 'F5F9FA'));c.vertical_anchor=MSO_ANCHOR.MIDDLE
                for p in c.text_frame.paragraphs:
                    p.alignment=PP_ALIGN.CENTER if j>0 else PP_ALIGN.LEFT
                    for r in p.runs:r.font.name=FONT;r.font.size=Pt(fontsize if i else 16);r.font.color.rgb=rgb('FFFFFF' if i==0 else INK);r.font.bold=i==0 or j==0
        return s

    # 01 Cover
    s=P.slides.add_slide(blank);box(s,0,0,13.333,7.5,INK);box(s,0,0,13.333,.14,TEAL)
    tx(s,.8,.84,11,.4,'课程设计 II · 自然语言处理方向',18,'9BD5CE',True)
    tx(s,.76,1.72,11.8,1.4,'从词向量到情感判断',48,'FFFFFF',True)
    tx(s,.8,3.25,11.7,.8,'Word2Vec / SGNS 与 IMDB 电影评论二分类',28,'DFECF4')
    box(s,.81,4.61,4.16,.57,TEAL,radius=True);tx(s,1.05,4.75,3.65,.37,'选做 1｜自训练 Word2Vec 对照',17,'FFFFFF',True)
    tx(s,.82,6.04,7.75,.75,'研究问题：词向量真的改善情感分类了吗？\n主讲：________________　｜　日期：____________',17,'C5D9E8',mt=8)
    tx(s,10.05,5.81,2.52,.82,'5 组冻结表示\n25,000 篇测试评论',20,'F4B276',True,PP_ALIGN.RIGHT,mt=7)
    # 02
    s=base(2,'问题与任务','先用一个可检验的问题定住实验','不把“用了神经网络和词向量”当作结论；比较的是同一任务的输入特征。')
    card(s,.76,2.52,3.76,2.86,'输入','一篇英文影评\n词序、词汇与上下文\n整篇好评或差评',accent=NAVY,body_size=22)
    card(s,4.80,2.52,3.77,2.86,'输出','正面 1 / 负面 0\n评价整篇的观点\n而非单个词语的情感',accent=TEAL,body_size=22)
    card(s,8.83,2.52,3.76,2.86,'对照问题','固定同一任务头\n仅换词向量来源\n随机 vs 本地 vs 自训练',accent=AMBER,body_size=21)
    tx(s,.80,5.65,11.7,.75,'边界：比较的是有限预算下的冻结特征，不是普通词相似度打分。',22,INK,True)
    takeaway(s,'一次种子、三轮：说明本次结果，也说明何时应停止过度解释。',6.19)
    # 03
    table_slide(3,'数据协议','先固定三份集合，再比较特征','IMDB 为平衡二分类；验证从官方训练集按标签分层抽取 10%。',
                ['集合','篇数','正 / 负','本实验用途'],[
                    ['拟合训练','22,500','负 11,250 / 正 11,250','拟合词表与词向量；训练分类头'],
                    ['验证','2,500','负 1,250 / 正 1,250','选择检查点与停止训练'],
                    ['官方测试','25,000','负 12,500 / 正 12,500','所选检查点最终评估'],
                ],[2.1,1.25,2.55,6.05],20)
    takeaway(s,'原始语料有跨集合重复，保留固定切分并披露；不搬运测试样本。',6.08,AMBER)
    # 04
    table_slide(4,'关键词表与表示','两层词表：Word2Vec 与分类器必须对齐','不同来源保留各自语义，但在下游任务中采用相同的 token ID 和规则。',
                ['对象','规模','说明'],[
                   ['英文影评词元','22,500 篇 517 万词元','按训练词语序列计数；保留词频 ≥3 的 29,998 词'],
                   ['共享分类词表','30,000 行','PAD / UNK + 29,998 词；最多取 280 token'],
                   ['本地 Word2Vec','29,727 词行 · 100 维','按词名对齐；新增与特殊词行置零'],
                   ['自训练 SGNS','30,000 行 · 32 维','在 22,500 篇训练文本上训练 3 遍'],
                ],[2.8,3.02,6.12],19)
    takeaway(s,'PAD 与 UNK 不参与池化；冻结词嵌入后仍训练分类头。',6.08)
    # 05
    s=base(5,'方法：自训练 SGNS','语料邻近给出正例，随机抽样给出负例','向量的目标是预测语料中的局部使用关系，不是直接预测电影的好评。')
    for n,x,c in [('1',1.08,NAVY),('2',4.82,TEAL),('3',8.55,AMBER)]:
        box(s,x,2.57,3.72,1.72,'EEF4F7',radius=True);tx(s,x+.2,2.78,.8,.65,n,35,c,True);tx(s,x+.92,2.94,2.55,.68,{'1':'输入 W 的当前向量','2':'共现邻词 → 标签 1','3':'1 或 10 个负样本 → 0'}[n],21,INK,True)
    box(s,.76,4.61,11.79,1.12,NAVY,radius=True);tx(s,.95,4.78,11.4,.71,'−log σ(u_wᵀv_c) − Σⱼ log σ(−u_wᵀv_c̃ⱼ)\n正例与负例的二元 sigmoid 损失求和；W 和独立上下文矩阵 C 训练，输出词向量只用 W。',21,'FFFFFF',mt=4)
    takeaway(s,'同一窗口 5、3 轮、同一种子；k=1 / 10。损失项数不同，绝对值不横比。',6.08)
    # 06 old-paper-like table actual measured
    table_slide(6,'实验设计','五组对照：只替换冻结的词向量输入','统一 MLP(d→32→1)、相同评论集合和训练预算；保留小预算对比的边界。',
                ['组别','向量维度','负样本数','下游预算'],[
                   ['随机初始化 σ=0.50','32','—','最多 3 轮，每轮 22,500 篇'],
                   ['随机初始化 σ=1.00','32','—','最多 3 轮，每轮 22,500 篇'],
                   ['自训练 SGNS','32','1','同上；同一种子与初始化'],
                   ['自训练 SGNS','32','10','同上；同一种子与初始化'],
                   ['本地 Word2Vec','100','—','同上；保持原始尺度'],
                ],[4.24,2.0,2.0,3.7],18)
    tx(s,.76,5.97,11.86,.57,'AdamW：lr 0.003、wd 0.005、batch 64、dropout 0.1；固定表示，验证选宏 F1 最大的一轮。',18,MUTED)
    # 07 result
    s=base(7,'结果一 · 精确对照','修正后的结果：自训练 SGNS 未超过随机基线','下表为审计所选检查点的独立官方测试集指标；准确率不是对单个词分类的准确率。')
    table_slide_cells = s.shapes.add_table(6,6,Inches(.72),Inches(2.62),Inches(11.93),Inches(3.14)).table
    widths=[3.46,1.52,1.63,1.65,1.74,1.93]
    for c,w in zip(table_slide_cells.columns,widths):c.width=Inches(w)
    headers=['冻结表示','入选轮次','验证准确率','测试准确率','测试宏 F1','测试 ROC-AUC']
    rows=[['随机 · σ=0.50','第 1 轮','62.60%','63.38%','0.6338','0.6809'],['随机 · σ=1.00','第 2 轮','62.48%','63.87%','0.6386','0.6860'],['SGNS · k=1','第 2 轮','61.12%','61.44%','0.6131','0.6612'],['SGNS · k=10','第 2 轮','59.96%','57.20%','0.5612','0.6286'],['本地 Word2Vec · 100维','第 3 轮','66.96%','67.48%','0.6741','0.7413']]
    for i,row in enumerate([headers]+rows):
        for j,val in enumerate(row):
            c=table_slide_cells.cell(i,j); c.fill.solid();c.fill.fore_color.rgb=rgb(NAVY if i==0 else ('E7F2EF' if i==4 else ('FFF0E1' if i in [3,4] else 'EEF4F7')));c.text=str(val)
            for p in c.text_frame.paragraphs:
                p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
                for r in p.runs:r.font.name=FONT;r.font.size=Pt(18 if i else 17);r.font.bold=(i==0 or j==0);r.font.color.rgb=rgb('FFFFFF' if i==0 else INK)
    takeaway(s,'结论只覆盖本次：本地 Word2Vec 可作现实基线；新 SGNS 的可行性尚未达到它。',6.05)
    # 08 plot
    s=base(8,'结果二 · 差距与训练','看横条：哪些表示更适应这轮分类','比较差距，不把差异归因于语义质量或预训练语料。')
    pic(s,FIG/'test_accuracy.png',.42,2.08,8.80,4.43)
    card(s,9.26,2.37,3.39,1.39,'本地领先 SGNS','67.48% vs 61.44%\n测试准确率差 6.04 个百分点',fill='E8F2EF',body_size=17)
    card(s,9.26,4.02,3.39,1.49,'负样本从 1 到 10','测试宏 F1 0.6131 → 0.5612\n此预算下反而更差',fill='FFF1E2',accent=AMBER,body_size=16)
    card(s,9.26,5.68,3.39,1.16,'差异解释有限','一个预训练种子\n未做噪声或显著性检验',fill='EEF4F7',accent=NAVY,body_size=16)
    # 09 08 slide plots
    s=base(9,'证据 · 优化与早停','损失下降 ≠ 验证准确率同步提高','五组均确实执行三轮、352 批/轮；选出的最好检查点再用于测试。')
    tre=[[x['train_loss'] for x in r['history']] for r in results]
    table_slide_rows=[['随机 σ=0.50','.6678 → .6426 → .6402','62.60% → 62.44% → 61.76%'],['随机 σ=1.00','.6609 → .6416 → .6402','62.36% → 62.48% → 62.20%'],['SGNS k=1','.6818 → .6629 → .6581','58.72% → 61.12% → 60.84%'],['SGNS k=10','.6919 → .6843 → .6792','59.24% → 59.96% → 57.60%'],['本地 W2V 100维','.6728 → .6233 → .6092','64.88% → 66.24% → 66.96%']]
    for i,r in enumerate(results):
        table_slide_rows[i][1]=' → '.join(f"{e['train_loss']:.4f}" for e in r['history'])
        table_slide_rows[i][2]=' → '.join(f"{e['val']['accuracy']:.2%}" for e in r['history'])
    s2=table_slide(10,'证据 · 每轮训练记录','记录每一次，而非只展示最好的一轮','表内按第 1 → 3 轮列出训练集平均损失和验证集准确率。',['对照','训练平均损失（BCE）','验证准确率'],table_slide_rows,[3.55,3.52,4.90],19)
    takeaway(s,'原始训练值与选中测试值能相互核验；本页没有修改测试反馈或手工拟合。',6.08)
    # 11
    s=base(11,'方法边界','这种比较能支持什么，不能支持什么？','把“可直接使用的工作流”和“需要更强模型来回答的研究问题”分开。')
    card(s,.78,2.53,5.75,2.91,'已经确认','✓ 划分、词表与真负采样流程可重跑\n✓ 三遍训练比初始化有可观测更新\n✓ 冻结向量分类在真实任务上可训练\n✓ 输出指标由存储概率独立复核',fill='EDF5F2',accent=TEAL,body_size=21)
    card(s,6.78,2.53,5.77,2.91,'还不能推出','× 自训练 32 维天然不如外部 100 维\n× k=10 在所有语料上必然更差\n× 只看最近词就解决整体正负情感\n× 一组点估计等于统计显著提升',fill='FFF3E7',accent=AMBER,body_size=21)
    tx(s,.9,5.74,11.65,.59,'对照要非常具体：不同维度、初始化尺度和预训练文本不是同一个“只有训练与否”的干预。',20,MUTED)
    takeaway(s,'下一步先扩下游能力，再判断是否需要更强或更大嵌入。',6.31)
    # 12
    s=base(12,'结果三 · 词向量邻域','查词近邻：上下文信号可观察，但不是分类因果','余弦相似度示例来自训练后的 W；查询自身与特殊词已经排除。')
    tab=s.shapes.add_table(4,3,Inches(.77),Inches(2.53),Inches(11.78),Inches(2.84)).table
    for c,w in zip(tab.columns,[2.2,4.9,4.68]):c.width=Inches(w)
    a=[['查询词','k=1：最近三个词','k=10：最近三个词'],['good','beauty · given · reel','stereotypes · disregarded · great'],['bad','far · computer · liked','actress · every · hygiene'],['funny','careful · agree · everybody','though · interesting · gorcey']]
    for i,row in enumerate(a):
        for j,val in enumerate(row):
            c=tab.cell(i,j);c.fill.solid();c.fill.fore_color.rgb=rgb(NAVY if i==0 else 'EEF4F7');c.text=val
            for p in c.text_frame.paragraphs:
                p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
                for r in p.runs:r.font.name=FONT;r.font.size=Pt(19);r.font.bold=(i==0 or j==0);r.font.color.rgb=rgb('FFFFFF' if i==0 else INK)
    tx(s,.86,5.68,11.7,.68,'这些例子包含邻接词和电影实体，不是全部的同义词；不能据此认定情感极性已经被完整学到。\n未进行同义词集召回或词类比测验，不把少数知名例子当成总体评价。',18,MUTED)
    takeaway(s,'保留可视化，用一致的分类指标下结论。',6.38)
    # 13
    s=base(13,'结果四 · 错误与改进','错误分析要分层：观察、机制、验证','一组单种子模型能定位分析方向，但不能为每种错误自动确定频因。')
    steps=[('01','看信号','原文、真实标签、预测概率、混淆矩阵\n区分低置信、方向错误和标注争议',NAVY),('02','查机制','否定和转折被平均规则稀释\n长评论的局部内容压缩为单一全局均值',TEAL),('03','做干预','先在训练 + 验证上验证删词与长度\n只在新测试评估真正保留的候选修改',AMBER)]
    for i,(n,t,b,c) in enumerate(steps):
        x=.74+i*4.05;box(s,x,2.54,3.77,3.08,'EEF4F7',radius=True);tx(s,x+.21,2.74,.5,.35,n,17,c,True);tx(s,x+.21,3.21,3.35,.44,t,25,c,True);tx(s,x+.21,3.96,3.34,1.35,b,17,INK,mt=7)
    tx(s,.84,5.85,11.72,.91,'改进候选：同一对照下增加训练轮次 → TF-IDF 线性基线 / 双向序列模型 → 使用更合适的语义权重或领域数据。\n始终保留原始协议和独立测试；不把测试误判逐条用来调超参数。',19,INK,mt=7)
    # 14
    s=base(14,'结论与提交','把本次边界讲清，再进入优化','交付不是所有指标越高越好；是问题、证据、结论和下一步一致。')
    takeaway(s,'本地 W2V 100 维 67.48% ｜ 自训练 SGNS 61.44% ｜ 随机 32 维 63.38–63.87%',2.63)
    card(s,.79,3.92,5.71,2.54,'课程任务已覆盖','选做 1：自训练 Word2Vec / SGNS\n数据清洗、词表对齐、特征消融\nJupyter Lab 复现、曲线、指标与案例',accent=TEAL,body_size=21)
    card(s,6.79,3.92,5.71,2.54,'改进优先级','补更充分的下游训练 / 多随机种子\n解决否定与上下文问题\n保留泄漏边界与版本审计，再比较模型',accent=AMBER,body_size=21)
    P.core_properties.title='选做1｜从词向量到情感判断（修复版）'
    P.core_properties.subject='IMDB 电影评论二分类与自训练SGNS对照'
    P.core_properties.author='课程设计'
    P.core_properties.keywords='IMDB;SGNS;Word2Vec;NLP;课程设计'
    path.parent.mkdir(parents=True,exist_ok=True);P.save(path)


def make_doc(path, results):
    # Counts computed from the confirmed split table; document environment does not need parquet.
    counts=[('train',11250,11250),('val',1250,1250),('test',12500,12500)]
    class Locator:
        def __getitem__(self, args):
            split,key=args
            a,b=next((a,b) for s,a,b in counts if s==split)
            if not isinstance(key,str): return {'neg':a,'pos':b,'total':a+b}
            return {'neg':a,'pos':b,'total':a+b}[key]
    class Balance:
        loc=Locator()
    pd_balance=Balance()
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor, Cm
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.section import WD_SECTION
    D=Document(); sect=D.sections[0]; sect.page_width=Cm(21);sect.page_height=Cm(29.7);sect.left_margin=sect.right_margin=Cm(2.1);sect.top_margin=Cm(2.05);sect.bottom_margin=Cm(1.9)
    N='142C45'; T='137A76'; G='526A7C'; L='DBE6EC'
    styles=D.styles
    for name in ['Normal','Body Text']:
        styles[name].font.name='Calibri';styles[name].font.size=Pt(10.5);styles[name].font.color.rgb=RGBColor.from_string(N)
        st=styles[name]._element.get_or_add_rPr(); ff=OxmlElement('w:rFonts');ff.set(qn('w:eastAsia'),'Microsoft YaHei');ff.set(qn('w:ascii'),'Calibri');ff.set(qn('w:hAnsi'),'Calibri');st.append(ff)
        styles[name].paragraph_format.line_spacing=1.25;styles[name].paragraph_format.space_after=Pt(5)
    for name,sz in [('Title',29),('Heading 1',18),('Heading 2',12.5)]:
        styles[name].font.name='Calibri';styles[name].font.size=Pt(sz);styles[name].font.bold=True;styles[name].font.color.rgb=RGBColor.from_string(N if name!='Heading 1' else T)
        styles[name]._element.get_or_add_rPr().append(OxmlElement('w:rFonts'))
        styles[name]._element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft YaHei');styles[name].paragraph_format.space_after=Pt(8);styles[name].paragraph_format.space_before=Pt(16 if name=='Heading 1' else 10)
    def p(s='',size=10.5,b=False,col=N,after=5,keep=False):
        par=D.add_paragraph();par.paragraph_format.space_after=Pt(after);par.paragraph_format.keep_with_next=keep
        r=par.add_run(s);r.font.size=Pt(size);r.font.bold=b;r.font.color.rgb=RGBColor.from_string(col);r.font.name='Calibri';r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'Microsoft YaHei');return par
    def head(s,level=1): return D.add_heading(s,level=level)
    def bullet(s,size=10.5):
        par=D.add_paragraph(style='List Bullet');par.paragraph_format.space_after=Pt(3);r=par.add_run(s);r.font.size=Pt(size);r.font.name='Calibri';r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'Microsoft YaHei');return par
    def note(s):
        cells=D.add_table(rows=1,cols=1); cells.alignment=WD_TABLE_ALIGNMENT.CENTER; c=cells.cell(0,0); c.width=Cm(16.5);c._tc.get_or_add_tcPr().append(OxmlElement('w:shd')); c._tc.tcPr[-1].set(qn('w:fill'),'E8F3F0');c._tc.get_or_add_tcPr().append(OxmlElement('w:tcMar'))
        par=c.paragraphs[0]; r=par.add_run(s);r.font.size=Pt(10.5);r.font.bold=True;r.font.color.rgb=RGBColor.from_string(T);r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'Microsoft YaHei');p('',size=4,after=0);return c
    def table(headers,rows,widths=None,size=9.5):
        t=D.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        for i,r in enumerate([headers]+rows):
            cells=t.rows[0].cells if i==0 else t.add_row().cells
            for j,value in enumerate(r):
                cells[j].width=Cm(widths[j] if widths else 16.0/len(headers));c=cells[j];c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcpr=c._tc.get_or_add_tcPr();sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'183953' if i==0 else ('EFF4F7' if i%2 else 'F8FAFB'));tcpr.append(sh)
                p0=c.paragraphs[0];p0.paragraph_format.space_after=Pt(2);p0.paragraph_format.space_before=Pt(2);p0.paragraph_format.line_spacing=1.1
                if j>0 and len(headers)>2:p0.alignment=WD_ALIGN_PARAGRAPH.CENTER
                rr=p0.add_run(str(value));rr.font.name='Calibri';rr.font.size=Pt(size);rr.font.bold=(i==0);rr.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else N);rr._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'Microsoft YaHei')
        # Mark header adjacency and prevent row splits where practical.
        for row in t.rows:
            trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
        p('',size=3,after=0);return t
    def fig(img,caption,width=15.4):
        D.add_picture(str(FIG/img),width=Cm(width));D.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
        z=p(caption,9,False,G,after=10);z.alignment=WD_ALIGN_PARAGRAPH.CENTER
    # header and footer, dynamic PAGEREF from Word
    h=sect.header.paragraphs[0];h.text='课程设计 II   /   自然语言处理';h.runs[0].font.size=Pt(9);h.runs[0].font.color.rgb=RGBColor.from_string(G)
    f=sect.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.RIGHT;f.add_run('修订版 ·  ')
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE');f._p.append(field)
    p('COURSE PROJECT  /  NLP',9,True,T,after=12)
    D.add_paragraph('自训练 Word2Vec / SGNS 与 IMDB 情感分类',style='Title')
    p('课程设计 II · 自然语言处理方向 · 选做 1 修订实验报告',15,True,N,8)
    p('版本：校正词号、采样协议与任务头后的 v2 结果',10,True,T,10)
    table(['项目','内容'],[['任务与数据','IMDB 电影评论；标签 1 正面、0 负面；官方训练 / 测试各 25,000 篇'],['研究设计','22,500 训练 / 2,500 验证 / 25,000 测试；五组冻结词向量；三轮分类头训练'],['复现环境','Windows · Python 3.13 · PyTorch 2.15.0+cpu · Jupyter Lab / nbclient'],['项目入口','notebooks/选做1_Word2Vec词向量与情感分析.ipynb（已执行保存）；src/clean_embeddings.py'],['核心发现','本地100维Word2Vec高于随机；新训练两组SGNS在本预算下低于随机']],[2.8,13.4],10)
    p('',after=8)
    note('摘要：保留词序号与正负采样机制后，随机32维（σ=0.50 / 1.00）的测试准确率为63.38% / 63.87%；自训练32维SGNS在k=1 / 10时为61.44% / 57.20%；本地预训练100维Word2Vec为67.48%。这是固定一个预训练种子、三轮下游训练的点估计对照，不构成显著性、最优超参数或外部预训练语料优势的证明。')
    head('1　任务、数据与研究边界')
    p('给定一篇英文影评，判断整体情感倾向为正面还是负面。电影、演员、历史评价均可成为文本语境；单个形容词的好与坏不必然代表全文标签。除模型精度外，本项目检查文字特征由什么数据拟合、如何落到下游词向量、怎样避免从测试结果反向选择模型。')
    head('1.1　分层数据与审查',2)
    p('使用 Stanford [1] 的 IMDb Sentiment 语料。固定来自官方训练集的25,000篇进行10%分层验证切分（seed=2026），其余22,500篇做拟合；官方测试25,000篇用于所选检查点的独立测试。验证与测试的词频不用于构建共享词表。下表在评估完成后统计，以核对无标签分布漂移。')
    table(['集合','负例 (0)','正例 (1)','合计','是否拟合/选模'],[[split,str(pd_balance.loc[split,'neg']),str(pd_balance.loc[split,'pos']),str(pd_balance.loc[split,'total']),use] for split,use in [('train','拟合词表、词向量与分类头'),('val','仅用于梯度更新后的早停/选择'),('test','仅评估所选检查点')]],[2.1,1.8,1.8,1.8,8.8],9.5)
    p('上一版审查发现相同评论文本在官方集合中并存：精确原文口径下有123组文本跨集合出现，其中98条测试评论文本重复；同标签文字重复不保证跨标签矛盾。修订保留原划分、披露重复风险，不把测试重复文本迁入训练。不能把这里的测试指标外推到所有外部电影评论。')
    head('1.2　输入口径',2)
    p('使用项目的词元化器，对原文执行小写、缩写形式和标点归一化，再截取最大280个词元。文本按训练/验证/测试固定对应共享词表ID；PAD和UNK不会被当作正文参与平均池化。正文ID不重映射为其他词，长度不足时短序列仍保留真实词号。训练语料用于固定词频、最小频次3和词表规模30,000。')
    head('2　方法：从训练词表到真负采样')
    p('局部语境里中心词与邻近词同现。Skip-gram with Negative Sampling（SGNS）[2] 让符合语料的中心—邻近对得分更高，并让从背景分布抽到的负例得分更低。对正例 c 与负例 c̃₁…c̃ₖ，窗口损失为：')
    p('L = −log σ(u_wᵀv_c) − ∑ⱼ log σ(−u_wᵀv_c̃ⱼ)',11.5,True,T,after=8).alignment=WD_ALIGN_PARAGRAPH.CENTER
    p('共享 32 维输入矩阵 W 和独立上下文矩阵 C，使用带偏置修正的 Adam；学习率按预定进程递减。负例从训练词频的三分之四次方权重（抽中概率 ∝ f^0.75）抽样；邻近词偏移随机取 1 至 5，窗口不跨文档。每模型遍历训练语料 3 遍：k=1 共 4,219 步，k=10 共 8,438 步；两组使用相同语料、窗口与初始权重。k=10 每步计算更多 sigmoid 项，梯度有效样本量也不同；仅凭噪声更小的直觉不足以解释结果，还需控制学习率和计算预算。下游只使用输入矩阵 W 的对应行。')
    head('2.1　历史错误的修正',2)
    p('旧记录混入维度/序号不一致、独立上下文矩阵进入任务网络以及初始化检查点被统计的问题。本修订隔离旧编码对应的分数，以训练语料统一共享词表、在相同真实ID上训练SGNS，并核对张量形状、采样索引、输出概率与训练轮数。最终每组均有3轮、每轮352批的真实优化记录；不以初始化结果替代。先导0步、有0训练轮或改变学习率标记的结果不进入最终表。')
    head('3　下游任务与比较设计')
    p('每个文本对有效 token 的词向量取平均；线性层 d→32，GELU 激活、Dropout(0.1)，再输出一个正类 logit。冻结词向量参数，只更新分类头；AdamW(lr=0.003, weight_decay=0.005)，batch=64，固定训练 3 轮，每轮 352 批，共见 22,500 篇。验证集按宏 F1 选最佳检查点，同分看 ROC-AUC；阈值固定为 0.50。测试只评分每组预选的检查点，不用测试反馈改变训练轮数、阈值或权重。')
    p('冻结分类头参数量为32d+65：32维的2,163、100维的3,265。两者连同静态嵌入的总参数为98,163 / 3,003,265。随机向量有两档初始尺度，固定预设设置，不作按成绩调参。不同表示维度与数值尺度未被完全控制；SGNS与本地W2V保持原尺度。故可比较“这些特征来源怎样支持这个下游头”，不能把两端全解释成只由“有训练/无训练”造成的因果效应。')
    head('3.1　本地 Word2Vec 对齐的局限',2)
    p('已有原训练 Word2Vec 100维按词名匹配共享词表29,727行，新增词与特殊行记为零。它是相对参考；该向量形成于本轮重算共享词表之前，无法从当前产出证明其词频与IDF当年从未包含官方测试文字。因此报告不宣称它完全无泄漏，也不把它的优势作为“外部材料一定更好”的证明。项目同时保留新的无标签训练SGNS流程作为核心可审计实验。')
    head('4　结果：五种词向量表示与训练诊断')
    p('独立官方测试集中的指标如下；图 1 与图 2 来自同一批检查点，另用 sklearn 从保存概率复算指标。各组结果与 50% 二分类参照比较，不能与常数预测基线等同。')
    table(['冻结表示','验证准确率','测试准确率','测试宏F1','测试ROC-AUC'],[[r['label'],f"{r['validation']['accuracy']:.2%}",f"{r['test']['accuracy']:.2%}",f"{r['test']['macro_f1']:.4f}",f"{r['test']['roc_auc']:.4f}"] for r in results],[4.33,2.75,2.75,2.65,3.70],9.7)
    fig('test_accuracy.png','图1　冻结词向量的独立官方测试准确率。表中均为验证选择后的检查点；不代表组间总体分布的置信区间。')
    p('本地100维Word2Vec在本轮轻量下游最高，比两个自训练SGNS分别高6.04与10.28个百分点。32维随机词向量与自训练SGNS之差跨过两组随机尺度和一个训练种子；当前没有证据把这种差异或随机优势泛化成“随机比任何自训练词向量好”。k从1到10让验证与测试宏F1都下降，但两类损失项数量不同；不宜当成一个只改变噪声率的控制实验。')
    p('表 3 保留三轮训练损失和验证准确率。训练损失都下降，不代表验证准确率同步提高，有些组后期反而变差。早停仅按验证集选出对应检查点，再评估独立测试。')
    table(['表示','训练损失 1→2→3轮','验证准确率 1→2→3轮'],[
      ['随机 σ=0.50','0.6678 → 0.6426 → 0.6402','62.60% → 62.44% → 61.76%'],
      ['随机 σ=1.00','0.6609 → 0.6416 → 0.6402','62.36% → 62.48% → 62.20%'],
      ['SGNS k=1','0.6818 → 0.6629 → 0.6581','58.72% → 61.12% → 60.84%'],
      ['SGNS k=10','0.6919 → 0.6843 → 0.6792','59.24% → 59.96% → 57.60%'],
      ['本地 Word2Vec 100维','0.6728 → 0.6233 → 0.6092','64.88% → 66.24% → 66.96%']],[4.5,5.28,6.45],9.7)
    fig('training_curves.png','图2　每轮验证准确率变化。对应训练损失与验证准确率见表 3，作图细节与原始训练历史在已执行 Notebook 中。')
    head('5　词表示质量与错误分析')
    p('用中心词向量间余弦相似度看部分近邻。k=1 的good近邻为beauty、given、reel，bad近邻为far、computer、liked；funny近邻为careful、agree、everybody。这是前后邻接的使用分布相近结构，不等于严格的同义词、反义词识别。k=10 的good近邻有stereotypes、disregarded、great，bad的近邻中也有actress，说明词频/出现语境及实体共现可能很强。并非每一组词都能被人工视为“情感相关”。例子不是通过事先挑选好看邻居的模型选择。')
    p('观察本次 k=1 模型的低置信样本：测试索引 5387（标签 1）为《Mind of Mencia》相关评论，前文有辱骂，结尾有“It\'s A GOOD SHOW”。标点、拼写变化和多个观点叠加，均可能影响 bag-of-embeddings 的表示；没有对照实验，不能只凭好评词断定原标签错误。索引 6069（标签 1）为 The English Patient 影评，正文中含“boring”，后面也出现“favorite”“amazing”“recommend”等褒义线索，适合作为转折、否定和整体观点的边界案例。两例来自实际保存的预测，详见 Notebook 第 4 节，不把局部信号直接外推成总体错误率。')
    p('错误分析按步骤操作：①在测试中查看已保存的k=1 SGNS概率和标签，按配对(t,y,p)取低置信与高置信实例；②回到原文确认是否存在多观点、标点/拼写变化、局部相反评述或数据标签疑点；③不得凭某个错误在当前测试集选规则。可在训练与验证上用删除高权重词、保留转折和固定长度做对照，再以独立测试验收。保留低置信样本是分析动机，不能把未核实的标签争议算作模型错误。细读样例与概率见本 Notebook 第 4 节输出。')
    head('6　选做复盘：改进路径与统一复现')
    p('本轮完成的是自训练 SGNS 的受控对照：统一训练语料和词号、局部上下文与二元真负采样、冻结嵌入后的分类头、同协议测试和词近邻检查。流程可以复跑，但自训练 SGNS 的指标低于两种随机初始化；本地 100 维预训练向量有优势。这证明冻结表示可以支持当前分类头，不证明自训练能单独提升准确率。')
    p('如果继续优化，先补足下游训练预算与多种子，再试保留顺序的 TF-IDF 线性基线、TextCNN 和 BiLSTM，最后比较任务语义加权、词表与正负例比例。始终用验证集决定检查点和超参数、测试只评估一次。在计算允许时回到原始语料重建本地 Word2Vec，以核实其字典来源并避免任何前置流程的测试泄漏。')
    p('复现入口：启动已配置的 Jupyter Lab，打开 notebooks/选做1_Word2Vec词向量与情感分析.ipynb（已执行保存）。笔记本读取审计版参数、检查点概率和官方测试标签，不重训、不写结果；从头运行各单元格即可复现本篇指标。完整重训使用 src/clean_embeddings.py 的明确 CLI 参数，或按同一协议调训练函数并核对实际步数与轮数，避免覆盖已审计参数。词表、预训练嵌入、预测、近邻和图在 artifacts/v2，报告复用图表在 results/figures/v2，正式交付在 reports/v2。')
    head('参考文献')
    p('[1] Maas, A. L. et al. Learning Word Vectors for Sentiment Analysis. ACL, 2011. https://ai.stanford.edu/~amaas/papers/wvSent_acl2011.pdf',9.4,after=3)
    p('[2] Mikolov, T. et al. Distributed Representations of Words and Phrases and their Compositionality. NeurIPS, 2013. https://arxiv.org/abs/1310.4546',9.4,after=3)
    D.core_properties.title='自训练Word2Vec / SGNS 与 IMDB 情感分类（v2修订版）'
    D.core_properties.subject='NLP课程设计选做1：一致词号、真负采样与冻结词向量分类的定量和限制分析'
    D.core_properties.author='课程设计'
    path.parent.mkdir(parents=True,exist_ok=True); D.save(path)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    r=data(); make_deck(OUT/'NLP课程设计答辩_v2.pptx',r); make_doc(OUT/'NLP课程设计报告_v2.docx',r)
    print('Built focused v2 report and deck')
