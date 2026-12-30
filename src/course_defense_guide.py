"""Build the Chinese defense handbook as a standalone Word document."""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'IMDB电影评论情感分类_答辩详解.docx'
FIG = ROOT / 'results' / 'figures'
V = json.loads((ROOT / 'artifacts/v3/results.json').read_text(encoding='utf-8'))
R = V['results']
REPO = 'https://github.com/xin620/imdb-sentiment-course-design'
INK = '182B3A'; TEAL = '087F8C'; ORANGE = 'D96738'; MUTED = '415C69'
BORDER = 'D6E1E6'; PALE = 'F0F6F8'; PALEBLUE = 'E6F2F4'; PALEORANGE = 'FBEDE6'; WHITE = 'FFFFFF'


def rgb(h): return RGBColor.from_string(h)


def get(kind, emb):
    return next(r for r in R if r['kind'] == kind and r['embedding'] == emb)


def pct(x, nd=2): return f'{100*x:.{nd}f}%'


def shade_para(paragraph, fill):
    ppr = paragraph._p.get_or_add_pPr()
    old = ppr.find(qn('w:shd'))
    if old is not None: ppr.remove(old)
    shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); ppr.append(shd)


def para_border(paragraph, color=TEAL, sz=20, left=True, bottom=False):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn('w:pBdr'))
    if pbdr is None:
        pbdr = OxmlElement('w:pBdr'); ppr.append(pbdr)
    if left:
        e = OxmlElement('w:left'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:space'), '10'); e.set(qn('w:color'), color); pbdr.append(e)
    if bottom:
        e = OxmlElement('w:bottom'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:space'), '4'); e.set(qn('w:color'), color); pbdr.append(e)


def set_run(r, size=None, color=None, bold=None, italic=None, font='Calibri', east='微软雅黑'):
    if size is not None: r.font.size = Pt(size)
    if color is not None: r.font.color.rgb = rgb(color)
    if bold is not None: r.font.bold = bold
    if italic is not None: r.font.italic = italic
    r.font.name = font
    rpr = r._element.get_or_add_rPr(); rf = rpr.get_or_add_rFonts(); rf.set(qn('w:eastAsia'), east)
    return r


def add_field(paragraph, instr, size=8, color=MUTED):
    r = paragraph.add_run(); set_run(r, size, color)
    fld = OxmlElement('w:fldChar'); fld.set(qn('w:fldCharType'), 'begin'); r._r.append(fld)
    r2 = paragraph.add_run(); set_run(r2, size, color)
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = instr; r2._r.append(it)
    r3 = paragraph.add_run(); set_run(r3, size, color)
    fld2 = OxmlElement('w:fldChar'); fld2.set(qn('w:fldCharType'), 'end'); r3._r.append(fld2)


def add_hyperlink(paragraph, text, url, size=10.0, color=TEAL):
    rid = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement('w:hyperlink'); link.set(qn('r:id'), rid)
    run = OxmlElement('w:r'); rpr = OxmlElement('w:rPr')
    rf = OxmlElement('w:rFonts'); rf.set(qn('w:ascii'), 'Calibri'); rf.set(qn('w:hAnsi'), 'Calibri'); rf.set(qn('w:eastAsia'), '微软雅黑'); rpr.append(rf)
    c = OxmlElement('w:color'); c.set(qn('w:val'), color); rpr.append(c)
    u = OxmlElement('w:u'); u.set(qn('w:val'), 'single'); rpr.append(u)
    sz = OxmlElement('w:sz'); sz.set(qn('w:val'), str(int(size * 2))); rpr.append(sz)
    run.append(rpr)
    t = OxmlElement('w:t'); t.text = text; t.set(qn('xml:space'), 'preserve'); run.append(t)
    link.append(run); paragraph._p.append(link)
    return link


def page_setup(d):
    sec = d.sections[0]
    sec.page_width = Inches(8.27); sec.page_height = Inches(11.69)
    sec.top_margin = Inches(.78); sec.bottom_margin = Inches(.70)
    sec.left_margin = Inches(.82); sec.right_margin = Inches(.82)
    sec.header_distance = Inches(.30); sec.footer_distance = Inches(.30)
    sec.different_first_page_header_footer = True
    h = sec.header.paragraphs[0]; h.text = ''
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = h.add_run('IMDB 电影评论情感分类  /  答辩详解'); set_run(r, 8.2, TEAL, True)
    r2 = h.add_run('                                       项目实现手册 · v3'); set_run(r2, 8.2, MUTED)
    para_border(h, BORDER, 5, left=False, bottom=True)
    f = sec.footer.paragraphs[0]; f.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = f.add_run('IMDB · 答辩详解    |    '); set_run(r, 8.2, MUTED)
    add_field(f, 'PAGE', 8.2, MUTED)
    return sec


def doc_styles(d):
    st = d.styles['Normal']
    st.font.name = 'Calibri'; st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    pf = st.paragraph_format; pf.space_after = Pt(6); pf.line_spacing = 1.26
    for name, size, color, before, after in [('Heading 1', 19, INK, 10, 10), ('Heading 2', 13, TEAL, 12, 5), ('Heading 3', 11.2, INK, 9, 3)]:
        h = d.styles[name]; h.font.name = 'Calibri'; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = rgb(color)
        h.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        h.paragraph_format.space_before = Pt(before); h.paragraph_format.space_after = Pt(after); h.paragraph_format.keep_with_next = True


def p(d, text='', lead=None, size=None, color=None, italic=False, after=None):
    t = d.add_paragraph(style='Normal')
    if lead:
        r = t.add_run(lead); set_run(r, size, TEAL, True, italic)
    r = t.add_run(text); set_run(r, size, color, None, italic)
    if after is not None: t.paragraph_format.space_after = Pt(after)
    return t


def rich(d, pieces, style='Normal'):
    """A paragraph from (text, {bold/color/size}) runs."""
    t = d.add_paragraph(style=style)
    for text, opts in pieces:
        r = t.add_run(text); set_run(r, opts.get('size'), opts.get('color'), opts.get('bold'))
    return t


def bullet(d, text, lead=None, level=0, after=4):
    t = d.add_paragraph(style='List Bullet' if level == 0 else 'List Bullet 2')
    t.paragraph_format.space_after = Pt(after)
    if lead:
        r = t.add_run(lead); set_run(r, None, TEAL, True)
    r = t.add_run(text); set_run(r)
    return t


def numbered(d, text, lead=None):
    prev = d.paragraphs[-1]._p if d.paragraphs else None
    prev_n = int(prev.get(qn('w:manualNum'), '0')) if prev is not None else 0
    n = prev_n + 1 if prev_n else 1
    t = d.add_paragraph(style='Normal'); t.paragraph_format.space_after = Pt(4)
    t._p.set(qn('w:manualNum'), str(n))
    t.paragraph_format.left_indent = Inches(.25); t.paragraph_format.first_line_indent = Inches(-.23)
    r = t.add_run(f'{n}. '); set_run(r, None, TEAL, True)
    if lead:
        r = t.add_run(lead); set_run(r, None, TEAL, True)
    r = t.add_run(text); set_run(r); return t


def h1(d, kicker, title, intro=None):
    # Start each chapter on a fresh page for a handbook-like rhythm.
    k = d.add_paragraph(); k.paragraph_format.space_after = Pt(2)
    k.paragraph_format.page_break_before = True
    r = k.add_run(kicker); set_run(r, 8.5, ORANGE, True)
    h = d.add_heading(title, level=1)
    para_border(h, ORANGE, 16, left=False, bottom=True)
    h.paragraph_format.space_after = Pt(9)
    if intro:
        t = p(d, intro, size=10.5, color=MUTED)
        t.paragraph_format.space_after = Pt(9)
    return h


def h2(d, text): return d.add_heading(text, level=2)


def h3(d, text): return d.add_heading(text, level=3)


def callout(d, title, text, kind='tip'):
    color, fill = TEAL, PALE
    if kind == 'warn': color, fill = ORANGE, PALEORANGE
    elif kind == 'dark': color, fill = WHITE, INK
    t = d.add_paragraph(); t.paragraph_format.left_indent = Inches(.08); t.paragraph_format.right_indent = Inches(.05)
    t.paragraph_format.space_before = Pt(3); t.paragraph_format.space_after = Pt(7); t.paragraph_format.line_spacing = 1.2
    t.paragraph_format.keep_together = True
    shade_para(t, fill); para_border(t, color, 22)
    r = t.add_run(title + '\n'); set_run(r, 8.6 if kind != 'dark' else 8.3, color if kind != 'dark' else '9FDDE2', True)
    r2 = t.add_run(text); set_run(r2, 9.4 if kind != 'dark' else 9.7, INK if kind != 'dark' else WHITE)
    return t


def note(d, text):
    t = d.add_paragraph(); t.paragraph_format.space_after = Pt(8)
    r = t.add_run(text); set_run(r, 8.6, MUTED)
    return t


def divider(d, text=None):
    t = d.add_paragraph(); t.paragraph_format.space_before = Pt(2); t.paragraph_format.space_after = Pt(8)
    para_border(t, BORDER, 8, left=False, bottom=True)
    if text:
        r = t.add_run(text); set_run(r, 8.4, TEAL, True)
    return t


def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.find(qn('w:shd'))
    if shd is None:
        shd = OxmlElement('w:shd'); tcPr.append(shd)
    shd.set(qn('w:fill'), fill)


def set_cell_margins(cell, top=45, bottom=45, left=70, right=70):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = tcPr.first_child_found_in('w:tcMar')
    if mar is None:
        mar = OxmlElement('w:tcMar'); tcPr.append(mar)
    for n, v in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        e = OxmlElement('w:' + n); e.set(qn('w:w'), str(v)); e.set(qn('w:type'), 'dxa'); mar.append(e)


def set_table_borders(t, color=BORDER, sz=4):
    tblPr = t._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        el = OxmlElement('w:' + edge); el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), str(sz)); el.set(qn('w:space'), '0'); el.set(qn('w:color'), color); b.append(el)
    tblPr.append(b)


def table(d, headers, rows, widths=None, font=8.8, first_col_bold=False, header_fill=INK, zebra=True, align_last_right=False):
    t = d.add_table(rows=1, cols=len(headers)); t.autofit = False; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t)
    for c, x in zip(t.rows[0].cells, headers):
        c.text = str(x); shade_cell(c, header_fill)
    for row in rows:
        cells = t.add_row().cells
        for c, x in zip(cells, row): c.text = str(x)
    trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement('w:tblHeader'); th.set(qn('w:val'), 'true'); trPr.append(th)
    for j, row in enumerate(t.rows):
        if widths:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
        for i, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            if j > 0 and zebra: shade_cell(cell, PALE if j % 2 == 0 else WHITE)
            for para in cell.paragraphs:
                para.paragraph_format.space_before = Pt(0); para.paragraph_format.space_after = Pt(0); para.paragraph_format.line_spacing = 1.13
                if align_last_right and i == len(row.cells) - 1: para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                for run in para.runs:
                    set_run(run, font, WHITE if j == 0 else INK, j == 0 or (first_col_bold and i == 0))
    d.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def code_block(d, code, source, size=7.45):
    cap = d.add_paragraph(); cap.paragraph_format.space_before = Pt(6); cap.paragraph_format.space_after = Pt(2); cap.paragraph_format.keep_with_next = True
    r = cap.add_run(source); set_run(r, 8.2, TEAL, True)
    lines = code.strip('\n').splitlines()
    t = d.add_paragraph(); t.paragraph_format.space_before = Pt(0); t.paragraph_format.space_after = Pt(7)
    t.paragraph_format.line_spacing = 1.0; t.paragraph_format.left_indent = Inches(.07); t.paragraph_format.right_indent = Inches(.02)
    shade_para(t, 'F3F7F9'); para_border(t, TEAL, 10)
    for i, line in enumerate(lines):
        r = t.add_run(line)
        if i < len(lines) - 1: r.add_break()
        set_run(r, size, INK, False, False, 'Consolas', '微软雅黑')
    return t


def source_lines(rel, start, end):
    lines = (ROOT / rel).read_text(encoding='utf-8').splitlines()
    return '\n'.join(lines[start - 1:end])


def figure(d, path, caption, width=6.55):
    t = d.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER; t.paragraph_format.space_after = Pt(3); t.paragraph_format.keep_with_next = True
    t.add_run().add_picture(str(path), width=Inches(width))
    c = d.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.paragraph_format.space_after = Pt(9)
    r = c.add_run(caption); set_run(r, 8.4, MUTED)
    return c


def cover(d):
    # Cover is made from whole-paragraph shading and generous white space, no fragile shapes.
    for _ in range(3): d.add_paragraph()
    k = d.add_paragraph(); r = k.add_run('自然语言处理 · 课程设计 II'); set_run(r, 11, TEAL, True)
    k.paragraph_format.space_after = Pt(17)
    t = d.add_paragraph(); r = t.add_run('IMDB 电影评论'); set_run(r, 32, INK, True); t.paragraph_format.space_after = Pt(0); t.paragraph_format.line_spacing = 1.0
    t2 = d.add_paragraph(); r = t2.add_run('情感分类'); set_run(r, 40, INK, True); t2.paragraph_format.space_after = Pt(12); t2.paragraph_format.line_spacing = 1.0
    rule = d.add_paragraph(); para_border(rule, TEAL, 26, left=False, bottom=True); rule.paragraph_format.space_after = Pt(15)
    sub = d.add_paragraph(); r = sub.add_run('答辩详解'); set_run(r, 31, TEAL, True); sub.paragraph_format.space_after = Pt(3)
    tag = d.add_paragraph(); r = tag.add_run('项目全貌 · 实现过程 · 源码导读 · 网络结构 · 答辩问答'); set_run(r, 11.2, MUTED); tag.paragraph_format.space_after = Pt(30)

    q = d.add_paragraph(); q.paragraph_format.left_indent = Inches(.02); q.paragraph_format.right_indent = Inches(.02); q.paragraph_format.space_after = Pt(8)
    shade_para(q, INK); para_border(q, ORANGE, 28)
    r = q.add_run('先讲清问题，再讲清模型；'); set_run(r, 16, WHITE, True)
    r = q.add_run('先守住协议，再解释数字。'); set_run(r, 16, WHITE, True)
    q.paragraph_format.line_spacing = 1.65

    d.add_paragraph().paragraph_format.space_after = Pt(45)
    meta = d.add_paragraph(); r = meta.add_run('最终口径：v3   |   Python 3.13 · CPU-only PyCharm/conda 环境'); set_run(r, 9.2, MUTED)
    meta2 = d.add_paragraph(); r = meta2.add_run('公开仓库  '); set_run(r, 9.2, MUTED, True); add_hyperlink(meta2, REPO, REPO, 9.2)
    meta2.paragraph_format.space_after = Pt(6)
    d.add_page_break()


def reading_guide(d):
    d.add_heading('开始答辩前，先读这两页', level=1)
    para_border(d.paragraphs[-1], ORANGE, 16, left=False, bottom=True)
    p(d, '这不是把实验报告再抄一遍。实验报告回答“做了什么、得到什么”，本手册回答三件事：代码为什么这样写、网络内部发生了什么、老师追问时怎样用证据回答。', size=11)
    callout(d, '一句话主线', '在固定划分的 IMDB 二分类任务中，用 TF-IDF + 逻辑回归建立强基线，再以同一共享词表的冻结词向量训练 TextCNN 与带注意力池化的 BiLSTM；最后用“随机初始化 / 本地历史 Word2Vec / 仅训练文本自训练 SGNS”做输入对照，并如实报告干净自训练没有带来增益。', 'dark')

    h2(d, '阅读地图')
    table(d, ['路线', '建议阅读', '读完获得什么'], [
        ['① 十分钟速览', '第 1、10 章 + 第 11 章 Q01–Q08', '能在 2 分钟内讲完项目，不在开场暴露口径错误。'],
        ['② 吃透实现', '第 2–8 章', '数据、两个网络、训练循环、SGNS、误差分析都能追到代码与产物。'],
        ['③ 对着源码讲', '第 9 章 + 附录 B 索引', '按函数和数据形状解释实现，不被“这段在干嘛”问住。'],
        ['④ 上台前热身', '第 10 章 + 第 11 章 + 第 12 章', '有讲稿、时间分配、题库和现场演示 check-list。'],
    ], [1.05, 2.05, 3.22], font=8.9)

    h2(d, '先校准 6 个口径')
    table(d, ['容易说错的说法', '答辩时应该这样说'], [
        ['“TF-IDF 验证准确率 99.60%，这是独立验证成绩。”', '99.60% 是最终模型在并入训练后的验证子集上的拟合内准确率；独立泛化看官方 test 的 89.23%。'],
        ['“Word2Vec 预训练把效果提高到了 72.62%。”', '本地历史 Word2Vec 的语料含 train/val/test 全文，只作诊断参照；不能当作隔离测试的预训练收益。'],
        ['“自训练 SGNS 用了情感标签。”', 'SGNS 只用 22,500 条训练原文的中心词—上下文共现，不读取任何标签；情感标签只用于下游分类训练。'],
        ['“TextCNN 一定比 BiLSTM 好。”', '在本固定协议、单种子、两个 epoch 下，随机输入的 TextCNN test 81.27% 高于 BiLSTM 69.71%；这是条件内观察，不是架构定论。'],
        ['“注意力权重证明模型理解了情感。”', '这里只有句子级加权池化，没有保存或分析注意力热图，不做因果或人类语义层面的解释。'],
        ['“TF-IDF 保留了大小写。”', '分词统一先转小写；“保留”的是词内撇号和数字，以及子词/二元组的部分形态。TfidfVectorizer 的 lowercase=False 只是不再重复做一次小写转换。'],
    ], [2.48, 3.86], font=8.6)

    h2(d, '资料优先级与图中标记')
    p(d, '遇到文档之间表述不一致，按以下顺序回答：最终源码与 artifacts/v3 冻结核验结果 ＞ 本答辩详解 ＞ 既有报告与 PPT。历史日志、旧配置和早期 Notebook 只作过程记录，不覆盖 v3 指标。')
    note(d, '版本提示：configs/protocol.json 混有早期筛选字段（如 embedding 学习率 0.012、共享阶段 8 epoch 等）；TF-IDF 最终特征数以 selection.json 的 314,733 为准。某些归档 note 中的 44,643 是 train-only 搜索时的旧特征数，不是最终重拟合模型。正文只使用经 final artifacts 核对的数值。')
    bullet(d, '带“图”编号的是结构示意或流程示意，目的是帮助讲解，不是实验曲线；实验图会明确标作结果图。', '图中标记：')
    bullet(d, '“验证”列若非特别注明，均指用于选择检查点的 2,500 条 val；神经网络的 test 分数来自同一冻结检查点。', '列口径：')
    bullet(d, '百分数保留两位小数，AUC 与 F1 保留四位；所有 0.5 阈值预测均用 p ≥ 0.5 判为正面。', '数字格式：')


def ch1(d):
    h1(d, '01 / ANSWER FIRST', '先把项目讲清楚', '答辩不是逐行念代码。先用一条主线建立共识：数据怎样隔离、模型怎样比较、结论停在哪个边界。')
    h2(d, '1.1  30 秒版本')
    callout(d, '如果老师问“你做了什么”', '我在固定的 IMDb 影评划分上完成二分类情感分析：先做 TF-IDF + 逻辑回归强基线，再在冻结词向量上训练 TextCNN 和带注意力池化的 BiLSTM，并比较随机初始化、本地历史 Word2Vec、以及仅用训练文本自训练的 SGNS 三种 100 维输入。选择只使用验证集，配置冻结后才打开 25,000 条官方测试集；最终 TF-IDF + LR test 89.23%，TextCNN 81.27%，BiLSTM 69.71%，干净自训练没有带来增益，负结果也完整保留。')
    p(d, '讲述顺序建议是“问题 → 数据与隔离 → 三组模型 → 三种输入 → 结论与边界”。不要一开口就报 99.60%，更不要把本地 Word2Vec 的成绩说成干净预训练收益。')

    h2(d, '1.2  项目目标与完成内容')
    bullet(d, '把英文影评判为负面 0 / 正面 1，预测概率 p = P(y = 1 | x)。标签来自官方情感目录，不把评分、作者或其他元信息当特征。', '任务：')
    bullet(d, '固定 train 22,500 / val 2,500 / test 25,000；不用测试集拟合词表、TF-IDF、网络、SGNS 或超参数。', '协议：')
    bullet(d, 'TF-IDF + 逻辑回归、TextCNN、BiLSTM；后两者共享相同的词索引和 100 维输入维度，主实验冻结词向量，只训练下游网络。', '模型：')
    bullet(d, '随机初始化；本地历史 Word2Vec（诊断）；仅训练语料自训练 SGNS（严格对照）。同一网络在三种输入下独立重训。', '输入对照：')
    bullet(d, '可追溯的 JSON 指标与逐行概率、混淆矩阵、误判案例、已执行 Notebook、报告、9 页答辩 PPT 与本手册。', '交付：')

    h2(d, '1.3  一图看完整实现')
    figure(d, FIG / 'defense' / 'pipeline.png', '图 1  从数据到证据的流程。阶段 ④ 的反馈只回到验证集，测试集只在配置与检查点冻结后进入阶段 ⑤。', 6.55)
    p(d, '流程里最重要的是两条边界：第一，TF-IDF 的搜索阶段只在 22,500 条训练文本上拟合；第二，神经网络的超参数、学习率、检查点只由 2,500 条验证集决定。测试集在这两件事完成前都不出现。')

    h2(d, '1.4  结果总览：只列 7 个独立条件')
    table(d, ['模型 / 输入', 'Test Acc', 'Macro-F1', 'ROC-AUC', '定位'], [
        ['TF-IDF + 逻辑回归', '89.23%', '0.8923', '0.9577', '强基线'],
        ['TextCNN · 随机', '81.27%', '0.8126', '0.8971', '主对照'],
        ['BiLSTM · 随机', '69.71%', '0.6968', '0.7682', '主对照'],
        ['TextCNN · 本地 w2v', '81.10%', '0.8102', '0.9025', '仅诊断'],
        ['BiLSTM · 本地 w2v', '72.62%', '0.7257', '0.8017', '仅诊断'],
        ['TextCNN · 自训练 SGNS', '63.48%', '0.6279', '0.7001', '严格负结果'],
        ['BiLSTM · 自训练 SGNS', '57.99%', '0.5799', '0.6114', '严格负结果'],
    ], [2.02, .92, .98, .98, 1.44], font=8.8)
    note(d, '数据取自 artifacts/v3/results.json。JSON 为了兼容主表与输入对照两个视图，将随机初始化的结果重复存为 9 条记录；数值完全相同，独立训练条件仍是 1 个基线 + 2 个架构 × 3 种输入 = 7 个。不要将它们说成 9 次独立实验。')
    callout(d, '项目的“亮点”不是 89.23% 本身', '亮点是完整证据链：固定划分、仅验证选型、输入对照实验、泄漏检查、负结果保留、每行概率和可重跑 Notebook。这个判断也决定了老师若追问“创新点在哪”时该怎么回答。', 'tip')


def ch2(d):
    h1(d, '02 / DATA & PROTOCOL', '任务、数据与防泄漏协议', '这一章回答“数据从哪里来、怎样进入模型、为什么可信”。答辩中绝大多数尖锐问题都落在数据边界上。')
    h2(d, '2.1  数据从哪里来，三个集合各做什么')
    p(d, '数据集是 Stanford IMDB Large Movie Review Dataset（通常称 IMDb 影评数据集），每篇是较长的英文影评，官方按正负情感给出标签。本项目使用已经固定划分并审计的 data/processed/imdb_split.parquet；这是官方划分的课程内再切分，不是重新从 50,000 条里随机抽。')
    table(d, ['集合', '数量', '标签 0 / 1', '在本项目中的唯一职责'], [
        ['train 训练', '22,500', '各 11,250', '拟合共享词表、TF-IDF 搜索向量器、自训练 SGNS、神经网络权重'],
        ['val 验证', '2,500', '各 1,250', '只为 TF-IDF 网格、学习率与检查点提供选择依据'],
        ['test 测试', '25,000', '各 12,500', '配置与权重冻结后，计算最终泛化指标；不回流'],
    ], [1.15, .77, 1.03, 3.40], font=8.8)
    p(d, '三集合都恰好 50/50 正负。这样 Accuracy 不会被类别失衡“虚高”；但项目仍同时报告 Macro-F1、ROC-AUC 与 LogLoss，避免只看一个数字。')

    h2(d, '2.2  两条文本预处理路径')
    p(d, '同一个原始评论文本会进入不同模型。用同一条 token 序列做两种输入并不等于预处理完全一致；项目保留了各自合理的处理方式，并在解释时主动交代差异。')
    table(d, ['环节', 'TF-IDF + LR 路径', '词向量 / 神经网络路径'], [
        ['清洗', 'clean_text：把转义引号还原，去 HTML 标签，把连续空白压成一个空格', '同样基于清洗后的文本；再按词表映射为 id'],
        ['大小写', '统一转小写', '统一转小写'],
        ['切分规则', 'tokenize()：正则保留词内撇号和数字，如 don\'t、isn\'t', 'word2vec_tokenize()：n\'t → not，\'s/\'re/\'ve/\'ll/\'d/\'m → 空格分隔，再按字母数字切'],
        ['停用词', 'TfidfVectorizer(stop_words=\'english\') 移除英语停用词', '不显式移除；共享词表保留高频功能词，但会限定规模'],
        ['表示结果', '稀疏 TF-IDF 向量，1–2 gram', '30000 词表内的 token id 序列（PAD=0，UNK=1）'],
    ], [.82, 2.76, 2.78], font=8.45)
    note(d, '因此不能说“两种模型的文本预处理完全相同”。词向量路径会展开缩略和否定形式，而 TF-IDF 路径保留词内撇号并删停用词。这提醒我们：基线、随机向量和预训练向量是不同实验设置，不能把所有差值都归因于“网络结构”。')
    code_block(d, source_lines('src/common.py', 61, 74), 'src/common.py：61–74  文本清洗与两种分词', 7.9)

    h2(d, '2.3  共享词表与序列长度')
    table(d, ['项目', '取值 / 事实', '含义'], [
        ['共享词表大小', '30,000', '由 22,500 条训练文本建立，fit_docs = 22500'],
        ['特殊 token', '0 = <pad>，1 = <unk>', 'PAD 表示补齐位置；UNK 表示词表外词'],
        ['词向量维度', '100', '随机、本地 w2v、自训练 SGNS 三种输入同维同槽位'],
        ['原始序列裁剪', '最多 280 个 token', '在 artifacts/v2/*_words.json 中已固定'],
        ['TextCNN 上限', '280 token', '保留完整裁剪前缀'],
        ['BiLSTM 上限', '220 token', '比 CNN 更短，以节省序列训练时间；这是预先约定的协议'],
        ['训练序列长度', '平均约 185 token，中位约 175；p90 接近上限', '批量执行时按当前 batch 的最长前缀动态补齐，而非全语料恒定 280 / 220'],
    ], [1.38, 2.02, 2.92], font=8.6)
    p(d, '“同一 vocab”保证了词 id i 在三种向量表里指向同一个词，比较差异时可以归因于向量值本身，而不是词索引不同。词表只使用训练文本，是因为 words() 会断言 shared_vocabulary.json 的 fit_docs == 22500。')

    h2(d, '2.4  重复文本审计：为什么主表仍是完整 test')
    p(d, '固定划分中，原始文本存在逐字符完全相同的重复。项目没有偷偷删除测试行，而是先保证评估分母固定，再做一个描述性的 sensitivity check。对 clean_text 之前的原始文本做精确匹配，结果如下。')
    table(d, ['审计项', '数量', '准确定义'], [
        ['官方 test 总数', '25,000', '最终主指标的固定分母'],
        ['test 中与其他文本完全重复的行', '315', '其中：123 条同时出现在 train/val（114 条匹配 train、9 条匹配 val）；192 条只在 test 内与其他行重复'],
        ['unseen 主干子集', '24,685', '= 25,000 − 315；排除任何跨集或测试内重复的原文字符串'],
    ], [2.24, .78, 3.28], font=8.6)
    table(d, ['主模型（随机初始化）', '完整 test Acc', 'unseen Acc', '差异'], [
        ['TF-IDF + LR', '89.23%', '89.23%', '约 0.00 个百分点'],
        ['TextCNN', '81.27%', '81.28%', '+0.01 个百分点'],
        ['BiLSTM', '69.71%', '69.66%', '−0.05 个百分点'],
    ], [2.28, 1.42, 1.22, 1.38], font=8.8)
    p(d, '正确解释：unseen 是同一批冻结预测试验的一个子集，不是新的独立测试集，也没有用它重新训练、调参或改阈值。315 / 25,000 = 1.26%，差异很小，说明结论方向不由这 1.26% 的重复行主导；但不能由此宣称“完全无数据泄漏”或“已经严格盲测”。')
    callout(d, '如果老师追问：既然发现重复，为什么不删掉重训？', '删除与重训会让最终测试分母和模型都发生变化，相当于根据 test 的数据质量信息重新设计实验。项目选择保留官方划分与全量测试作为主报告，并额外给出 unseen 子集核对。若作为后续研究，应先在训练前固定去重规则、重新划分后才能重新报告。', 'warn')

    h2(d, '2.5  防泄漏协议：每个拟合动作都问三句')
    table(d, ['动作', '只用 train？', '可以用 val？', '可以用 test？'], [
        ['建共享词表 / 生成词 id', '是（22500）', '否', '否'],
        ['自训练 SGNS 的中心/上下文与负采样分布', '是（train_words.json）', '否', '否'],
        ['TF-IDF 搜索向量器 + 选 gram/C', '是：拟合 train，评估 val', '只读评估', '否'],
        ['TF-IDF 锁定配置后的最终向量器与 LR', '重拟合时并入 val', '并入拟合是既定协议', '否'],
        ['TextCNN / BiLSTM 梯度更新', '是', '只用于每个 epoch 后评估', '否'],
        ['选择学习率 / best checkpoint', '不依据 test', '是：宏 F1，平手看参数对数损失', '否'],
        ['计算最终 Acc / F1 / AUC / 混淆矩阵', '不用于选择', '训练后锁存；不用于选择', '配置冻结后才读'],
        ['错误案例与词近邻分析', '定性阅读原文', '可作描述', '只用于报告解读，不回改模型'],
    ], [2.4, 1.28, 1.44, 1.12], font=8.25)
    p(d, '最容易混淆的是 TF-IDF 的最终重拟合：超参数先由 train 选、val 评分，配置锁定后把 val 并入训练是回归模型的最终拟合设计；因此它的验证分数不再独立。神经网络的检查点本身是在 val 上选的，所以 val 也不是独立的 test；主比较统一看锁存的官方 test。')
    callout(d, '记住一句答辩话术', '“验证集参与选择，测试集只参与验收；如果模型再次根据测试集改动，它就不再是测试集。”', 'dark')


def ch3(d):
    h1(d, '03 / IMPLEMENTATION MAP', '工程实现：文件、数据流与运行入口', '把项目当作一条可复核的生产线，而不是几个零散脚本。下面这张地图帮助你在现场快速定位任何一个数字或代码。')
    h2(d, '3.1  源文件职责速查')
    table(d, ['文件', '核心职责', '关键入口 / 产物'], [
        ['src/common.py', '路径、种子、清洗、两种分词', 'seed_everything / clean_text / tokenize / word2vec_tokenize'],
        ['src/course_study.py', '最终 v3 的 LR、网络定义、向量加载、CNN/LSTM 训练与评估', 'python -m src.course_study lr|cnn|lstm --spec …'],
        ['src/course_selfsup.py', '仅训练文本上的小型 SGNS 自监督向量训练', 'python -m src.course_selfsup 3 5'],
        ['src/course_results.py', '从冻结结果聚合 7 条件、画 ROC/条形图、生成 Notebok 所需数据', 'python -m src.course_results'],
        ['src/course_notebook.py / notebooks/*.ipynb', '已执行 Notebook 的生成与一致性检查', 'python -m src.course_notebook --execute'],
        ['src/course_report.py', '重建 Word 实验报告与 9 页答辩 PPT', 'python -m src.course_report'],
        ['src/course_defense_figures.py / 本脚本', '答辩用示意图与这本 Word 手册', 'python -m src.course_defense_guide'],
        ['artifacts/v3/', '训练结果、预测数组、混淆矩阵、冻结模型、审计记录', 'results.json / tfidf/ / cnn/ / lstm/ / audit.json'],
    ], [1.58, 2.54, 2.22], font=8.25)
    note(d, '仓库中另有早期 word2vec.py、models.py、network.py 等历史代码与对应旧 Notebook；它们属于前序版本，不与 v3 的 100 维实验混用。答辩时只讲 course_* 最终链路，避免把旧代码的参数带进主结果。')

    h2(d, '3.2  一次全流程更新了什么')
    numbered(d, '用 artifact/v2 的 imdb_split.parquet 与 words.json 固定文本划分、原始标签、共享词表与 token id；框架不重新抓数据。', '读取与断言。')
    numbered(d, 'TF-IDF 搜索保存 8 个 gram×C 配置、每配置 3 个种子；选定 1–2 gram、C = 4 后，在 train+val 上重拟合最终向量器与分类器。', '拟合基线。')
    numbered(d, '对 random、w2v100、sgns 三种 spec 分别构造同一槽位的 30,000×100 词向量；TextCNN 和 BiLSTM 各自训练，每个网络比较学习率 0.001 与 0.002、最多 2 个 epoch。', '训练神经网络。')
    numbered(d, '每个 epoch 在 val 上预测、记录宏 F1 与 LogLoss；同一学习率内保留更好检查点，再在两个学习率之间选验证宏 F1 更高者。', '验证选型。')
    numbered(d, '加载冻结检查点，在固定 test 上 batch_predict，保存 25,000 个概率及标签；summary() 生成全部指标与混淆矩阵。', '锁存评估。')
    numbered(d, 'course_results.py 聚合指标、计算 unseen 子集、配对正确/错误计数、生成图与 Notebook；报告与 PPT 从相同结果读取。', '聚合与展示。')

    h2(d, '3.3  环境与最小运行命令')
    table(d, ['场景', '命令（项目根目录 PowerShell）', '是否需要重训'], [
        ['启动 JupyterLab 查看', 'python -m jupyter lab notebooks/IMDB课程设计_完整复现.ipynb', '否；已保存输出，Run All 是冻结产物推理与一致性检查'],
        ['无界面复核 Notebook', 'python -m src.course_notebook --execute', '否；记录为 12 个 code cell 全部完成、0 error'],
        ['运行自动测试', 'python -m pytest -q', '否；当前为 6 passed'],
        ['聚合与重画图', 'python -m src.course_results', '否；从 frozen artifacts 派生'],
        ['重建报告/PPT', 'python -m src.course_report', '否'],
        ['从头训练 SGNS', 'python -m src.course_selfsup 3 5', '是；只写自训练向量产物'],
        ['重训一个网络', 'python -m src.course_study cnn --spec random', '是；会写对应目录，现场演示建议不要临时重训'],
    ], [1.36, 3.20, 1.76], font=8.1)
    note(d, '环境：Windows / Python 3.13.2 / CPU-only PyTorch 2.15.0、scikit-learn 1.9.1，完整依赖见 requirements.txt。建议新建独立 venv；仓库遗留 .venv 勿直接用于运行。所有 seed 固定为 2026，CPU 单线程用于网络训练，w2v/SGNS 训练使用 4 线程。')
    callout(d, '现场演示顺序建议', '先打开 README 看 7 条件速览与两处口径提醒 → 打开 Notebook 顶部看数据形状 → 展示 main metrics/混淆矩阵 → 展示一行原始 test 文本和对应概率/标签 → 最后回到 artifacts/v3/results.json。不要现场跑完整训练，CPU 会浪费时间且可能改写冻结产物。', 'tip')


def ch4(d):
    h1(d, '04 / STRONG BASELINE', 'TF-IDF + 逻辑回归：先做出强基线', '高维稀疏词特征在文本分类里往往很强。把基线做好，才有资格讨论深度模型有没有价值。')
    h2(d, '4.1  为什么先做这个基线')
    bullet(d, '情感通常由“good / terrible / waste of time / not worth”等局部词或组合强烈指示，线性模型配 TF-IDF 就能给出很强的信号。')
    bullet(d, 'TF-IDF + LR 可解释、训练快、参数量与特征数清楚；它可以告诉我们“任务本身有多难”，防止用两个弱网络的对比自我满足。')
    bullet(d, '如果深度模型比不过基线，不能隐藏基线；正确做法是报告差距并分析原因。最终 TF-IDF test 89.23%，高于两个随机输入深度网络，这是项目的重要结论。')

    h2(d, '4.2  数学含义与关键超参数')
    p(d, 'TF-IDF 把每篇评论变成稀疏向量：词 t 在文档 d 的权重通常写成 tf(t,d) × idf(t)。项目启用 sublinear_tf，词频增长被对数压缩；idf 让“到处都出现的词”权重降低。')
    p(d, '逻辑回归对加权后的特征 z = wᵀx + b 输出 p = sigmoid(z) = 1 / (1 + e^(−z))。C 是正则强度的倒数：C 越大，正则越弱，模型越愿意迎合训练集。', '预测规则：')
    table(d, ['设置', '最终值与代码', '作用'], [
        ['ngram_range', '搜索 1-gram 与 1–2 gram；最终 (1, 2)', '捕获 unigram 与相邻二元组，如 not good、waste time'],
        ['C', '搜索 0.5、1、2、4；最终 C = 4', '正则强度倒数；值越大越弱正则'],
        ['lowercase / token_pattern', 'lowercase=False 仅避免再转小写；自定义 tokenize(text) 已 text.lower()；token_pattern=None', '实际是小写化后保留英文词、数字和词内撇号'],
        ['stop_words', "'english'", '移除英语停用词；注意与词向量路径不同'],
        ['min_df=2，max_df=0.98', '两个最终/搜索都用同一设置', '去掉训练中只出现一次的词和覆盖 >98% 文档的极高频词'],
        ['sublinear_tf=True，dtype=float32', '启用 1+ln(tf) 的压缩；减少内存', '让反复出现但非停用词的词不会线性压垮特征'],
        ['solver / max_iter', 'lbfgs / 1600', '凸优化，确保线性模型充分收敛'],
        ['最终拟合行数', '25,000 = 22,500 train + 2,500 val', '配置锁定后的最终重拟合；不把 test 放入'],
        ['最终特征数', '314,733', '最终 train+val 上拟合得到的活跃特征数（以 selection.json 为准）'],
    ], [1.38, 2.10, 2.84], font=8.25)

    h2(d, '4.3  搜索与重拟合：一个数字为什么有两种含义')
    numbered(d, '对两个 gram 设置分别在 22,500 条 train 上 fit_transform；对 val 只 transform，不拟合词表或 IDF。')
    numbered(d, '每个配置 C 用 3 个随机种子训练 LogisticRegression；记录每次 val 的 Accuracy、Macro-F1、AUC、LogLoss；取三个 seed 的 val Macro-F1 均值排名。')
    numbered(d, '选平均验证 Macro-F1 最高的配置；若平手选更小的 C。结果：gram=(1,2)，C=4。（搜索期间训练集拟合活跃特征约为 44,643。）')
    numbered(d, '锁定配置后，向量器与分类器一起在 train+val 的 25,000 条上重拟合；特征数变为 314,733。此时原 val 子集已成为拟合数据的一部分。')
    numbered(d, '用最终冻结模型对官方 test 做 transform 与 predict_proba；最终主指标为 89.23% accuracy。')
    callout(d, '99.60% 与 89.23% 的区别', '99.60%：最终选定向量器+分类器在并入训练的 2,500 条 val 子集上的 in-sample accuracy，不能当作独立验证成绩。\n99.37%：同样在完整 25,000 条拟合数据上的 in-sample accuracy。\n89.23%：冻结最终模型后，官方 25,000 条 test 上的 out-of-sample accuracy —— 对外报告主指标。', 'warn')
    p(d, '为什么会存在最终重拟合？搜索时用 train 拟合来比较泛化，是模型选择；配置锁定后利用所有已标注开发数据（train+val）重新估计最终模型，是常见的训练最大化利用。关键前提是此动作在碰 test 之前已经写进协议，且 val 不再被当作独立成绩引用。')

    h2(d, '4.4  基线的准确结果与混淆矩阵')
    lr = R[0]
    cm = lr['test']['confusion_matrix']
    table(d, ['评估集合', '具体口径', 'Acc', 'Macro-F1', 'ROC-AUC'], [
        ['val 子集', '最终模型拟合内（in-sample），不是独立验证', '99.60%', '≈0.9960', '≈0.9998'],
        ['train+val 全体', '最终模型拟合内诊断', '99.37%', '≈0.9937', '≈0.9997'],
        ['官方 test', '最终模型冻结后，唯一的主泛化报告', '89.23%', '0.8923', '0.9577'],
    ], [1.33, 2.63, .78, 1.0, .95], font=8.7)
    table(d, ['confusion_matrix（行=真实标签，列=预测）', '预测 0 负面', '预测 1 正面'], [
        ['真实 0 负面', f'TN = {cm[0][0]:,}', f'FP = {cm[0][1]:,}'],
        ['真实 1 正面', f'FN = {cm[1][0]:,}', f'TP = {cm[1][1]:,}'],
    ], [2.38, 1.98, 1.98], font=9.0)
    p(d, '由矩阵可复核：Acc=(11146+11161)/25000=89.23%。准确率、阈值与混淆矩阵都必须和逐行概率数组一致，这是后续审计的基本检查。')

    h2(d, '4.5  为什么强，以及它暴露了什么')
    bullet(d, '英文影评中的情感词与短语有明显的线性可分信号；314,733 个稀疏特征给了模型很大的表达空间，逻辑回归配合正则仍能泛化到 89% 左右。', '词袋本身的强：')
    bullet(d, '如 not good、waste time 这种组合可由 1–2 gram 部分捕获；长评论的全局语义、转折和评价对象则超出简单 bag-of-words 的能力。', 'n-gram 有局部组合：')
    bullet(d, '99.37% 拟合内 vs 89.23% test 存在约 10 个百分点差距，说明高维模型能记住训练词汇但未必泛化；因此模型选择必须看独立 test。', '差距说明泛化问题：')
    bullet(d, '线性模型难以表示语序、长依赖、双重否定和“前肯定后否定”的整体框架，这正是后续 TextCNN / BiLSTM 的动机。', '为什么还要神经网络：')


def ch5(d):
    h1(d, '05 / SEQUENCE MODELS', '两个序列网络：先看输入，再看结构', 'TextCNN 与 BiLSTM 使用同一个共享词表和同一组 100 维冻结向量。比较网络时只换结构，不偷偷换词表或输入维度。')
    h2(d, '5.1  共享前门：SequenceModel 与冻结查表')
    p(d, '输入 x 是 int64 的 token id 矩阵 [B,L]，先经 nn.Embedding(30000,100,padding_idx=0) 查表，得到 [B,L,100]。初始化时把 vector_table 的 NumPy 矩阵 copy 到 embedding.weight，然后 requires_grad_(not freeze)。主实验 freeze=True，意味着查表权重只读；反向传播可以经过它，但不会更新词向量。')
    table(d, ['共享项', '取值 / 代码', '答辩要点'], [
        ['词表', '30,000，PAD=0、UNK=1', '由训练文本建立；三种输入同槽位同词'],
        ['输入维度', '100', '随机 / 本地 w2v / SGNS 都 100，才能归因输入表示差异'],
        ['向量冻结', 'embedding.weight.requires_grad=False', '词向量参数 3,000,000 个；改变输入≠微调向量'],
        ['随机初始化', 'N(0, 0.05²)，PAD/UNK 行置 0；seed 2026', '同维同初始分布；随机基线不含语义先验'],
        ['序列上限', 'CNN 280；BiLSTM 220', '评论文本较长，截断会丢尾部；BiLSTM 更短以控制耗时'],
        ['损失', 'BCEWithLogitsLoss；输出 logit，推理 sigmoid', '数值更稳定；预测正面当 p ≥ 0.5'],
        ['优化器', 'AdamW(lr 0.001 或 0.002, weight_decay=1e-4)', '只更新 requires_grad=True 的参数'],
        ['训练', 'batch 64，最多 2 epoch；梯度范数裁剪 1', '固定种子、CPU 单线程、同样选型规则'],
    ], [1.05, 2.70, 2.57], font=8.3)
    note(d, '“冻结词向量”回答的是表示学习是否受益；不是声称模型端到端 fine-tune。项目另有历史 end2end 支持入口（lstm 的 trainable_embedding），但本手册所有主数均来自冻结输入。')

    h2(d, '5.2  TextCNN：三路局部卷积 + 全局最大池化')
    figure(d, FIG / 'defense' / 'textcnn.png', '图 2  TextCNN 结构示意。三路卷积各 64 个滤波器，经 ReLU 与全句最大池化后拼接成 192 维。', 6.55)
    h3(d, '前向形状与公式')
    p(d, '查表后 H∈R^(B×L×100)。把每条样本按实际有效长度 l 取前缀 H_l，转成 [1,100,l] 送入三路一维卷积；卷积核在“嵌入维 × token 位置”上滑动，每个核宽度 100、窗口大小 k∈{3,4,5}。')
    p(d, '对窗口 k、通道 c 和位置 t：z_(k,c,t) = ReLU(Σ_{j=1..k} Σ_{d=1..100} H_(t+j−1,d) · W_(k,c,j,d) + b_(k,c))。之后 m_(k,c) = max_{1≤t≤l−k+1} z_(k,c,t)，再把三路各 64 个标量拼成 192 维：g = [m_3; m_4; m_5]。最后 g 经 Dropout(0.3)，再 Linear(192→1) 得到 logit；分类时 σ(logit) 得正类概率。')
    table(d, ['部件', '形状 / 配置', '参数量与作用'], [
        ['Conv1d k=3', '100→64，kernel 3，padding 1，bias', '100×3×64+64 = 19,264；捕获 3-gram 局部模式'],
        ['Conv1d k=4', '100→64，kernel 4，padding 2，bias', '100×4×64+64 = 25,664；4-gram 局部模式'],
        ['Conv1d k=5', '100→64，kernel 5，padding 2，bias', '100×5×64+64 = 32,064；5-gram 局部模式'],
        ['ReLU + 全局 max', '每个特征图取整个有效序列最大值', '无参数；同一 k 通道位置不敏感，保留最强烈响应'],
        ['拼接', '64 × 3 = 192 维句子向量', '多尺度局部证据的拼接'],
        ['Dropout + 输出层', 'Dropout 0.3；Linear 192→1', '192×1+1=193；最终只有一个 logit'],
        ['可训练合计', '三路卷积 + 分类头', '76,992 + 193 = 77,185'],
        ['冻结词向量', '30,000×100', '3,000,000 个只读参数，不计入可训练量'],
    ], [1.20, 2.18, 2.94], font=8.35)
    p(d, '为什么要三路窗口？小窗口更像词组合（如 not good），大窗口捕获更长短语；最大池化保留“最有反应的局部证据”，不要求这些证据相邻。它比 RNN 更易并行，训练稳定；但全局池化会丢弃位置关系，对“前半肯定、后半转折”的长评论不敏感。')
    h3(d, '源码里两个不能跳过的细节')
    code_block(d, source_lines('src/course_study.py', 161, 169), 'src/course_study.py：161–169  只按有效长度卷积，避免 PAD 漏入', 7.15)
    bullet(d, 'padding=k//2 使同长度卷积输出尺寸一致，便于按通道做 max。真正前向时又把每条样本截到实际有效长度 row[:length]，防止短句右侧的 PAD 被卷积最大值或特征图污染。', '长度屏蔽：')
    bullet(d, 'torch.stack(out) 得 [B,192]，self.out(self.drop(...)).squeeze(-1) 返回 [B]；模型不包含 sigmoid，因为训练直接吃 logit。推理时 batch_predict 才 sigmoid。', '形状核对：')
    callout(d, '为什么 CNN 往往更稳（只在本实验语境）？', '在本地 CPU、单种子、最多 2 epoch、长文本裁剪的预算内，TextCNN 的局部 n-gram 归纳偏置更容易优化；BiLSTM 需要跨时间步传播梯度，且本实现没有用 pack_padded_sequence，长 PAD 会稀释有效信号。不能据此断言“CNN 永远优于 LSTM”。', 'tip')


def ch6_lstm(d):
    # This is still chapter 5 physically; it is a separate helper only for manageable source patches.
    h1(d, '05 / BILSTM + ATTENTION', 'BiLSTM：双向上下文 + 加性注意力池化', '把句子看成 220 个位置的序列。每个位置先得到 64 维前向与 64 维后向状态，再用可学习的注意力权重汇总成一个句子向量。')
    figure(d, FIG / 'defense' / 'bilstm_attention.png', '图 3  BiLSTM 与注意力池化结构。先做各自位置的上下文编码，再对真实 token 做 masked softmax 加权求和。', 6.55)
    h2(d, '5.3  第一步：双向 LSTM 得到位置表示')
    p(d, 'Embedding 输出 [B,L,100]；nn.LSTM(input_size=100, hidden_size=64, num_layers=1, bidirectional=True, batch_first=True) 的前向隐藏状态 h→_t∈R^64 从左向右读，后向 h←_t∈R^64 从右向左读。每个位置拼接 h_t = [h→_t ; h←_t] ∈ R^128。')
    p(d, '每个方向的单层 LSTM 用标准门控：f_t=σ(W_f x_t+U_f h_{t−1}+b_f) 是遗忘门，i_t 是输入门，o_t 是输出门，c_t=f_t⊙c_{t−1}+i_t⊙tanh(W_c x_t+U_c h_{t−1}+b_c)，h_t=o_t⊙tanh(c_t)。门控让模型保留前文信息或忘掉无关信息；情感判断同时需要左向和右向上下文。')
    p(d, '源码用 h*mask.unsqueeze(-1) 先把 PAD 位置清零，LSTM 后再次 z=z*mask 清掉 PAD 输出。mask 是 [B,L] 的布尔矩阵：列号 < 每条样本有效长度才为 True。')

    h2(d, '5.4  第二步：注意力为什么比简单平均更有表达力')
    p(d, '令 z_t∈R^128 为第 t 个位置的 BiLSTM 状态。加性注意力头是一个线性层：e_t = wᵀ z_t + b，其中 w∈R^128、b∈R。得分经 PAD 屏蔽（把无效位置填 −1e9），再沿长度做 softmax：α_t = exp(e_t) / Σ_j exp(e_j)，得到每条样本的 α∈R^L 权重分布。句向量 c = Σ_t α_t z_t ∈ R^128。')
    p(d, '最后 c 经 Dropout(0.1) 与 Linear(128→1) 得到 logit。α_t 的可训练性意味着模型能学习给情感证据更大的权重；它不是“人类可读的解释”，本项目也没有输出或可视化逐词权重热图。')
    code_block(d, source_lines('src/course_study.py', 170, 177), 'src/course_study.py：170–177  mask、masked softmax 与加权求和', 7.15)

    h2(d, '5.5  参数量与关键设置')
    table(d, ['部件', '计算', '参数量'], [
        ['双向单层 LSTM', '每方向每门：100×64 + 64×64 + 64 + 64；4 门 × 2 方向', '84,992'],
        ['注意力打分 Linear', '128×1 + 1', '129'],
        ['输出 Linear', '128×1 + 1', '129'],
        ['可训练合计', '84,992 + 129 + 129', '85,250'],
        ['冻结词向量', '30,000×100', '3,000,000（只读）'],
    ], [1.35, 4.25, 1.0], font=8.8)
    table(d, ['设置', '取值', '说明'], [
        ['embedding_dim', '100', '冻结查表，输入同词表'],
        ['hidden_size', '64 每方向，拼成 128', '单层、bidirectional=True、batch_first=True'],
        ['Dropout', '0.1', '在注意力聚合后的句向量进入输出层前'],
        ['序列长度', '≤ 220 token', '先做长度裁剪，再按 batch 补齐'],
        ['训练样本顺序', '每 epoch 随机打乱，按 batch 内最大长度降序', '减少 PAD；同种子确保可复现'],
        ['学习率', '0.001 / 0.002 两个候选', '选中的均为 0.002'],
        ['耐心 / epoch', '最多 2 epoch', '最终选中的检查点来自第 2 轮'],
    ], [1.30, 2.12, 2.88], font=8.55)
    callout(d, '一个可加分的细节：掩码 ≠ PackedSequence', '本项目为短前缀做 dense 执行，PAD 输入清零且注意力把 PAD 权重屏蔽为 0；但 nn.LSTM 没有用 pack_padded_sequence(pack_padded_sequence 会把真实结束位置通知 RNN)。因此后向 LSTM 会先经过右侧零填充，理论上前向状态也可能受 PAD 影响。由于训练 batch 按长度分桶，PAD 比例较小，且我们在解释中不宣称这是严格变长编码。这一点比背“用了注意力”更能说明你理解代码。', 'warn')


def ch6_training(d):
    h1(d, '06 / TRAINING & EVALUATION', '训练循环、模型选择与指标', '训练代码是“数据怎样喂、梯度怎样更新、谁决定最优检查点”的组合。把选择依据讲清楚，比背 epoch 数更重要。')
    h2(d, '6.1  一条样本走完训练的四步')
    numbered(d, '读取 v2 的 train_words.json / val_words.json / test_words.json；训练端截断到上限（CNN 280 / LSTM 220），batch=64 动态补成 [B,W]。W 是当前 batch 最长序列长度，不是全语料固定 280。', '组 batch。')
    numbered(d, 'x 是 [B,W] 的 id；y 是 [B] 的 0/1 float。真实长度 lengths = x.ne(0).sum(dim=1)，送入 model(x,lengths)；CNN 按有效长度卷积，LSTM 用 mask。', '前向。')
    numbered(d, 'loss = BCEWithLogitsLoss(logit, y) = mean[−(1−y)log(1−p)+y log p]；反向传播；AdamW 以学习率 0.001 或 0.002 更新可训练参数；clip_grad_norm_(..., 1)；opt.step()。词向量无梯度要求，故不更新。', '损失与更新。')
    numbered(d, '每个 epoch 后对 val 做 batch_predict，得到 2,500 个概率 p；pred=p≥0.5；算 Accuracy、Macro-F1、AUC、LogLoss。仅由 val Macro-F1 选该学习率的最佳检查点；两学习率最终都按 val Macro-F1 选。', '验证与选型。')
    h3(d, '训练循环的骨架')
    code_block(d, source_lines('src/course_study.py', 233, 260), 'src/course_study.py：233–260  CNN 两个候选学习率、每 epoch 的更新与验证选点', 6.9)
    p(d, '两个学习率候选用 seed=2026 重新建模型和批次生成器；每轮打乱后按当前 batch 的最大长度降序排序，因此同一学习率下样本增广/顺序一致；LSTM 的断点续训与 CNN 略有不同，但共享相同的种子与选型准则。')

    h2(d, '6.2  一个学习率内与两个学习率之间的选择')
    table(d, ['层次', '比较对象', '优先级'], [
        ['每 epoch 保存', '同一候选 lr，各 epoch 的 val', 'val Macro-F1 更大；严格相等时 val LogLoss 更小'],
        ['候选内最佳', '每个 lr 的 best epoch', '由上一行决定（当前最终都落在第 2 epoch）'],
        ['跨候选最终选', 'a: lr 0.001 vs b: lr 0.002', '各自 best 的 val Macro-F1 较高者；平手 val LogLoss 较低者'],
        ['最终推理', '冻结所选检查点在 test', '只报告一次主指标；不再据此挑选 epoch 或阈值'],
    ], [1.15, 2.6, 2.55], font=8.7)
    p(d, '注意 LogLoss 是参数对数损失: L = −(y log p +(1−y)log(1−p))；模型输出的概率越接近真实标签越小。它评估概率质量，而 Macro-F1/Accuracy 在 0.5 阈值下评估分类，三者不能互相替代。')
    figure(d, FIG / 'final' / 'training_diagnostics.png', '图 4  选定配置的训练诊断（仅随机初始化、最终学习率）。蓝线为训练平均损失，红线为验证准确率；只有 2 个 epoch，因此不能外推长期训练趋势。', 6.4)
    p(d, '读图：TextCNN 的 val Acc 从 0.7976 升到 0.8172，训练损失 0.58 左右降到 0.45 左右；BiLSTM 的 val Acc 从 0.6650 升到 0.7036，训练损失从约 0.65 降到约 0.60。两者验证指标都在第 2 epoch 更高，所以选第 2 epoch 检查点，而不是因为测试分数更好。')

    h2(d, '6.3  三类指标各自在回答什么')
    table(d, ['指标', '公式 / 定义', '当前用例与读法'], [
        ['Accuracy', '(TP+TN)/(TP+FP+FN+TN)', '0.5 阈值下整体判对比例；类平衡时直观，但不反映概率排序质量'],
        ['Macro-F1', '先在正、负两类各算 F1，再等权平均', '两类等权；对少数类错误与阈值表现敏感，用于模型选择与主表'],
        ['ROC-AUC', 'FPR–TPR 曲线下面积；等价于随机取一正一负，模型给正例更高概率的排序质量', '阈值无关；AUC 高不表示 0.5 阈值准确率高，两者不能互换'],
        ['LogLoss', '−[y log p+(1−y)log(1−p)]', '概率校准/置信度质量；选检查点平手时的次级指标；不是训练 label 以外的信息'],
        ['Balanced Acc', '两类召回率平均', '数据 50/50 时等于准确率，本报告不重点列'],
    ], [1.0, 2.65, 2.67], font=8.25)
    figure(d, FIG / 'final' / 'roc.png', '图 5  同一 test 上三个随机输入主模型的 ROC。AUC：LR 0.9577、TextCNN 0.8971、BiLSTM 0.7682；AUC 是排序指标，不替代固定阈值准确率。', 4.2)

    callout(d, '若老师问：为什么不直接说 TextCNN 稳定优于 BiLSTM？', '因为只有一次固定种子训练、2 个 epoch、一个数据和输入设置。置信区间未估计，架构之间还有可训练参数与优化难度差异；更严谨的说法是“在本协议内观察到”。改进是多次种子重复、预算匹配、报告均值±标准差、配对检验。', 'tip')
    h2(d, '6.4  主比较与配对分析')
    table(d, ['指标', 'TF-IDF + LR', 'TextCNN · random', 'BiLSTM · random'], [
        ['Test Accuracy', '89.228%', '81.272%', '69.708%'],
        ['Test Macro-F1', '0.8923', '0.8126', '0.6968'],
        ['Test ROC-AUC', '0.9577', '0.8971', '0.7682'],
        ['Test LogLoss', '0.2834', '0.4147', '0.5767'],
        ['TN / FP / FN / TP', '11146 / 1354 / 1339 / 11161', '9916 / 2584 / 2098 / 10402', '9087 / 3413 / 4160 / 8340'],
    ], [1.30, 1.90, 1.55, 1.55], font=8.15)
    p(d, '随机输入 TextCNN vs BiLSTM 的逐行预测配对（同一 25,000 个 test 样本）：两者都对 15,858；仅 CNN 对 4,460；仅 LSTM 对 1,569；两者都错 3,113。四条相加=25,000。CNN 总体净多判对 2,891 条，但我们没有对配对差异做 bootstrap 置信区间或显著性检验，不能声称“显著”。')


def ch7(d):
    h1(d, '07 / REPRESENTATION ISOLATION', '输入表示对照与自训练 SGNS', '这一章回答“词向量到底有没有用”。最有说服力的不是把好结果都说成预训练功劳，而是做只有输入变化的对照，并诚实处理语料来源。')
    h2(d, '7.1  三种输入：同一词表、同一维度、同一下游结构')
    table(d, ['条件', '向量从哪里来', '是否干净', '定位'], [
        ['random', 'np.random.default_rng(2026).normal(0, 0.05, (30000,100))，前 2 行=PAD/UNK 清零', '不涉及数据', '同架构无语义基线'],
        ['w2v100（本地历史）', 'data/processed/w2v_clean.npz；按共享词表匹配，命中≥20,000；w2v_clean.json 记录 rows=50,000', '否：预训练语料覆盖 train/val/test 全文', '仅诊断性参照'],
        ['sgns_d5_k100_k5', '自训练 SGNS 输入矩阵 W，shape 30000×100；保存为 artifacts/v3/sgns_d5_k100_k5.npz', '是：仅 train 22,500', '严格隔离的真正对照'],
    ], [1.32, 2.56, 1.55, 1.08], font=8.2)
    p(d, '三者都是 100 维，但尺度并不完全相同：随机向量是 N(0,0.05) 小初始值；本地 Word2Vec 导出时把输入 W 的行归一化到单位长度；自训练 SGNS 保存原始 W 行而不是归一化后的向量。因此差异不能只归因于“语义”，也表示尺度和优化条件也在变化，这是解释时要保留的限制。')
    table(d, ['网络', '随机 Test Acc', '本地 w2v Test Acc', '自训练 SGNS Test Acc', '对照组结论'], [
        ['TextCNN', '81.27%', '81.10%', '63.48%', '本地 −0.17pp；严格 SGNS −17.79pp'],
        ['BiLSTM', '69.71%', '72.62%', '57.99%', '本地 +2.91pp；严格 SGNS −11.72pp'],
    ], [1.0, 1.25, 1.50, 1.55, 2.05], font=8.35)
    p(d, '这张表只回答“在这个设置下有没有增益”：本地 Word2Vec 在 BiLSTM 上看似 +2.91pp，但语料不干净，不能算干净预训练收益；干净自训练 SGNS 在两个网络都比随机初始化低，是不能省略的负结果。项目没有用 test 选择回随机模型，也没有为了好看而只报本地 w2v。')

    h2(d, '7.2  自训练 SGNS：不是 word2vec 全套复刻，而是可审计的小型实现')
    p(d, '自训练的目标是无监督地学习词—上下文共现。它不读取情感标签，不使用 val 或 test；只从 train_words.json 的 22,500 条训练文本构造中心词与上下文。最终产出是 30,000×100 的输入矩阵 W，输入/输出矩阵分开，不把 C 用作下游输入。')
    figure(d, FIG / 'defense' / 'sgns.png', '图 6  自训练 SGNS 的采样与损失示意：中心词 w_t 与真实上下文构成正样本，同一中心词与 5 个从训练词频分布的 0.75 次方抽出的负样本构成负例。', 6.55)
    h3(d, '采样与损失逐步拆解')
    numbered(d, '读取 v2/train_words.json；最多保留每条的前 280 token；训练文档数断言/元数据 fit_docs=22,500。每批取 32 篇，在每篇前后补 PAD=0 作为边界；每篇每步随机取一个中心位置 center 与一个位移 δ∈{−5,…,−1,1,…,5}，对应 ctx=center+δ。', '数据。')
    numbered(d, '只保留 δ≠0 且中心、上下文都不是 PAD、且上下文不是 UNK 的位置。UNK 允许作为中心词；负采样权重 p 来自训练词表元数据的 fit_counts。PAD/UNK 频率权重设为 0；按 p_i ∝ count_i^0.75 归一化，减轻高频词支配负采样。', '有效正对与负采样分布。')
    numbered(d, '每个有效正对抽 5 个负例 n_j。正样本得分 s+ = W[w_t]·C[w_(t+δ)]；负样本得分 s_j− = W[w_t]·C[n_j]。损失 L = softplus(−s+) + Σ_{j=1..5} softplus(s_j−)。softplus(x)=log(1+e^x)。', '前向与目标。')
    numbered(d, '只对 W 和 C 反向传播；优化器 SparseAdam，初始 lr=0.003，按步数线性衰减至约 0.0003；负采样大小 5。训练 3 epoch，每 epoch 704 步，合计 2,112 步、39,260 个有效正样本对；实测 CPU 约 9.53 秒。均值 loss epoch 1→2→3 约 4.045→3.768→3.636（小预算下的诊断，不是收敛证明）。', '优化与预算。')
    numbered(d, '导出时 W 的行 0/1 清零，其余 29,998 行复制到 float32 的 30,000×100 矩阵并保存 npz；同时保留 JSON 元数据（epochs、window、steps、fit_docs、train_partition 等）。SparseAdam 适合稀疏更新的 Embedding 权重；训练用 4 线程。', '保存。')
    code_block(d, source_lines('src/course_selfsup.py', 28, 48), 'src/course_selfsup.py：28–48  SGNS 的文档采样、批量损失与一步更新', 6.85)
    note(d, '命令口径：README 复现使用 python -m src.course_selfsup 3 5；函数里默认 epochs=2、negative=5 只是 CLI 未传参时的默认值。最终 artifacts 元数据为 epochs=3、negative=5、dim=100。不要写成“默认 3”；要写“最终采用 3”。')
    callout(d, '负结果怎么解释才专业？', '可能原因包括：22,500 条训练影评对小预算 SGNS 的语义信号有限；3 epoch、每篇每步仅少量采样，词向量还未充分学到情感；输入 W 未归一化、尺度与随机基线不同；下游只训 2 epoch，可能没有适应较难优化的向量。这些是合理解释，不是已证实原因；可信结论是“在此干净协议下未观察到增益”，不能把原因说成定论。', 'tip')


def ch8(d):
    h1(d, '08 / ERRORS & LIMITS', '误差分析、词向量诊断与结论边界', '负结果和限制不是减分项，前提是你能把它们讲得准确、有边界、能追溯到证据。')
    h2(d, '8.1  从概率到错误：读混淆矩阵')
    table(d, ['模型（随机输入）', 'TN', 'FP', 'FN', 'TP', '错误总数', '错误率'], [
        ['TF-IDF + LR', '11146', '1354', '1339', '11161', '2693', '10.77%'],
        ['TextCNN', '9916', '2584', '2098', '10402', '4682', '18.73%'],
        ['BiLSTM', '9087', '3413', '4160', '8340', '7573', '30.29%'],
    ], [1.45, .68, .68, .68, .72, .78, .72], font=8.7)
    p(d, 'FP 是真实负面被判正面，FN 是真实正面被判负面。TextCNN 的两类错误相对均衡（FP 2584，FN 2098）；BiLSTM 的漏判正面更多（FN 4160），但 FP 也高。类别 50/50 时，0/1 等权 Macro-F1 与 Accuracy 排序一致，但两者数值不相同，报告时不要混用。')
    h2(d, '8.2  三个可追问的原文案例')
    p(d, '案例来自测试集逐行预测与人工阅读，用来展示错误模式，不是因果实验。重点不是“找出一个错例证明模型不行”，而是说明错在哪种语言现象。')
    table(d, ['案例（测试行号）', '真实 / 随机 TextCNN 概率', '误判读法与启示'], [
        ['第 16,700 行：开头大量 “darkly surreal… tragics”“wretched…”等负面词，后文转为对 Kurosawa 的高度赞赏', '真实=1 正面；TextCNN 预测 0', '词袋/局部卷积对前段负面词响应强，后段“赞赏”覆盖不足；说明长文评价反转是难点，不能据此说模型理解了作者意图'],
        ['第 781 行：整体批评（“smarmy, sleazy”“taint this movie”），结尾承认某处表演尚可', '真实=0 负面；TextCNN 预测 1', '局部肯定词被放大、总体否定被弱化；模型对“有限让步不改变整体评价”的结构不稳'],
    ], [2.42, 1.28, 2.66], font=8.2)
    bullet(d, '第 15,906 行在本地 w2v 诊断模型中，真实正面但预测概率 0.499977，低阈值错；这是阈值边界观察，不是严格随机 TextCNN 错例。说明即使排序看起来可以，0.5 固定阈值仍可能把边缘样本放错。')
    bullet(d, '所有例子的行号和概率都来自 artifacts/v3 的逐行预测数组与 test 原始顺序；换随机种子、换输入或换阈值都可能变化。')
    h2(d, '8.3  词向量近邻与相似度：只报告描述性观察')
    p(d, '模型学会“好词靠近好词”并不自动证明下游分类会变好。项目对自训练 W 的定性诊断包括：选择若干正向/负向词，计算冻结 W 行之间的 1−余弦相似度与近邻；自训练词表按全部嵌入空间做不训练下游的检查。能下的结论是词空间存在局部结构，不能下的结论是“语义任务已经验证通过”。')
    p(d, '类似地，本地 Word2Vec 是用覆盖全量 50,000 条评论的历史语料训练（元数据 rows=50000）；它虽能作为历史对照，却不是公平的预训练收益证据。它在 BiLSTM test 上比随机高 2.91pp，但这类方法差异不能写成“预训练显著提升”。')
    h2(d, '8.4  三条可靠的最终结论')
    numbered(d, '在这个任务、这个固定划分和本次预算下，TF-IDF + LR 强基线 test Acc 89.23%，高于同词表冻结随机向量的 TextCNN 81.27% 与 BiLSTM 69.71%。', '结论 1（主结果）：')
    numbered(d, '本地历史 Word2Vec 结果只作诊断（TextCNN test 81.10%，BiLSTM 72.62%）；严格隔离的自训练 SGNS 在两个下游均未带来增益（TextCNN 63.48%，BiLSTM 57.99%）。因此“加入预训练词向量一定更好”在本实验不成立。', '结论 2（输入对照）：')
    numbered(d, '全量 test 存在少量重复（315/25,000）；主表保留原分母，unseen 子集仅作描述性核对，各随机模型差异不超过约 0.05pp。未做多重种子显著性检验，因此所有架构对比都限定在本次实验条件。', '结论 3（边界）：')
    callout(d, '不能说的三句话', '①“自训练 SGNS 提升了 10 个百分点”；②“TF-IDF 99.60% 是 test”；③“TextCNN 在所有数据上都优于 BiLSTM”。这些说法都混淆了对照、拟合内/独立评估或单次实验的范围。', 'warn')


def ch9(d):
    h1(d, '09 / CODE WALKTHROUGH', '源码逐段导读：从入口到冻结产物', '这一章把“会运行”升级为“能解释每一行在做什么”。读到任何一行，都请同时回答：输入形状是什么、输出是什么、它是否改变模型参数或数据分布。')
    h2(d, '9.1  建议的源码阅读顺序')
    table(d, ['顺序', '文件 / 行号', '读完要能回答'], [
        ['① 路径与公共工具', 'src/common.py：61–74（清洗与分词）；49–56（种子）', '同一个原始文本为何得到两种不同的 token 序列？'],
        ['② 一个模型前向', 'src/course_study.py：136–177（SequenceModel）', 'CNN 的 [B,L,100] 如何变 [B,192]；LSTM 的 mask 加在哪？'],
        ['③ 向量装载', 'src/course_study.py：180–217（vector_table / batch_predict）', '三种输入同槽位怎样保证；模型输出为何要 sigmoid？'],
        ['④ 训练链', 'src/course_study.py：220–268（CNN）；277–340（LSTM）', '谁更新梯度、选哪个检查点、何时碰 test？'],
        ['⑤ 无监督向量', 'src/course_selfsup.py：13–62（train）', 'SGNS 用了哪些文本、损失是什么、导出 W 还是 C？'],
        ['⑥ 强基线', 'src/course_study.py：88–132（LR 搜索与重拟合）', '为什么搜索用 train、最终重拟合用 train+val？'],
    ], [1.08, 2.72, 2.53], font=8.35)

    h2(d, '9.2  公共层：种子与两条预处理路径')
    code_block(d, source_lines('src/common.py', 49, 74), 'src/common.py：49–74  固定种子、清洗、TF-IDF 分词、词向量分词', 7.05)
    table(d, ['代码', '逐行解释 / 易错点'], [
        ['random.seed / np.random.seed / os.environ PYTHONHASHSEED / torch.manual_seed', '为 Python、NumPy、哈希迭代顺序与 PyTorch CPU 设种子。哈希种子对 Python hash 迭代有影响，需在进程开始前设置才生效；本项目作为可复现配置记录。'],
        ['torch.use_deterministic_algorithms(True, warn_only=True)', '请求确定性算法，但 warn_only=True 表示某些算子没有确定性实现时只警告不回退报错；因此不能承诺跨硬件完全 bitwise 一致。'],
        ["text.replace(\"\\\\'\", \"'\")", '把文本里转义的 \\\' 还原为 \'；之后 re.sub(r\'<[^>]+\', \' \', text) 把 HTML 标签去成空格；re.sub(r\'\\s+\', \' \', text).strip() 压缩空白。'],
        ["tokenize: re.findall(r\"[a-z0-9]+(?:'[a-z]+)?\", text.lower())", '统一小写；保留词内撇号和数字。don\'t 仍是一个词元（不是拆成 do 和 t）。'],
        ["word2vec_tokenize: n't → ' not'；'(s|re|ve|ll|d|m) → 空格+词根；最后 [a-z0-9]+", '把英文缩写/否定展开成 token；且标点被去掉。输出包含更多词，和 TF-IDF 路径不能视为同一 tokenization。'],
    ], [2.27, 4.06], font=8.15)
    callout(d, '对应答辩口径', '“两种路径都先 clean_text；但 TF-IDF 与词向量的切分不同：TF-IDF 保留词内撇号并移除英语停用词，词向量路径展开缩写并保留功能词。所以跨模型比较时，我们同时保留预处理差异作为混杂因素。”', 'tip')

    h2(d, '9.3  TF-IDF：搜索与最终拟合是两套向量器')
    code_block(d, source_lines('src/course_study.py', 88, 99), 'src/course_study.py：88–99  在 train 上拟合搜索向量器，在 val 上评估各个 C / seed', 6.95)
    numbered(d, '第 91 行只对 corpus[\'train\'] 做 fit_transform；第 92 行 vec.transform(val) 不改词表、不更新 IDF。第 93–97 行对 4 个 C × 3 个 random_state 训练 LR。')
    numbered(d, '第 105–108 行以每个配置的 val Macro-F1 跨 3 seed 均值排名；元组 (mean_val_f1, −C, gram, C)，max() 使平手选 C 更小。')
    numbered(d, '第 114–118 行将已选超参的 vectorizer 和分类器在 train+val 上重新 fit；第 121 行 joblib 保存；第 128 行之后只 transform、不再拟合，再生成 test 概率。')
    callout(d, '源码注释的一点历史残留', 'src/course_study.py 第 131 行的 evaluation.note 写有旧的 44,643 特征数；那是 train-only 搜索期向量的特征数。最终 train+val 重拟合后的向量器是 314,733 个活跃特征，见 artifacts/v3/tfidf/selection.json 的 fitted_features。引用时只使用后者；这是文档/注释与最终产物的口径差异，不影响模型与预测。', 'warn')

    h2(d, '9.4  SequenceModel：一条前向的全部动作')
    code_block(d, source_lines('src/course_study.py', 136, 160), 'src/course_study.py：136–160  构造、装载冻结向量、两套网络与 Xavier 初始化', 7.05)
    table(d, ['代码 / 行', '输入 → 输出 / 含义'], [
        ['nn.Embedding(vocab_size,100,padding_idx=0)', 'id [B,L] → dense [B,L,100]；padding_idx=0 保证 PAD 行作为零向量，但它仍是一个可被索引的 embedding 行，配合 requires_grad_(not freeze) 冻结。'],
        ['embedding.weight.copy_(table); requires_grad_(not freeze)', '用 vector_table 直接覆盖权重。主实验 freeze=True，因此该层参数只读；不会用训练梯度微调。'],
        ["nn.Conv1d(d, filters, k, padding=k//2) for k in (3,4,5)", '输入 [1,100,l] → 每个 k 输出 [1,64,l]（padding 后再裁剪有效长度）；三路拼接为 [1,192]。'],
        ["nn.LSTM(d, hidden, num_layers=1, bidirectional=True, batch_first=True)", '输入 [B,L,100] → output [B,L,128]；最后输出分类头不是序列标签。'],
        ['self.attention = nn.Linear(2*hidden,1)', '打分头把 128 维位置状态化为 1 个 logit；没有 tanh 或额外隐层（与经典加性注意力有一隐层版本不同）。'],
        ['Xavier uniform for nn.Linear；bias zeros', '只对 Linear 初始化；卷积与 LSTM 用 PyTorch 默认初始化。所有随机种子固定为 2026。'],
    ], [2.43, 3.90], font=8.05)
    p(d, '常见的现场追问是“这里是端到端吗？”准确答案：是端到端的分类网络，但词向量层冻结，不是 fine-tune embedding；输入向量是固定表示，梯度只训练下游卷积/LSTM、注意力与输出层。')

    h2(d, '9.5  vector_table 与 batch_predict：同一槽位与概率一致性')
    code_block(d, source_lines('src/course_study.py', 180, 217), 'src/course_study.py：180–217  三种输入表、长度补齐与推理输出', 6.75)
    bullet(d, 'random 用 NumPy 的 default_rng(2026).normal(0,0.05,(30000,100))；w2v100 读取 z[\'sgns\'] 并建立词到向量的 dict，要求命中≥20000；sgns 直接取完整矩阵并断言 shape/有限。最后强制前两行 [PAD,UNK] 清零。', 'vector_table：')
    bullet(d, 'batch_predict 中 model.eval() 不更新参数；inference_mode() 不构建梯度；按 batch=256 构造“本批最长”的 [B,W] 的零矩阵，将每条 token id 写入，整条一次前向，最后 sigmoid 得概率。返回一维 ndarray，与 test 行顺序一一对应。', 'batch_predict：')
    bullet(d, 'x.ne(0).sum(dim=1) 用非 PAD 位置数作为长度；记录条目保存在 *.json 的 test_score 数组及各自目录 test_predictions.npy，最终按 test 的固定行序保存。', '长度从哪里来：')
    callout(d, '可以现场校验的数学链', '任一模型 test 的 Accuracy = 混淆矩阵 (TP+TN)/25000 = mean((p≥0.5)==y)。Batch 如何拼不影响最终逐行概率；因此“概率—阈值—标签—指标—图—报告”可以逐层下钻核对。', 'tip')


def ch10(d):
    h1(d, '10 / PRESENTATION', '答辩讲稿：8 分钟主线与页面切换', '先练“一口气讲完”，再练“被追问时回到证据”。讲稿的目的不是背逐字稿，而是固定转折句与关键数字。')
    h2(d, '10.1  8 分钟正式答辩节奏（可按现场时长缩放）')
    table(d, ['时间', '对应 PPT', '要讲的三件事', '建议停顿时句'], [
        ['0:00–0:30', '01 封面', '自我介绍、题目、任务一句；报出三个主结果', '“我按数据、模型、结论来汇报。”'],
        ['0:30–1:30', '02 任务与协议', '50/50 标签、22.5k/2.5k/25k、选型不进 test；TF-IDF 最终重拟合的策略先说清', '“99.60% 稍后我会解释为拟合内。”'],
        ['1:30–2:20', '03 数据质量', '315 重复 / 25,000；unseen 24,685 只是子集；结论方向未被重复篇主导', '“我们没有删除测试行，也没有重新调参。”'],
        ['2:20–3:30', '04 模型表现', '89.23 > 81.27 > 69.71；讲强基线为何值得保留，不把 99.60 当 test', '“强基线是本项目的第一层发现。”'],
        ['3:30–4:25', '05 训练设计', '冻结词向量；CNN 三卷积+max；LSTM 双向+注意力；仅 val 选型；2 epoch 的控制预算', '“每个网络只匹配同样两次学习率比较。”'],
        ['4:25–5:20', '06 输入表示消融', '三种输入同词表同维度；冻结；结果两个网络不同方向', '“换输入，不更新输入。”'],
        ['5:20–6:10', '07 自训练 SGNS', '只用 train；中心-上下文、5 负例、softplus 损失；22,500 条、3 epoch 小预算', '“这是可控小实验，不是完整 word2vec 复刻。”'],
        ['6:10–7:00', '08 错误分析', '两例随机 TextCNN 误判+一条阈值边界；解释局部词强、长文反转困难', '“读原文，但不杜撰因果归因。”'],
        ['7:00–7:40', '09 总结', '强基线、干净自训练未增益、重复与显著性边界；说明可追溯交付', '“结论与负结果一起交付。”'],
        ['7:40–8:00', 'Q&A 过渡', '可以翻到本手册第 11 章题库或附录结果表；不要站在屏幕前找文件', '“以上是我的汇报，请老师批评指正。”'],
    ], [.78, .93, 2.55, 2.08], font=8.0)
    note(d, '时间分配按 8 分钟设计，可随现场要求伸缩。SGNS 的 batch_docs=32 表示每步 32 篇；训练语料始终是 22,500 条训练文本。时间紧时可省略 5:20–6:10 的部分细节，把时间留给结果与限制。')
    h2(d, '10.2  口语版主线（约 1 分钟）')
    callout(d, '可以直接照着练', '“我这次在固定 IMDb 划分上做情感二分类。数据严格分成 22,500 训练、2,500 验证、25,000 测试，测试在选型完成后才打开。模型包括 TF-IDF 加逻辑回归的强基线、TextCNN 和带注意力池化的 BiLSTM。词向量固定为 100 维，只训练下游。最终随机输入下，TF-IDF 测试准确率 89.23%，TextCNN 81.27%，BiLSTM 69.71%。我又设计了三种输入对照，只用训练文本的自训练 SGNS 没有提升，这个负结果我也保留了。另外我发现测试集有 315 条重复，主表仍保留完整 25,000，只额外报告 24,685 条 unseen 子集作核对。我的工作重点是让每个数字都能追溯到协议、代码和预测数组。”', 'dark')
    h2(d, '10.3  若只有 3 分钟')
    numbered(d, '用一句说清任务和固定划分：22.5k/2.5k/25k，官方 test 不回流。', '0:00–0:30  题目与协议。')
    numbered(d, '报三条 test 结果与一个 baseline 结论；99.60% 是最终重拟合 val 子集的拟合内。', '0:30–1:15  结果。')
    numbered(d, '用 TextCNN 的 3/4/5 窗口、BiLSTM 的双向+attention 各说一句；核心是只换输入，不换结构。', '1:15–2:00  结构与消融。')
    numbered(d, '用 315/25,000、SGNS 负结果、单种子未做显著性检验完成边界陈述。', '2:00–2:45  限制与结论。')
    numbered(d, '收束到可审计交付：每行概率、冻结权重、Notebook、报告、PPT。', '2:45–3:00  交付。')
    h2(d, '10.4  容易忘的“金句”')
    bullet(d, '“我报告的泛化指标是 test 89.23%；99.60% 只是重拟合后 val 子集的拟合内诊断。”')
    bullet(d, '“本地 Word2Vec 的语料覆盖测试全文，只能诊断为历史参照；干净对照是只用训练语料的 SGNS。”')
    bullet(d, '“AUC 是排序指标，Macro-F1 和 Accuracy 是固定 0.5 阈值下的分类指标，不能互相替代。”')
    bullet(d, '“冻结词向量是我故意设的控制变量；不是端到端 fine-tune。”')
    bullet(d, '“负结果和重复审计没有被删，它们决定了结论能说到哪里。”')


def qa_table(d, rows):
    table(d, ['No.', '可能的追问', '回答要点（先结论，再证据）'], rows, [.38, 1.88, 4.07], font=7.85)


def ch11(d):
    h1(d, '11 / DEFENSE QA', '答辩要点与追问题库', '老师追问的顺序通常由浅入深：是什么 → 为什么这样做 → 你怎么知道 → 有什么局限。回答保持“结论一句 + 证据一句 + 边界一句”。')
    h2(d, '11.1  数据与协议')
    qa_table(d, [
        ['Q01', '数据集是什么？', 'Stanford IMDb Large Movie Review Dataset，长篇英文影评，二分类负面 0 / 正面 1。本项目用课程固定 processed split，不是现场重新联网下载。'],
        ['Q02', '样本多大？类别平衡吗？', 'train 22,500（各 11,250），val 2,500（各 1,250），test 25,000（各 12,500）。三集合均严格 50/50，所以 Accuracy 不被多数类虚高，但主表仍列 Macro-F1、AUC。'],
        ['Q03', '为什么训练只有 22,500 而不是 25,000？', '课程协议从带标签开发数据中切出 2,500 做验证选型。先固定划分再实验，不能因为模型需要更多数据而改分母。'],
        ['Q04', '词表怎样建立？', '神经网络共享词表 30,000，由 train 词频拟合，words.json 带 fit_docs=22500；PAD=0，UNK=1。TF-IDF 使用 TfidfVectorizer 自己的特征词表（最终 train+val 上 314,733 个活跃特征），不能和神经网络词表混为一谈。'],
        ['Q05', '两种分词为何不同？', 'TF-IDF 的 tokenize() 小写后保持词内撇号、并去英语停用词；词向量路径 word2vec_tokenize() 把 n\'t 展开为 not、缩写拆开，再按字母数字切。先清洗、再各按模型特征走；差异是解释混杂因素，不宣称预处理一致。'],
        ['Q06', '为什么截到 280/220？', '长影评保留前 280（CNN）或 220（BiLSTM）个 token，token id 已在 v2 固定。上限是计算预算下的预先约定；两者长度不同是跨架构解释的潜在混杂，不能用它单独证明结构排序。'],
        ['Q07', '重复文本有多少？', '原始文本精确重复：25,000 条 test 中 315 条；其中 123 条同时匹配 train/val（114+9），192 条只在 test 内重复。unseen=25,000−315=24,685。'],
        ['Q08', '为什么不删掉重复重新训练？', '测试集不是训练集；删测试行会改分母。发现重复是在模型和测试已按协议锁存之后，删行/重训等于用 test 重新设计实验。主表保留全量，unseen 仅描述性子集核对。'],
        ['Q09', '如何防止数据泄漏？', '词表、TF-IDF 搜索、SGNS 只看 train；网络检查点与超参只看 val；固定 test 仅最终报告。TF-IDF 最终在 train+val 重拟合是配置锁定后的明确例外，所以 99.60% 只作拟合内。重复文本仍存在，故不宣称严格盲测。'],
        ['Q10', '如何保证可复现？', 'seed=2026 固定 Python/NumPy/PyTorch/哈希环境；TF-IDF 选型每配置 3 个 random_state；CNN/LSTM 两种学习率用相同 seed 与批次顺序；产物保存检查点与逐行概率。单种子仍限制重复实验的统计推断。'],
        ['Q11', 'val 不是也被选型用了吗？', '是，因此在较大模型比较中 val 不是独立 test；它只用来选学习率和检查点。统一对外泛化指标看锁存 test。TF-IDF 最终还把 val 纳入拟合，因此其 val 得分不再独立。'],
        ['Q12', 'unseen 差异能说明什么？', '随机主模型整集与 unseen 的 Acc 差异约 TF-IDF 0.00pp、CNN +0.01pp、BiLSTM −0.05pp；支持“结论不由重复样本主导”的稳健性叙述，但不能证明完全无泄漏或独立测试。'],
    ])
    h2(d, '11.2  强基线、指标与评估')
    qa_table(d, [
        ['Q13', '为什么先做 TF-IDF + LR？', '词袋里的情感词/二元组信号强、训练快、可审计。先建立强基线；两个神经网络若输给基线，要解释差异而不是隐藏它。'],
        ['Q14', '99.60% 是什么？能当最终验证吗？', '最终配置锁定后在 train+val 25,000 条上重拟合，其中原 val 2,500 条是拟合内。99.60% 是该子集的 in-sample 准确率，不是独立验证成绩。独立主指标是 test 89.23%。'],
        ['Q15', '99.37% 又是什么？', '最终重拟合模型在完整 train+val 25,000 条拟合数据上的 in-sample accuracy。它和 99.60% 的差别只是分母：前者全体 25,000，后者原 val 2,500。'],
        ['Q16', '选了什么超参数？特征多少？', '最终 gram=(1,2)、C=4，TfidfVectorizer min_df=2、max_df=.98、sublinear_tf=True、stop_words=english、314,733 个最终活跃特征。推理只 transform 并 predict_proba。'],
        ['Q17', 'C 是什么？为什么选 4？', '逻辑回归正则强度倒数：C 越大正则越弱。网格 C∈{0.5,1,2,4}×2 种 gram×3 seed，以 val Macro-F1 均值排序，最大的是 (1,2), C=4；没有看 test。'],
        ['Q18', 'Accuracy、Macro-F1、AUC 区别？', 'Accuracy 是固定 0.5 阈值下判对比例；Macro-F1 两类 F1 等权平均，对错误类型更敏感；AUC 不看阈值，衡量正例得分整体高于负例的排序质量。类平衡时 Acc 与 Macro-F1 排序常相近但数值不同。'],
        ['Q19', 'AUC 0.9577 高，能说明啥？', '强基线对正负样本的概率排序已很好；但部署若用 0.5 阈值，准确率是 89.23%。AUC 不给你阈值准确率，不能拿 AUC 代替 Acc 报告。'],
        ['Q20', 'LogLoss 做什么？', 'BCE 概率损失，衡量概率预测质量；模型选型平手时比 LogLoss 更小。它不用来换准确率；最终主指标仍 Accuracy/Macro-F1/AUC。'],
        ['Q21', '为什么 0.5 阈值？怎么没调阈值？', '二分类自然决策阈值、事先固定。若在 test 上挑阈值就是利用 test 调参；AUC 已经与阈值无关。探索成本敏感分类可以另行在 val 上设定，但本报告不做。'],
        ['Q22', '为什么 val 分数普遍略高 test？', 'val 用于选 epoch/学习率，有选择乐观；val 2,500 比 test 25,000 小、抽样波动大；同输入 embedding 下主模型 val Acc 与 test 只差约 0.4–0.65pp。不能因此把 val 当最终泛化。'],
        ['Q23', '差值 7.95pp 显著吗？', '指随机 TextCNN 81.27 与 TF-IDF 89.23 之差约 7.95pp。项目未做置信区间或显著性检验；这是固定 test 上的点估计。要声称统计显著，需要多次种子训练/重采样检验。'],
        ['Q24', '结果数字哪里来？', 'artifacts/v3/results.json 聚合；各目录 evaluation.json 与 test_predictions.npy 保存逐行概率；Notebook 对齐标签、重算混淆矩阵并核对。'],
    ])
    h2(d, '11.3  CNN、BiLSTM 与训练')
    qa_table(d, [
        ['Q25', '为什么冻结词向量？', '为了隔离“输入表示质量”与“任务微调”，主实验三种输入都冻结，只训练下游；冻结层 30,000×100=3,000,000 参数。它不是端到端 fine-tune，且梯度仍能穿过 embedding 回传。'],
        ['Q26', 'TextCNN 的完整形状？', 'id [B,L] → Emb [B,L,100]；各自按有效长度做 k=3/4/5 三路 Conv1d（100→64）→ ReLU → 全位置 max，各 64 → 拼 192 → Dropout .3 → Linear 192→1 → logit [B]。'],
        ['Q27', 'CNN 参数量怎么算？', '一维卷积每路：100×k×64+64，k=3/4/5 得 19,264+25,664+32,064=76,992；线性头 192×1+1=193；共 77,185 可训练，另冻结 3,000,000。'],
        ['Q28', '为什么 max pooling 不是平均？', '最大池化保留最强局部证据，对位置要求不严；平均会稀释强情感词。选择是设计偏好，未做 max/avg 的独立消融。'],
        ['Q29', '为什么三路不同 kernel？', '3/4/5 分别看不同宽度短语，多尺度局部模式。三路相加每路 64 通道拼接为 192，不是三个网络集成。'],
        ['Q30', '这和原始 TextCNN 完全一样吗？', '不是逐字复现。本项目是简化版：共享词索引、冻结单通道 100 维向量、kernel 3/4/5 各 64、max+Dropout+线性分类。原始论文还常见多输入通道/调参网格，我们只声称采用 TextCNN 核心思想。'],
        ['Q31', 'BiLSTM 的隐藏维度？', '每方向 hidden=64，双向每位置拼接 128；num_layers=1、batch_first=True。不是 64 向前+64 向后再平均，而是 concat。'],
        ['Q32', 'LSTM 的参数量？', '每方向每个门的权重有 100×64 输入 + 64×64 循环 + 2×64 偏置 = 10,624；4 门=42,496；双向=84,992；加 attention 128+1 与 out 128+1，共 85,250。'],
        ['Q33', 'BiLSTM 的注意力公式？', 'e_t = wᵀz_t+b（z_t∈R^128）；把无效位置 e_t 设为 −1e9；α=softmax(e)；c=Σα_t z_t∈R^128；c→Dropout .1→Linear128→1→logit。'],
        ['Q34', 'Masked softmax 在哪里做？', '先 mask 长度，z=z*mask，打分后用 masked_fill(~mask,−1e9) 再 softmax；PAD 的权重近似 0，加权求和不含 PAD。不是用手写循环。'],
        ['Q35', '没用 pack_padded_sequence 有影响吗？', '有潜在影响：dense 输入 PAD 清零，注意力屏蔽了 PAD，但后向 LSTM 会先遍历右侧零填充，隐状态可能受其影响；训练批次按长度降序分桶减轻了 PAD 比例。严格应改用 pack_padded_sequence / packed LSTM，并重新训练后才能称严格变长编码。'],
        ['Q36', '为什么 BiLSTM 用 220，不跟 CNN 用 280？', '是预先设定的预算差异，以减少 LSTM 序列耗时；因此跨架构比较同时有结构和截断长度两个差异，不是纯结构因果实验。同一架构的三种输入比较里长度保持一致。'],
        ['Q37', '注意力有提升吗？做消融了吗？', '没有单独跑“注意力 vs 均值/最大池化”的消融，所以不能说注意力带来多少增益。本实验只证明这个具体 BiLSTM+attention 结构在输入对照中的表现。'],
        ['Q38', '为什么 BiLSTM 表现更差？', '可能包括短训练预算（2 epoch）、长序列优化更难、未用 packed LSTM、64 hidden 容量、单种子等。不是“LSTM 本质上不如 CNN”；需多种子/预算匹配/结构消融才能判断。'],
        ['Q39', '为什么最多 2 epoch、学习率只有两个？', 'CPU 预算下的预注册搜索；比较 0.001 和 0.002，每 epoch 后 val，最后都选 epoch 2。验证指标仍上升，说明还没有收敛证据；不能宣称已经训练到最优。'],
        ['Q40', 'Dropout 为什么 CNN .3、LSTM .1？', '沿用两类模型的常见设置、控制过拟合；没有单独调或消融。它也是两架构不完全受控的一个因素，报告时如实说明。'],
        ['Q41', 'CNN 为什么按有效长度另做卷积？', '如果整批补到 280，短文本右侧 PAD 可能被卷积窗口看见或进入 max pooling。源码遍历每条样本取 row[:length] 去除 PAD，再做 k 窗口和 max，避免 padding leakage；每 batch 动态宽度也省计算。'],
    ])
    h2(d, '11.4  词向量、Word2Vec 与 SGNS')
    qa_table(d, [
        ['Q42', '随机向量如何初始化？', 'np.random.default_rng(2026).normal(0,.05,(30000,100)).astype(float32)，前两行 PAD/UNK 清零。下游 2 epoch 训练；不是“预训练”，只提供基线。'],
        ['Q43', '本地 Word2Vec 怎么来的？结果如何？', 'data/processed/w2v_clean.npz，artifact 元数据 rows=50,000、dim100、window5、neg5、epoch3、seed2026。TextCNN test 81.10%、BiLSTM 72.62%。仅诊断，因为预训练语料含 val/test。'],
        ['Q44', '为什么本地 w2v 不算公平预训练收益？', '它的训练语料覆盖 train/val/test 全文（元数据 rows=50000），相当于测试文本参与了表示学习。仅报告为历史参照；严格隔离结论用只读 train 的 SGNS 对照。'],
        ['Q45', '本地 w2v 在 LSTM 提高 2.91pp，不就是有用吗？', '这是单个非干净诊断条件，还伴随向量尺度差异，不能当因果收益。对干净 SGNS，两网络都下降；所以本实验不支持“有预训练就一定更好”。'],
        ['Q46', 'SGNS 用标签了吗？用了哪些数据？', '完全没有标签。只用 train_words.json 的 22,500 条训练文本，fit_docs=22500；不使用 val/test。标签只在后续分类器训练中使用。'],
        ['Q47', 'SGNS 的损失写出来？', '对有效正对 (w_t,w_(t+δ))：L=softplus(−s+)+Σ_{j=1..5} softplus(s_j−)，其中 s+=W[w_t]·C[w_(t+δ)]，s_j−=W[w_t]·C[n_j]。softplus(x)=log(1+e^x)；等价于正例二分类 log 损失。'],
        ['Q48', '负样本如何采样？为什么是 0.75 次方？', '每有效正对采 5 个负例，按训练词频 p_i∝count_i^0.75 使用 torch.multinomial 有放回抽样，PAD/UNK 权重置 0。0.75 是 word2vec 常用启发式，压低极高频词、提高中低频词被采到的机会。'],
        ['Q49', '窗口如何取？多少个正对？', '中心词随机取位置，δ∈{−5,…,−1,1,…,5} 一个位移；忽略 δ=0、PAD 和作为上下文的 UNK。3 epoch、每 epoch 704 步、39,260 个有效正样本对，batch_docs=32，CPU 约 9.53 秒。不是 word2vec 完整复刻。'],
        ['Q50', 'SGNS 为什么输出 W 不输出 C？', 'W 是中心词/输入 embedding，C 是上下文/输出 embedding。下游分类约定取 W 的 30,000×100 行；C 只用于训练。没有做 W/C 取平均或拼接的消融，因此不能声称 W 一定最优。'],
        ['Q51', '为什么 SGNS 后效果反而变差？', '可信结论只是此协议下未观察到增益。合理假设包括：训练语料和步数小、每篇每步采样少、向量尺度不同（本地 w2v 单位归一化，SGNS 保留原 W）、下游只训 2 epoch 难以适应。没有进一步控制实验，不能把任何一条说成已证实原因。'],
        ['Q52', '随机向量、本地 w2v、SGNS 的输入值尺度一样吗？', '维度/词表槽位一致，但尺度不同：随机 N(0,.05) 初始化；本地 w2v 导出的是单位长度归一化的输入 W；SGNS 导出原始 W、未归一化。该差异是输入实验的解释限制，也说明“只换语义”不严格成立。'],
    ])
    h2(d, '11.5  结论、局限与延伸')
    qa_table(d, [
        ['Q53', '这个项目最大亮点是什么？', '不是 89.23% 本身，而是可追溯的协议与完整对照：固定划分、只验证选型、重复审计、干净 vs 不干净词向量、负结果保留、逐行概率与可执行 Notebook。'],
        ['Q54', '为什么没有 BERT/Transformer？', '课程范围与 CPU 预算选择了可解释、可复现的 TF-IDF/CNN/BiLSTM 和词向量对照。不能声称 BERT 不会更好；若加预训练 Transformer 需要重新固定协议、资源预算与公平比较。'],
        ['Q55', '结果能推到哪里？', '只能推到此数据划分、此预处理、此冻结预算、单种子条件。不能外推到所有英文评论、其他域或所有架构；所有架构排序都限本协议内观察。'],
        ['Q56', '下一步会怎样改？', '多种子重复并报告均值/区间、packed LSTM、匹配序列预算、做 attention/池化消融、只用 train 重新训练本地词向量、增加去重后的新划分、引入预训练上下文编码器并保持公平预算。'],
        ['Q57', '为什么 results.json 有 9 条而你说 7 个条件？', 'JSON 为了同时服务主表和输入对照，把 random 的 TextCNN/BiLSTM 结果重复保存；独立条件=1 个 TF-IDF+LR + 2 架构×3 输入=7。重复的数值完全相同，不是 9 次独立实验。'],
        ['Q58', '预测概率是怎么定义正类的？', 'p=P(y=1，即正面 | x)=sigmoid(logit)。p≥0.5 判 1，否则 0。TF-IDF 的 predict_proba[:,1] 也是正类列；标签顺序在 summary() 的 confusion_matrix(labels=[0,1]) 中固定。'],
        ['Q59', 'TF-IDF 的 89.23 为什么不是 89.228？', '准确数字 0.89228；报告统一四舍五入到两位百分数写 89.23%，AUC 保留四位 0.9577。原始 JSON 保留完整浮点；不要因舍入差 0.01pp 怀疑数据。'],
        ['Q60', '如何一句话总结你的发现？', '在这个固定 IMDb 二分类协议里，稀疏线性强基线是最高准确率；冻结输入的 TextCNN 优于 BiLSTM；仅用训练语料的小预算 SGNS 没有带来干净增益，结论以证据边界为限。'],
    ])
    h2(d, '11.6  被问住时的三步救场')
    numbered(d, '先定义问题：把老师的问题复述成可核对的两个变量，例如“您是想比较同一检查点的随机 vs SGNS 输入，对吗？”', '澄清：')
    numbered(d, '能查就给位置：“这个在 artifacts/v3/cnn/sgns/evaluation.json 的 test accuracy；如果老师要看，我可以打开 Notebook 对一行概率。”', '定位：')
    numbered(d, '不确定就承认，并给可验证的下一步：“这个我目前没有做消融，不能下结论；如果要验证，应固定其他条件后补××对照。” 不要编造数字或因果。', '守边：')


def ch12(d):
    h1(d, '12 / RUNBOOK', '上台前后：检查清单与一页速记', '把最关键的十几个数字和三条边界带走，比带整本手册更有用。')
    h2(d, '12.1  上台前 15 分钟')
    checklist = [
        'JupyterLab 已打开 notebooks/IMDB课程设计_完整复现.ipynb，能看到已保存输出；确认 kernel 为课程环境。',
        '报告、PPT、答辩详解三个文件均在 reports 目录；README 的公开链接可访问。',
        '记牢 22,500 / 2,500 / 25,000、50/50、30,000 词表、100 维、280 / 220 token。',
        '报主指标用“随机输入 test”：TF-IDF 89.23%、TextCNN 81.27%、BiLSTM 69.71%；本地 w2v 只作诊断，干净 SGNS 在本实验未带来增益。',
        '任何场合说到 99.60% 必须紧跟“最终重拟合的 val 子集拟合内，不是独立验证”。',
        '本地 Word2Vec 的 50,000 行含 test；只说诊断，不说干净预训练收益。自训练 SGNS 只用 22,500 train 文本、无标签。',
        '重复 315 / 25,000，unseen 24,685 只是子集核对；不声称数据完全无泄漏。',
        '参数：TextCNN 77,185 可训练；BiLSTM 85,250；词向量冻结 3,000,000。',
        '两种学习率 0.001 / 0.002，最终均选 0.002 的第 2 epoch 检查点；没有做多种子/bootstrap。',
        '准备“无 pack_padded_sequence、未单独消融 attention、单种子、两 epoch”这四个主动边界。',
    ]
    for x in checklist:
        bullet(d, '□  ' + x)
    h2(d, '12.2  老师若要求现场演示')
    numbered(d, '打开 README：先展示“结果快览”和环境命令，说明仓库即运行根目录。')
    numbered(d, '打开 Notebook：从“输入与数据形状”开始；不急着 Run All，避免等待或改写输出。展示一个已保存的代码单元和结果，说明 code_cells=12、executed=12、errors=0。')
    numbered(d, '展示 test 预测数组：一行原文 → p → 0.5 阈值 → 混淆矩阵/指标；这是最能体现可核验的链路。')
    numbered(d, '展示 artifacts/v3/cnn/random/evaluation.json 的 val_history 与 selected_checkpoint：证明检查点由 val 选。')
    numbered(d, '若问更细，翻阅本手册第 8 章结果表、第 9 章源码索引、附录 A 逐模型数字。不要在答辩中临时重训网络。')
    h = h2(d, '12.3  三句话带走'); h.paragraph_format.page_break_before = True
    callout(d, '底线口径', '① 主指标：test 89.23% / 81.27% / 69.71%。\n② 两个不能误说：99.60% 是拟合内；本地 w2v 只诊断。\n③ 一个诚实结论：干净自训练 SGNS 没有带来本实验内的增益。', 'dark')
    p(d, '项目仓库：', lead='GitHub：')
    linkp = d.paragraphs[-1]; add_hyperlink(linkp, REPO, REPO, 10.0)
    note(d, '建议阅读顺序：若只准备 20 分钟，读第 1、6、7、10 章 + 第 11 章 Q01–Q23、Q46–Q52；若还有时间，逐段读第 9 章并在 Notebook 中找到对应代码。')

    h1(d, '附录 A / NUMBERS', '一页数字表与术语索引', '所有模型数字取自 artifacts/v3/results.json；本表保留 2 位或 4 位小数，文字中百分数经四舍五入。')
    rows = []
    for i, r in enumerate(R):
        if r['kind'] == 'tfidf':
            name = 'TF-IDF + LR'
        else:
            name = r['label'] + ' · ' + r['embedding']
            if r['embedding'] == 'random': name = r['label'] + ' · random'
            elif r['embedding'] == 'local100': name = r['label'] + ' · local w2v'
            elif r['embedding'] == 'sgns': name = r['label'] + ' · SGNS'
        rows.append([name, pct(r['val']['accuracy']), pct(r['test']['accuracy']), f"{r['test']['macro_f1']:.4f}", f"{r['test']['roc_auc']:.4f}", f"{r['test']['log_loss']:.4f}"])
    table(d, ['results.json 记录（9 条存储）', 'Val Acc', 'Test Acc', 'Test Macro-F1', 'Test AUC', 'Test LogLoss'], rows, [1.93, .78, .82, .94, .85, .95], font=8.1)
    note(d, 'TF-IDF 的 val 99.60% 是拟合内；random 的 3 条记录是同一结果重复存储。macro-F1 与 Accuracy 在类平衡 0.5 阈值下数值接近但不相等。')
    table(d, ['术语 / 记号', '本手册中的意思'], [
        ['token / id', '清洗后切出的词元；共享词表中的整数索引（0 PAD，1 UNK）'],
        ['TF-IDF', '词频×逆文档频率；本项目 sublinear_tf 并限制 min_df=2、max_df=.98'],
        ['logit', '模型倒数第二层输出、未经 sigmoid 的实数；BCEWithLogitsLoss 直接接收 logit'],
        ['p / 阈值', 'p=P(y=1|x)；0.5 阈值下 p≥0.5 判正面 1'],
        ['Macro-F1', '先分别计算类 0/1 的 F1，再取等权平均；本报告主分类质量指标之一'],
        ['ROC-AUC', '真阳性率 vs 假阳性率曲线下面积；与阈值无关，衡量排序质量'],
        ['in-sample / 独立', '拟合内是模型训练时见过的数据（最终 TF-IDF val）；独立是冻结后未参与拟合/选择的 test'],
        ['val / test', 'val 2,500 用于选择；test 25,000 只最终验收'],
        ['冻结 / 微调', '冻结：embedding.requires_grad=False；微调：更新 embedding。本项目主实验为冻结。'],
        ['PAD / mask', '补齐用的 0；长度 mask 只让真实 token 参与 max/加权，注意未用 PackedSequence 的边界'],
        ['负样本 / SGNS', '与中心词不共现的随机词；SGNS 用训练文本共现做自监督词向量，不是情感监督'],
    ], [1.37, 4.96], font=8.45)
    h2(d, '附录 B / SOURCES · 方法与文献来源')
    refs = [
        '[1] Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. ACL 2011: 142–150.',
        '[2] Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. EMNLP 2014: 1746–1751. arXiv:1408.5882.',
        '[3] Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8): 1735–1780.',
        '[4] Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR 2015. arXiv:1409.0473.',
        '[5] Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. arXiv:1301.3781.',
        '[6] Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. NeurIPS 2013: 3111–3119.',
        '[7] Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR 2019. arXiv:1711.05101.',
        '[8] Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019: 8024–8035.',
    ]
    for s in refs:
        q = d.add_paragraph(); q.paragraph_format.left_indent = Inches(.20); q.paragraph_format.first_line_indent = Inches(-.20); q.paragraph_format.space_after = Pt(3)
        r = q.add_run(s); set_run(r, 8.8, INK)
    p(d, '本手册中的结构图（图 1–3、图 6）为项目概念示意，依据最终代码与 shape 自绘；实验结果图（图 4–5）来自 artifacts/v3 聚合结果。源码行号以交付时的 course_* 文件为准；报告与原始项目报告、PPT、Notebook、冻结产物一起构成可追溯交付。')


def main():
    d = Document()
    page_setup(d)
    doc_styles(d)
    # Make hyperlinks legible in a printed handbook and avoid Word spell squiggles.
    d.core_properties.title = 'IMDB 电影评论情感分类 答辩详解'
    d.core_properties.subject = '项目内容、实现过程、源码导读、网络结构、答辩要点'
    d.core_properties.author = 'NLP 课程设计 II · v3'
    d.core_properties.keywords = 'IMDB, 情感分析, TextCNN, BiLSTM, Attention, TF-IDF, SGNS, 答辩'
    cover(d)
    reading_guide(d)
    ch1(d)
    ch2(d)
    ch3(d)
    ch4(d)
    ch5(d)
    ch6_lstm(d)
    ch6_training(d)
    ch7(d)
    ch8(d)
    ch9(d)
    ch10(d)
    ch11(d)
    ch12(d)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.save(OUT)
    print(OUT)
    print('paragraphs', len(d.paragraphs), 'tables', len(d.tables), 'pictures', len(d.inline_shapes))


if __name__ == '__main__':
    main()
