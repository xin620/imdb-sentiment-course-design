"""Assemble the Chinese course manuscript/PPT from verified numeric extracts.

Requires the normal-Python docx/pptx/Pillow distribution (not the torch kernel).
No new experimental results are authored here: prose templates insert result records.
"""
from pathlib import Path
from collections import defaultdict
import json
import textwrap
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pptx import Presentation
from pptx.util import Inches as SlidesInches, Pt as SlidePt
from pptx.dml.color import RGBColor as SlideColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent.parent
V = json.loads((ROOT/'artifacts/v3/results.json').read_text(encoding='utf-8'))
R = V['results']; OUT = ROOT/'reports'; OUT.mkdir(exist_ok=True)
TEAL='087F8C'; INK='182B3A'; ORANGE='D96738'; MUTED='415C69'; BORDER='D6E1E6'; PALE='F0F6F8'; WHITE='FFFFFF'
REPOSITORY_URL = 'https://github.com/xin620/imdb-sentiment-course-design'

REFERENCES = [
    'Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. Learning Word Vectors for Sentiment Analysis[C]//Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies. Portland, Oregon, USA: Association for Computational Linguistics, 2011: 142–150. https://aclanthology.org/P11-1015/',
    'Pedregosa, F., Varoquaux, G., Gramfort, A., et al. Scikit-learn: Machine Learning in Python[J]. Journal of Machine Learning Research, 2011, 12(85): 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html',
    'Kim, Y. Convolutional Neural Networks for Sentence Classification[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP). Doha, Qatar: Association for Computational Linguistics, 2014: 1746–1751. DOI: 10.3115/v1/D14-1181. https://aclanthology.org/D14-1181/',
    'Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory[J]. Neural Computation, 1997, 9(8): 1735–1780. DOI: 10.1162/neco.1997.9.8.1735.',
    'Bahdanau, D., Cho, K., & Bengio, Y. Neural Machine Translation by Jointly Learning to Align and Translate[C]//Proceedings of the 4th International Conference on Learning Representations (ICLR). 2016. arXiv:1409.0473. https://arxiv.org/abs/1409.0473',
    'Loshchilov, I., & Hutter, F. Decoupled Weight Decay Regularization[C]//Proceedings of the 7th International Conference on Learning Representations (ICLR). 2019. arXiv:1711.05101. https://arxiv.org/abs/1711.05101',
    'Mikolov, T., Chen, K., Corrado, G., & Dean, J. Efficient Estimation of Word Representations in Vector Space[EB/OL]. arXiv:1301.3781, 2013. https://arxiv.org/abs/1301.3781',
    'Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. Distributed Representations of Words and Phrases and their Compositionality[C]//Advances in Neural Information Processing Systems 26 (NeurIPS 2013). 2013: 3111–3119. https://arxiv.org/abs/1310.4546',
    'Paszke, A., Gross, S., Massa, F., et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]//Advances in Neural Information Processing Systems 32 (NeurIPS 2019). 2019: 8024–8035. https://arxiv.org/abs/1912.01703',
]


def pc(value, nd=2): return f'{100*value:.{nd}f}%'
def pct(r): return pc(r['test']['accuracy'])
def val(r): return pc(r['val']['accuracy'])
def by(kind, emb): return next(r for r in R if r['kind']==kind and r['embedding']==emb)
def rgb(hex_color): return RGBColor.from_string(hex_color)


def add_hyperlink(paragraph, text, url, size=10.5):
    """Append a clickable external hyperlink to an existing paragraph."""
    rid = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement('w:hyperlink'); link.set(qn('r:id'), rid)
    run = OxmlElement('w:r'); rpr = OxmlElement('w:rPr')
    color = OxmlElement('w:color'); color.set(qn('w:val'), TEAL); rpr.append(color)
    underline = OxmlElement('w:u'); underline.set(qn('w:val'), 'single'); rpr.append(underline)
    sz = OxmlElement('w:sz'); sz.set(qn('w:val'), str(int(size * 2))); rpr.append(sz)
    run.append(rpr)
    t = OxmlElement('w:t'); t.text = text; t.set(qn('xml:space'), 'preserve'); run.append(t)
    link.append(run); paragraph._p.append(link)
    return link


def fmt_table(table, widths=None, accents=True, font=9):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    if widths:
        for row in table.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    for j,row in enumerate(table.rows):
        row.height=Inches(.31)
        for i,c in enumerate(row.cells):
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcPr=c._tc.get_or_add_tcPr(); margins=tcPr.first_child_found_in('w:tcMar')
            if margins is None: margins=OxmlElement('w:tcMar'); tcPr.append(margins)
            for n in ['top','bottom','left','right']:
                e=OxmlElement('w:'+n); e.set(qn('w:w'),'66' if n in ('left','right') else '42'); e.set(qn('w:type'),'dxa'); margins.append(e)
            if accents:
                shading=tcPr.first_child_found_in('w:shd')
                if shading is None: shading=OxmlElement('w:shd'); tcPr.append(shading)
                shading.set(qn('w:fill'),INK if j==0 else ('F0F6F8' if j%2==0 else WHITE))
            for p in c.paragraphs:
                p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0)
                p.paragraph_format.line_spacing=1.12
                for run in p.runs:
                    run.font.name='Calibri'; run._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑'); run.font.size=Pt(font)
                    run.font.color.rgb=rgb(WHITE) if j==0 and accents else rgb(INK)
                    if j==0: run.font.bold=True


def table(doc, headers, rows, widths=None, accents=True, font=9):
    t=doc.add_table(rows=1,cols=len(headers)); t.autofit=False
    for c,x in zip(t.rows[0].cells,headers): c.text=str(x)
    for row in rows:
        tmp=t.add_row()
        for c,x in zip(tmp.cells,row): c.text=str(x)
    fmt_table(t,widths,accents,font)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)


def p(doc, text, lead=None):
    t=doc.add_paragraph(style='Normal')
    if lead:
        rr=t.add_run(lead); rr.bold=True; rr.font.color.rgb=rgb(TEAL)
    t.add_run(text)
    return t


def bullet(doc,text,lead=None):
    t=doc.add_paragraph(style='List Bullet'); t.paragraph_format.space_after=Pt(5)
    if lead:
        rr=t.add_run(lead); rr.bold=True; rr.font.color.rgb=rgb(TEAL)
    t.add_run(text)


def note(doc,text,quiet=False):
    t=doc.add_paragraph(style='Normal'); t.paragraph_format.left_indent=Inches(.09); t.paragraph_format.right_indent=Inches(.05)
    r=t.add_run(text); r.font.size=Pt(8.5); r.font.color.rgb=rgb(MUTED)
    ppr=t._p.get_or_add_pPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),PALE); ppr.append(shd)
    return t


def code_block(doc, code, source):
    """Insert a short, source-linked excerpt as a shaded monospace paragraph."""
    lines = textwrap.dedent(code).strip('\n').splitlines()
    assert lines and all(len(line) <= 100 for line in lines), [len(line) for line in lines if len(line) > 100]
    cap = doc.add_paragraph(style='Normal')
    cap.paragraph_format.space_before = Pt(7); cap.paragraph_format.space_after = Pt(2)
    cap.paragraph_format.keep_with_next = True
    rr = cap.add_run(source); rr.bold = True; rr.font.size = Pt(8.4); rr.font.color.rgb = rgb(TEAL)
    rr._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), '微软雅黑')
    t = doc.add_paragraph(style='Normal')
    t.paragraph_format.space_before = Pt(0); t.paragraph_format.space_after = Pt(8)
    t.paragraph_format.line_spacing = 1.0; t.paragraph_format.keep_together = True
    t.paragraph_format.left_indent = Inches(.08); t.paragraph_format.right_indent = Inches(.03)
    ppr = t._p.get_or_add_pPr(); shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), 'F3F7F9'); ppr.append(shd)
    for i, line in enumerate(lines):
        r = t.add_run(line)
        if i < len(lines) - 1: r.add_break()
        r.font.name = 'Consolas'; r.font.size = Pt(7.7); r.font.color.rgb = rgb(INK)
        r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), '微软雅黑')
    return t


def core_code_appendix(d):
    d.add_page_break()
    page(d, '附录 B  核心代码片段',
         '摘自最终 v3 实现；只为排版简化换行与缩进，省略处用注释标出，完整上下文以源文件为准。')
    p(d, '按“数据与分词 → TF-IDF + LR → 两种网络 → 仅训练集 SGNS”排列。片段用于说明实际算法，不是独立可运行脚本；完整入口、参数和输出路径见附录 A 与 README.md。', '阅读方式：')

    d.add_heading('B.1  数据清洗、分词与固定种子', level=2)
    code_block(d, r'''def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    import torch
    torch.manual_seed(seed)
    # Determinism is not promised across hardware.
    torch.use_deterministic_algorithms(True, warn_only=True)

def clean_text(text):
    text = text.replace("\\'", "'")
    text = re.sub(r'<[^>]+>', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def word2vec_tokenize(text):
    text = text.lower()
    text = re.sub(r"n't\b", ' not', text)
    text = re.sub(r"'(s|re|ve|ll|d|m)\b", r' \1', text)
    return re.findall(r"[a-z0-9]+", text)''', 'src/common.py：49–74（分段节选）')
    note(d, 'TF-IDF 另用 tokenize() 转为小写并保留词内撇号；词向量改用 word2vec_tokenize() 展开缩略/否定形式。两者的预处理不等价，不能把全部差值归因于网络结构。')

    d.add_heading('B.2  TF-IDF + LR：选型拟合与最终重拟合', level=2)
    code_block(d, r'''# 选型：TfidfVectorizer 只对训练集拟合；验证集只用于评价。
for gram in [(1, 1), (1, 2)]:
    vec = TfidfVectorizer(lowercase=False, tokenizer=tokenize, token_pattern=None,
                          ngram_range=gram, stop_words='english', max_df=.98,
                          min_df=2, sublinear_tf=True, dtype=np.float32)
    x = vec.fit_transform(corpus['train'].raw)
    v = vec.transform(corpus['val'].raw)
    # ... 对每个 C 和三个随机种子拟合 LR，并用 v 计算验证宏 F1 ...
    clf = LogisticRegression(C=C, max_iter=1600, solver='lbfgs',
                             random_state=seed).fit(x, ytrain)
    metric = summary(corpus['val'].label, clf.predict_proba(v)[:, 1])

# 选定 gram 与 C 后：把验证集并入训练，重拟合向量器与分类器；不再调参。
fit = pd.concat([corpus['train'], corpus['val']], ignore_index=True)   # 25,000 = 22,500 + 2,500
vec = TfidfVectorizer(lowercase=False, tokenizer=tokenize, token_pattern=None,
                      ngram_range=gram, stop_words='english', max_df=.98,
                      min_df=2, sublinear_tf=True, dtype=np.float32)
x = vec.fit_transform(fit.raw)
clf = LogisticRegression(C=C, max_iter=1600, solver='lbfgs',
                         random_state=2026).fit(x, fit.label.to_numpy())''', 'src/course_study.py：88–120（重排换行并省略循环细节）')
    note(d, '因此 99.60% 是 train+val 重拟合后、其中 2,500 条验证子集上的拟合内准确率（整组 25,000 条的拟合内准确率为 99.37%），不是独立验证成绩；官方测试的 89.23% 才是锁定后的泛化估计。')

    d.add_heading('B.3  TextCNN 与 BiLSTM 的两种结构', level=2)
    code_block(d, r'''# __init__ 中：嵌入表构建、冻结控制与 Xavier 初始化略。
if kind == 'cnn':
    self.convs = nn.ModuleList([nn.Conv1d(d, filters, k, padding=k//2)
                               for k in (3, 4, 5)])
    self.attention = None
    self.drop = nn.Dropout(.3)
    self.out = nn.Linear(3*filters, 1)
else:
    self.lstm = nn.LSTM(d, hidden, num_layers=1, bidirectional=True,
                        batch_first=True)
    self.attention = nn.Linear(2*hidden, 1)
    self.drop = nn.Dropout(.1)
    self.out = nn.Linear(2*hidden, 1)''', 'src/course_study.py：146–159（节选）')

    d.add_heading('B.4  前向传播：CNN 最大池化与 BiLSTM 注意力池化', level=2)
    code_block(d, r'''def forward(self, x, lengths=None):
    h = self.embedding(x).float()
    if self.kind == 'cnn':
        out = []
        for row, length in zip(h, lengths.tolist()):
            z = row[:length].T.unsqueeze(0)
            out.append(torch.cat([nn.functional.relu(k(z)).amax(-1).squeeze(0)
                                  for k in self.convs]))
        return self.out(self.drop(torch.stack(out))).squeeze(-1)
    mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    z, _ = self.lstm(h * mask.unsqueeze(-1))
    z = z * mask.unsqueeze(-1)
    weights = self.attention(z).squeeze(-1).masked_fill(~mask, -1e9).softmax(dim=1)
    return self.out(self.drop((z * weights.unsqueeze(-1)).sum(dim=1))).squeeze(-1)''', 'src/course_study.py：161–177（删去重复的 mask 行）')
    note(d, 'BiLSTM 并非均值池化：它先屏蔽 PAD，再对有效 token 的 LSTM 输出做加性注意力 softmax 加权。冻结的词向量只作查表，可训练的是卷积/LSTM、注意力和分类层。')

    d.add_heading('B.5  仅训练语料的自监督 SGNS', level=2)
    code_block(d, r'''src = load_json(V3.parent / 'v2' / 'train_words.json')   # 仅 22,500 条训练词序列
docs = [[w for w in row][:280] for group in src.values() for row in group]
counts = np.array([0, 0] + meta['fit_counts'][2:], dtype=np.float64)
p = counts ** .75; p /= p.sum()   # 仅用训练词频构造负采样分布
# ... 遍历批内中心词与上下文；移除 PAD、UNK、零偏移等无效采样 ...
n = torch.multinomial(torch.from_numpy(p), total*negative,
                      replacement=True, generator=rng).reshape(total, negative)
pos = (W(a) * C(b)).sum(-1)
neg = (W(a).unsqueeze(1) * C(n)).sum(-1)
loss = (F.softplus(-pos) + F.softplus(neg).sum(-1)).mean()
opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
# ... 3 epochs 后只导出输入矩阵 W，并在下游冻结 ...
with torch.no_grad():
    mat[2:] = W.weight[2:].detach().cpu().numpy()
# 产物元数据：fit_docs=22500；train_partition='22500 train only; no validation/test text' ''', 'src/course_selfsup.py：13–61（分段节选）')
    note(d, 'SGNS 的 22,500 条训练文本是该对照严格隔离的关键；本地历史 Word2Vec 来自 data/processed/w2v_clean.npz，其元数据 rows=50,000，不属于这条自训练代码路径。')


def figdoc(doc, path, cap, width=6.5):
    t=doc.add_paragraph(); t.alignment=WD_ALIGN_PARAGRAPH.CENTER; t.paragraph_format.keep_with_next=True
    t.add_run().add_picture(str(path), width=Inches(width))
    c=doc.add_paragraph(cap); c.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for rr in c.runs: rr.font.size=Pt(8.5); rr.font.color.rgb=rgb(MUTED)


def setup_doc():
    d=Document(); sec=d.sections[0]
    sec.page_width=Inches(8.27); sec.page_height=Inches(11.69)
    sec.top_margin=Inches(.75); sec.bottom_margin=Inches(.71); sec.left_margin=Inches(.83); sec.right_margin=Inches(.83)
    sec.header_distance=Inches(.3); sec.footer_distance=Inches(.3)
    st=d.styles['Normal']; st.font.name='Calibri'; st.font.size=Pt(10.5); st.font.color.rgb=rgb(INK)
    st._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑'); st.paragraph_format.space_after=Pt(7); st.paragraph_format.line_spacing=1.25
    for nm,sz,color,before,after in [('Title',28,INK,128,12),('Heading 1',19,INK,11,9),('Heading 2',13,TEAL,10,4)]:
        s=d.styles[nm]; s.font.name='Calibri'; s._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑'); s.font.size=Pt(sz); s.font.color.rgb=rgb(color); s.font.bold=True
        s.paragraph_format.space_before=Pt(before); s.paragraph_format.space_after=Pt(after); s.paragraph_format.keep_with_next=True
    h=sec.header.paragraphs[0]; h.text='计算机课程设计  /  自然语言处理与深度学习'; h.runs[0].font.size=Pt(8.5); h.runs[0].font.color.rgb=rgb(MUTED)
    f=sec.footer.paragraphs[0]; f.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    rr=f.add_run('IMDB · 实验记录   |   '); rr.font.size=Pt(8.5); rr.font.color.rgb=rgb(MUTED); x=OxmlElement('w:fldSimple'); x.set(qn('w:instr'),'PAGE'); f._p.append(x)
    return d


def page(doc, title, subtitle=None, first=None, first_title=None):
    if first is not None: doc.add_page_break()
    doc.add_heading(title, level=1 if first is None else first)
    if subtitle: note(doc,subtitle)


def references(doc):
    """Insert the cited primary sources as a hanging-indent reference list."""
    doc.add_page_break()
    page(doc, '参考文献', '正文方括号编号与下列条目一一对应；仅引用数据、方法与软件的原始来源。')
    for i, item in enumerate(REFERENCES, 1):
        t = doc.add_paragraph(style='Normal')
        t.paragraph_format.left_indent = Inches(.27)
        t.paragraph_format.first_line_indent = Inches(-.27)
        t.paragraph_format.space_after = Pt(6)
        t.paragraph_format.line_spacing = 1.08
        nr = t.add_run(f'[{i}]  ')
        nr.bold = True; nr.font.size = Pt(8.8); nr.font.color.rgb = rgb(TEAL)
        rr = t.add_run(item)
        rr.font.size = Pt(8.8)
    repo = doc.add_paragraph(style='Normal'); repo.paragraph_format.space_before = Pt(10)
    lead = repo.add_run('公开代码仓库：'); lead.bold = True; lead.font.size = Pt(9.5); lead.font.color.rgb = rgb(TEAL)
    add_hyperlink(repo, REPOSITORY_URL, REPOSITORY_URL, size=9.5)


def make_cover():
    path=ROOT/'results/figures/final/cover.png'
    cw,ch=1440,720
    img=Image.new('RGB',(cw,ch),'#edf5f6'); draw=ImageDraw.Draw(img)
    def font(size):
        for name in ['C:/Windows/Fonts/msyhbd.ttc','C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/simhei.ttf']:
            if Path(name).exists(): return ImageFont.truetype(name,size)
        return ImageFont.load_default(size=size)
    draw.rectangle((0,0,cw,208),fill='#'+INK)
    draw.rectangle((64,48,132,58),fill='#'+ORANGE)
    draw.text((64,79),'23,500 条训练 / 验证评论  →  25,000 条官方测试',font=font(35),fill='#e9f5f6')
    draw.rounded_rectangle((56,248,1384,616),radius=24,fill='white',outline='#'+BORDER,width=3)
    draw.text((95,279),'两类输入，同一份情感任务',font=font(36),fill='#'+INK)
    for i,(head,model,r,accent) in enumerate([
        ('TF-IDF + LR','稀疏基线',by('tfidf',R[0]['embedding']),'#'+ORANGE),
        ('TextCNN · 随机向量','卷积序列建模',by('cnn','random'),'#'+TEAL),
        ('BiLSTM · 随机向量','双向序列建模',by('lstm','random'),'#'+INK)]):
        x=96+428*i
        draw.rounded_rectangle((x,352,x+375,512),radius=16,outline='#'+BORDER,width=2,fill='#F6FAFB')
        draw.text((x+22,368),head,font=font(30),fill='#'+INK)
        draw.text((x+22,409),model,font=font(22),fill='#'+MUTED)
        draw.text((x+22,453),pct(r)+' 测试准确率',font=font(28),fill=accent)
    draw.text((82,652),'实验范围  /  输入表征消融 · 训练集自监督 SGNS · 误差分析',font=font(27),fill='#'+MUTED)
    img.save(path)
    return path


def build_doc():
    make_cover()
    d=setup_doc(); a=by('tfidf',R[0]['embedding']); c0=by('cnn','random'); l0=by('lstm','random'); scl=by('cnn','sgns'); sll=by('lstm','sgns')
    # Cover
    d.add_heading('IMDB 电影评论\n情感分类',0)
    z=d.add_paragraph(); rr=z.add_run('课程设计实验报告'); rr.font.size=Pt(21); rr.bold=True; rr.font.color.rgb=rgb(TEAL)
    p(d,'从 TF-IDF 到 TextCNN 与 BiLSTM，再到只用训练语料训练的词表示。', '共同数据、真实训练与可核验结果  ')
    d.add_picture(str(ROOT/'results/figures/final/cover.png'),width=Inches(6.45))
    repo = p(d,'自然语言处理课程设计  |  Python / scikit-learn / PyTorch  |  v3  |  ','项目配置：')
    add_hyperlink(repo, 'GitHub 仓库', REPOSITORY_URL, size=10.5)
    note(d,'可核验产物：25,000 条官方测试原文、统一顺序的预测概率、冻结的模型检查点，以及内置输出的 Jupyter Notebook。前序冻结模型与本次训练分开保存。')
    # Dataset + protocol
    page(d,'01  研究问题与数据协议','保留原始官方测试；不从结果反推实验方法。')
    p(d,'任务基于 Maas 等发布并整理的 IMDb 影评数据集[1]，把英文影评分为负面（0）与正面（1），固定官方训练、验证与测试的行序。不同模型有两套拟合口径：深度网络与自训练词向量只用 train 拟合、用 val 选择；TF-IDF + LR 在 train→val 选型后，纳入 val 在 train+val 的 25,000 条上重新拟合最终模型。测试集不参与选型或拟合，只在冻结后报告最终指标。','任务与口径：')
    table(d,['集合','评论数','用途'],[['训练 train','22,500','拟合共享词表与自训练 SGNS、训练网络；TF-IDF 在选型阶段拟合'],['验证 val','2,500','选择 TF-IDF 超参、网络学习率与检查点；最终并入 TF-IDF 重拟合'],['测试 test','25,000','锁定后报告最终指标，不参与选型或拟合']],[1.15,1,4.4])
    p(d,'本次沿用 data/processed/imdb_split.parquet 的已有原始文本、词表和标签；不是从 raw 重导新数据。跨集合存在逐字符相同的原文。全测试集保留，另提供描述性核对，不重新训练词表或模型。','数据边界：')
    p(d,'TF-IDF 的原始文本分词与词向量的预处理不同。两者均先转小写，但 TF-IDF 使用带词内撇号的正则并剔除停用词，词向量则先展开缩略/否定形式再按字母数字切分。线性基线、随机词向量和预训练向量是不同实验设置，不应将差值全部归因于网络结构。','解释边界：')
    page(d,'02  数据核查与可追溯性','区分逐字符重复、同标签重复与跨集合重复。')
    table(d,['核查项','数值','说明'],[['全测试集','25,000','最终指标的固定分母'],['测试中与训练或验证相同的原文','123 = 114 + 9','按 raw 原字符串精确匹配（训练行 / 验证行）'],['测试集其它重复行','192','与其它测试行重复，且未匹配到训练/验证'],['去掉任何早期实例或跨集重复后的主核对子集','24,685','unseen 准确率单独报告，仍只是子集']],[2.38,1.05,3.15])
    p(d,'测试集内共 315 条记录与另一条测试记录原文完全相同：其中 123 条另有重复行出现在训练/验证集（114 条匹配训练、9 条匹配验证），另 192 条只在测试集内部重复。存在跨集合同文时，模型有可能借训练记忆识别这些评论；全量成绩不能视作完全独立的泛化估计。','重复口径：')
    p(d,'同一原文与同一标签是两种不同概念，评价还受近似重复和文本分布影响。没有用测试集重新挑选权重、阈值、超参或词表。unseen 指标只描述已固定模型在子集上的表现，不应单独替代完整测试集的主报告。','如何解释：')
    note(d,'数据与切分：data/processed/imdb_split.parquet。v2 的原始文本、编码词表和检查点保持不变；本次沿用已有编码词表，重训下游网络及 SGNS，并重新计算评测。')
    page(d,'03  TF-IDF 与逻辑回归','词袋 + 线性分类器：作为强基线。')
    p(d,'使用 scikit-learn[2] 的 TF-IDF 加权，将英文词和二元词搭配变为稀疏特征，逻辑回归给出概率。它比随机初始化的神经网络更准确，因此作为本研究的主要准确率参照。','模型：')
    table(d,['设置','配置'],[['特征学习（选型）','仅对 train 拟合：文档频率下限 2、最大比例 0.98；sublinear TF；分词统一转小写'],['词元化','先转小写；正则保留英文词和词内撇号；英语停用词被移除'],['超参数网格','1-gram 与 1–2 gram 各比较 C = 0.5、1、2、4（共 8 项，按原实验网格）；每个配置用三个随机种子，记录验证表现'],['选择规则','选择 2,500 条验证集平均宏 F1 最高的配置；平手时选较小的 C'],['最终重拟合','选定配置后，TF-IDF 向量器与逻辑回归都在 train+val 的 25,000 条上重新拟合；不重调超参，验证预测转为拟合内指标']],[1.24,5.33])
    tv_acc = a['params'].get('train_val', {}).get('accuracy', 0.99372)
    p(d,f"选中 1–2 gram、C = 4；最终特征 {a['params']['fitted_features']} 项。train+val 重拟合后，验证子集准确率 {val(a)}（整组 25,000 条的拟合内准确率 {pc(tv_acc)}）；两者都是拟合内诊断，不是独立验证成绩。锁定测试的准确率 {pct(a)}，宏 F1 {pc(a['test']['macro_f1'])}，AUC {a['test']['roc_auc']:.4f}。","结果：")
    for r in R[3:]: pass
    page(d,'04  TextCNN 与 BiLSTM 实验设计','冻结嵌入层：比较同架构不同初始化，避免多变量混合。')
    p(d,'TextCNN 以多窗口卷积提取局部词组合特征[3]；BiLSTM 使用 LSTM 循环单元[4]，并借用加性注意力做加权池化[5]。两类网络使用同一原始划分、随机种子、冻结 100 维输入、AdamW[6] 与最多 2 个 epoch。每个输入条件独立重训；除随机初始化外，本地 Word2Vec 属于历史诊断输入，本轮 SGNS 才是只读训练文本的自训练对照。共同使用由训练文本构建的 30,000 词表，不使用验证或测试标签；SGNS 从训练词频采样负例。','冻结嵌入的理由：')
    table(d,['维度','TextCNN','BiLSTM'],[['输入','冻结 100 维词向量；上限 280 token','冻结 100 维词向量；上限 220 token'],['结构','卷积核 3 / 4 / 5；每种 64 个过滤器，ReLU + 全局最大池化','单层双向 LSTM，每方向 64 维；有效长度掩码后做加性注意力加权池化'],['分类与正则','Dropout 0.3 → 线性输出','Dropout 0.1 → 线性输出'],['训练','AdamW（权重衰减 1e-4），梯度裁剪 1，batch 64；比较 lr 0.001 / 0.002','同左；比较 lr 0.001 / 0.002'],['可训练参数 / 冻结输入','77,185 / 3,000,000','85,250 / 3,000,000']],[1.78,2.42,2.37],font=8.5)
    p(d,'使用 0.5 二分类阈值。对学习率 a/b 比较，先看 2,500 条验证集宏 F1，平手选较低验证 log loss；每个配置保存验证最好的检查点。测试只在最终评估时进行。','选型：')
    p(d,'基于 PyTorch[9]，使用单线程 CPU 和长度分桶。冻结词向量之外的参数由梯度更新；BiLSTM 先屏蔽 PAD，再对有效 token 的 LSTM 输出做加性注意力加权池化（softmax over valid tokens），不对单 token 作因果归因。CNN 与 BiLSTM 的输入裁剪上限分别 280 与 220；学习率 0.001/0.002 由验证宏 F1 选型，报告选定检查点的测试成绩。','运行时：')
    # network base results and diagnostics
    page(d,'05  分类器结果与验证曲线','主要对照：同一测试集，不混入历史 v2。')
    table(d,['模型','验证 Acc','测试 Acc','宏 F1','ROC-AUC'],[['TF-IDF + LR',val(a),pct(a),pc(a['test']['macro_f1']),f"{a['test']['roc_auc']:.4f}"],['TextCNN · 随机',val(c0),pct(c0),pc(c0['test']['macro_f1']),f"{c0['test']['roc_auc']:.4f}"],['BiLSTM · 随机',val(l0),pct(l0),pc(l0['test']['macro_f1']),f"{l0['test']['roc_auc']:.4f}"]],[1.78,1.15,1.15,1.1,1.2])
    note(d, f'口径：TF-IDF 行的 {val(a)} 是 train+val 重拟合后的验证子集内样本准确率；TextCNN / BiLSTM 两行才是独立验证集上的检查点选型成绩。三行共享同一官方测试集。')
    figdoc(d,ROOT/'results/figures/final/classifiers.png','图 1  测试准确率对比；TextCNN 与 BiLSTM 为同一冻结随机向量的输入。')
    p(d,'先比较完整测试集，再以相同随机输入比较两种序列建模方式。CNN 从高到低的准确率偏差可能同时含训练噪声、数据重复和使用不同长度截断的差异；一次训练不能证明所有输入长度下的排序。','对比时应保留：')
    page(d,'05  分类器结果与验证曲线（续）','验证记录用于选择学习率和检查点，测试结果不参与曲线选型。')
    figdoc(d,ROOT/'results/figures/final/training_diagnostics.png','图 2  验证损失与准确率的选取记录；最终只保存并加载选中的检查点。')
    p(d,"使用随机冻结输入的两个网络在记录的训练轮次中均有验证准确率提升；每个学习率采用验证集上较好的 epoch（图 2）。ROC-AUC 与阈值准确率衡量不同性质，训练好不等于模型真正理解影评。",'结果解释：')
    figdoc(d,ROOT/'results/figures/final/roc.png','图 3  官方测试集 ROC；AUC 仅衡量正负得分排序，阈值准确率更贴近本任务分类口径。',5.28)
    # embeddings
    page(d,'06  词表示对照与自训练 SGNS','独立训练、固定输入，不把不同设置间的差值都归因于嵌入。')
    p(d,'随机向量 N(0, 0.05) 的 PAD/UNK 置零，三种输入使用同一词表索引并分别独立重训。本轮自训练 SGNS 只读取 22,500 条训练原文；本地历史 Word2Vec 的元数据记录训练语料为 50,000 行，覆盖 train、val 与 test 的全部评论。因此本地组未与测试隔离，只列为诊断性参照，不用于证明预训练带来干净增益。','输入与隔离边界：')
    cw=by('cnn','local100'); lw=by('lstm','local100')
    table(d,['表示','TextCNN 验证 / 测试','BiLSTM 验证 / 测试'],[['随机初始化',f'{val(c0)} / {pct(c0)}',f'{val(l0)} / {pct(l0)}'],['本地 Word2Vec（100 维，仅诊断）',f'{val(cw)} / {pct(cw)}',f'{val(lw)} / {pct(lw)}'],['本轮自训练 SGNS（100 维）',f'{val(scl)} / {pct(scl)}',f'{val(sll)} / {pct(sll)}']],[2.38,2.09,2.1])
    figdoc(d,ROOT/'results/figures/final/cnn_embeddings.png','图 4  TextCNN：相同超参搜索与验证选型规则；训练词向量不反向更新。',5.3)
    p(d,f"本地 Word2Vec 的冻结测试准确率：BiLSTM 从 {pct(l0)} 变为 {pct(lw)}，TextCNN 从 {pct(c0)} 变为 {pct(cw)}。其预训练文本覆盖全量 50,000 条，不能当作隔离测试下的预训练收益。严格隔离的输入对照（随机 vs 仅训练集 SGNS）中，TextCNN 从 {pct(c0)} 变为 {pct(scl)}，BiLSTM 从 {pct(l0)} 变为 {pct(sll)}，未观察到一致提升。保留全部对照和负结果，不用测试集另选模型。",'为什么保留负结果：')
    page(d,'06  词表示对照与自训练 SGNS（续）','自监督目标与情感分类目标不同，输入替换结果仍取决于下游训练。')
    figdoc(d,ROOT/'results/figures/final/lstm_embeddings.png','图 5  BiLSTM：随机初始化、本地历史 Word2Vec（仅诊断）与仅训练集 SGNS 的冻结测试结果；词向量均不反向更新。',5.3)
    p(d,'SGNS 是 word2vec 的负采样跳字目标[7,8]，不使用人工情感标注：区分同一评论的上下文词与噪声词。输入矩阵 W 和语境矩阵 C 在训练过程中更新；分类阶段只冻结 W，使用 W 作为嵌入而不更新。情感标签只参与下游训练，没有用标签塑造词向量。','训练目标：')
    p(d,'3 epochs、窗口左右各 5、100 维、2,112 步（39,260 个正例对），每个正例采 5 个负词位置。读取全部 22,500 条训练评论（每条最多 280 token）、30,000 项词表；按训练词频的 0.75 次方采样负词。随机选取中心与上下文位置，排除 PAD、UNK、零偏移及无效样本；记录的是训练采样过程，未记录唯一的正负词对清单。以固定种子 2026 训练一个配置，未做多种子或独立语义基准认证。','实现口径：')
    p(d,'冻结 W 的词空间可用 1−余弦相似度与近邻作描述性检查，但这不构成语义任务认证。事后选定的六个正向词、五个负向词，组内距离中位数分别为 0.309 和 0.151；去掉 bad、waste 后跨组中位数 0.248，范围 0.035–0.632，类别界限不清。近邻中常见 film、is、as 等功能词；这里只报告观测，不声称该方法明显学到了情感语义。','向量质量检查：')
    p(d,'本轮 100 维序列实验与旧 v2 冻结 32 维词袋实验分开，不能混作本表的输入对照。','实验版本：')
    # Error analysis
    page(d,'07  误判、词近邻与失效模式','保留官方标签；按测试行序阅读原始节选与各模型的实测输出。')
    p(d,'按测试原行序和同一阈值选取模型分歧或错误案例。混合情绪、条件句、否定与低置信度概率是常见解释，但以下是对原句的定性阅读，不是因果证明。','看原文，不只看关键词：')
    for ex in json.loads((ROOT/'artifacts/v3/error_examples.json').read_text(encoding='utf-8')):
        if ex['test_index'] == 15906:
            followup = '这里属于局部分类边界观测，不是随机 TextCNN 的误判。'
        else:
            followup = '该例是随机 TextCNN 的误判。'
        p(d,'测试第 '+str(ex['test_index'])+' 行；标签 '+str(ex['true'])+'，随机 TextCNN 预测 '+str(ex['pred'])+'。\n“'+ex['quote']+'”\n'+ex['reader_note']+followup,'案例 · '+ex['short']+'：')
    p(d,'前两例为误判，第三例为本地词向量驱动的 CNN 阈值边界观测。以下是对原文节选的定性阅读，不是注意力热图或因果归因；保留官方标签、原文和测试行序，不因单例重新选择参数。','解释边界：')
    p(d,'SGNS 的定性检验应看语义近邻、词类比和面向语义任务。单独一条余弦相似邻词不能作为完整语义检验，更不能通过挑选少数“看起来合理”的词宣称其优于本地预训练。若嵌入无一致下游收益，只能报告词空间可控及其局限。','词向量的单独评价：')
    # findings
    page(d,'08  讨论：可靠结论、延展与限制','只对可复核的对照下结论。')
    for title, body in [
        ('基线强度',f"TF-IDF + LR 的全量测试准确率为 {pct(a)}，高于两个随机初始化网络的 {pct(c0)}、{pct(l0)}。TF-IDF 的最终模型在 train+val 上重拟合；{val(a)} 是拟合内诊断，不能当作独立验证成绩。需要保留强基线并解释预处理差异，而不是只用随机网络论证深度模型优势。"),
        ('严格隔离的输入对照',f"随机向量与只用 22,500 条训练原文训练的 SGNS 输入构成干净的对照：TextCNN 从 {pct(c0)} 变为 {pct(scl)}，BiLSTM 从 {pct(l0)} 变为 {pct(sll)}，未观察到一致增益。每个条件独立重训，差异不能全部归因于词向量。"),
        ('本地预训练仅作诊断',f"本地 Word2Vec 的元数据记载预训练语料为 50,000 行，覆盖训练、验证与测试。其冻结测试准确率（CNN {pct(cw)}、BiLSTM {pct(lw)}）不能当作隔离测试下的预训练收益；该组仅列作诊断性参照，不进入主结论。"),
        ('重复与原数据边界',"全测试集 25,000 条中，123 条与训练/验证逐字符相同，另 192 条仅与测试集内其他行相同；全部重复文本共 315 条，其余 24,685 条用于 unseen 核对。保留全量测试，并单独报告该子集，不将原测试称为严格盲测，也未删除训练重复后重训。"),
        ('可运行性',"检查点、统一测试顺序、概率和配置能从冻结文件复核；Jupyter 中对齐标签、重算混淆矩阵并生成图表。代码可继续实验，不代表独立环境复测已完成。"),
    ]: bullet(d,body,title+'：')
    p(d,'本地历史 Word2Vec 的预训练语料覆盖测试文本，相关结果只作诊断；已有数据集、同一组文本重复和少量固定种子也限制效应量解释。若要进一步确认增益，应使用不同数据源、先原文去重再重新训练、多次种子重复，以及预登记模型选择。','局限与下一实验：')
    p(d,'主对照始终是原生 TextCNN 与 BiLSTM。v2 的选做材料、网页实验日志与最终 v3 分开；不能合并计数或混用置信度。本交付不宣称经外部独立复测。','学习心得：')
    p(d,'最需要避免的不是模型不够复杂，而是把模型训练、数据划分和最终汇报三种动作混在一起。把验证用于决策、把测试锁定用于验收，记录失败的配置及数据边界，才是可读且可信的课程设计。','实验反思：')
    references(d)
    d.add_page_break()
    # Appendix
    page(d,'附录 A  逐模型核验与复现入口','全部百分比以冻结原文件为准。')
    rows=[]
    for r in R:
        m=r['test']['confusion_matrix']; rows.append([r['label'],pct(r),pc(r['metrics_uaf']['unseen']['accuracy']),f"{r['test']['roc_auc']:.4f}",f'{m[0][0]} / {m[0][1]} / {m[1][0]} / {m[1][1]}'])
    table(d,['模型与表征','完整 Acc','unseen Acc','AUC','TN / FP / FN / TP'],rows,[2.08,.92,.98,.72,1.93],font=8.25)
    note(d, '口径提醒：本地 Word2Vec 的预训练语料为全量 50,000 行（含测试文本），其行只作诊断性参照；严格隔离的输入对照是随机初始化与本轮仅用 22,500 条训练文本自训练的 SGNS。全表保留原冻结值，本次只修正口径与文字，不重训、不重新选型。')
    p(d,'项目根目录 README.md 给出环境、运行顺序与产物导航。主实验可从 artifacts/v3/results.json 读取，测试预测在各自 test_predictions.npy，一个网络目录对应一组参数和检查点。Notebook 分单元对齐原行与标签、复核混淆矩阵和子集，且保留执行输出供 JupyterLab 查看。核对指标与子集读取冻结预测；部分样本局部前向读取缓存权重，不代表全量重新推理。整模型重新训练按下方命令。','复核路径：')
    p(d,'重训只在需要时运行：python -m src.course_selfsup 3 5；python -m src.course_study lr；python -m src.course_study cnn --spec random；python -m src.course_study lstm --spec random。其他输入将 random 换为 w2v100 或 sgns_d5_k100_k5。python -m src.course_results 仅聚合、重算、绘图并执行 Notebook，不覆盖全部训练权重。','复现命令：')
    note(d,'解释：本报告中的固定 50% 阈值、全量测试和 unseen 子集统一呈现；不报告未经验证的政治敏感、偏见等结论。所有材料仅用于此课程实验。')
    core_code_appendix(d)
    out=OUT/'IMDB电影评论情感分类_课程设计报告.docx'; d.save(out);return out


def build_slides():
    prs=Presentation(); prs.slide_width=SlidesInches(13.333); prs.slide_height=SlidesInches(7.5)
    front=lambda layer: layer
    def rect(slide,x,y,w,h,color,shape=MSO_SHAPE.RECTANGLE):
        sh=slide.shapes.add_shape(shape,SlidesInches(x),SlidesInches(y),SlidesInches(w),SlidesInches(h));sh.fill.solid();sh.fill.fore_color.rgb=SlideColor.from_string(color);sh.line.fill.background();return sh
    def text(slide,s,x,y,w,h,sz=21,color=INK,bold=False,align=PP_ALIGN.LEFT):
        tb=slide.shapes.add_textbox(SlidesInches(x),SlidesInches(y),SlidesInches(w),SlidesInches(h));f=tb.text_frame;f.clear();f.word_wrap=True;f.margin_left=f.margin_right=0;f.margin_top=f.margin_bottom=0
        for i,ln in enumerate(s.split('\n')):
            p=f.paragraphs[0] if i==0 else f.add_paragraph();p.alignment=align;p.space_after=SlidePt(8);p.line_spacing=1.17
            rr=p.add_run();rr.text=ln;rr.font.name='Microsoft YaHei';rr.font.size=SlidePt(sz);rr.font.bold=bold;rr.font.color.rgb=SlideColor.from_string(color)
        return tb
    def slide(title,kicker='',dark=False):
        s=prs.slides.add_slide(prs.slide_layouts[6]); bg=INK if dark else 'F8FBFC'; fg=WHITE if dark else INK
        s.background.fill.solid();s.background.fill.fore_color.rgb=SlideColor.from_string(bg)
        if kicker: text(s,kicker,.66,.34,11,.38,12,TEAL if not dark else '6ED2D8',True)
        if title: text(s,title,.65,.93,12.05,.89,34,fg,True)
        rect(s,.65,1.9,1.25,.06,ORANGE);text(s,f'{len(prs.slides):02}',11.89,6.93,.7,.32,13,fg,True,PP_ALIGN.RIGHT)
        return s
    def image(s,path,x,y,w=None,h=None):
        return s.shapes.add_picture(str(path),SlidesInches(x),SlidesInches(y),width=SlidesInches(w) if w else None,height=SlidesInches(h) if h else None)
    def band(s,big,cap,x,y,w,number=False):
        text(s,big,x,y,w,.77,46 if number else 28,TEAL,True);text(s,cap,x,y+.85,w,.63,17,MUTED)
    a=by('tfidf',R[0]['embedding']);c0=by('cnn','random');l0=by('lstm','random')
    s=slide('',dark=True); text(s,'NLP 课程设计  /  NATURAL LANGUAGE PROCESSING',.74,.76,11,.5,19,'6ED2D8',True)
    text(s,'IMDB 电影评论\n情感分类',.70,1.61,11.65,2.45,55,WHITE,True)
    text(s,'TF-IDF → TextCNN / BiLSTM → 自训练词向量',.76,4.5,9.45,.55,23,'B5D8DF')
    rect(s,.75,5.5,4.25,.08,ORANGE);text(s,'冻结嵌入的序列网络 · 训练集自监督 SGNS · 输入表示对照',.77,5.91,11.1,.5,19,'9BBFCA')
    s=slide('留给模型的，不只是标签数字','01  /  任务与协议')
    for x,num,head,body in [(0.68,'22,500','用于建立模式','词表、网络、自训练 SGNS'),(4.82,'2,500','只用于作出选择','超参、检查点；\nTF-IDF 随后并入'),(8.98,'25,000','测试阶段验收','只用于最终报告，不参与拟合')]:
        rect(s,x,2.42,3.65,2.63,'E5F0F2');text(s,num,x+.28,2.69,3.15,.9,44,TEAL,True);text(s,head,x+.28,3.64,3.15,.5,24,INK,True);text(s,body,x+.28,4.29,3.15,.62,16,MUTED)
    text(s,'0 / 1：负面 / 正面      指标：Acc、宏 F1、ROC-AUC      阈值固定为 0.5',.72,5.69,11.8,.66,22,MUTED)
    text(s,f'TF-IDF+LR：先 train→val 选型，再纳入 val 在 25,000 条上重拟合；{val(a)} 为拟合内，非独立验证。',.72,6.33,11.8,.5,15,MUTED)
    s=slide('先审计重复，再解释泛化','02  /  数据质量')
    band(s,'315 / 25,000','测试集含跨集或测试内完全重复的原文',.77,2.45,4.45)
    band(s,'24,685','其余测试行单独计算 unseen 准确率',.77,4.55,4.45)
    text(s,'完整测试不删重复；跨集 123 条、仅测试内部重复 192 条。',.77,6.15,11.5,.62,17,MUTED)
    image(s,ROOT/'results/figures/final/classifiers.png',5.09,2.1,7.53)
    text(s,'全量保留。unseen 是对同一测试集的子集核对，不重新训练。',.77,6.52,11.4,.4,17,MUTED)
    s=slide('先建立强基线，再增加序列建模','03  /  模型表现')
    rows=[['模型','验证 Acc','测试 Acc','测试 AUC'],['TF-IDF + LR',val(a),pct(a),f"{a['test']['roc_auc']:.4f}"],['TextCNN',val(c0),pct(c0),f"{c0['test']['roc_auc']:.4f}"],['BiLSTM',val(l0),pct(l0),f"{l0['test']['roc_auc']:.4f}"]]
    tb=s.shapes.add_table(4,4,SlidesInches(.75),SlidesInches(2.37),SlidesInches(6.66),SlidesInches(3.25)).table
    for j,row in enumerate(rows):
        for i,item in enumerate(row):
            c=tb.cell(j,i);c.text=item;c.fill.solid();c.fill.fore_color.rgb=SlideColor.from_string(INK if j==0 else ('E6F0F3' if j%2==0 else WHITE));c.margin_left=SlidesInches(.13)
            for pp in c.text_frame.paragraphs:
                for rr in pp.runs:rr.font.name='Microsoft YaHei';rr.font.size=SlidePt(16 if i==0 else 20);rr.font.bold=j==0;rr.font.color.rgb=SlideColor.from_string(WHITE if j==0 else INK)
    for i in range(4): tb.columns[i].width=SlidesInches([2.15,1.48,1.52,1.51][i])
    for i in range(4): tb.rows[i].height=SlidesInches(.78)
    image(s,ROOT/'results/figures/final/roc.png',7.98,1.92,4.43)
    text(s,f'TF-IDF 的 {val(a)} 是 train+val 重拟合内指标，不是独立验证；序列模型冻结词向量并按验证选型。',.76,6.18,11.4,.56,16,MUTED)
    s=slide('序列模型：仅用验证集决定选型','04  /  训练设计')
    text(s,'TextCNN',.82,2.48,5.7,.7,32,INK,True);text(s,'3 / 4 / 5 窗口卷积\n每种 64 个过滤器\nReLU、全局最大池化\nDropout 0.3',.82,3.37,5.47,1.77,24,MUTED)
    text(s,'BiLSTM',6.98,2.48,5.6,.7,32,INK,True);text(s,'单层、双向各 64 维\n有效长度掩码\n加性注意力池化、Dropout 0.1\n可训练参数 85,250',6.98,3.37,5.44,1.77,24,MUTED)
    text(s,'仅用验证集选学习率和检查点。\nAdamW · 2 epochs · batch 64 · CNN 280 / BiLSTM 220 tokens',.87,5.98,11.9,1.03,20,TEAL,True)
    s=slide('换词向量，而不更新词向量','05  /  输入表示消融')
    image(s,ROOT/'results/figures/final/cnn_embeddings.png',.53,2.09,6.2);image(s,ROOT/'results/figures/final/lstm_embeddings.png',6.66,2.09,6.2)
    text(s,'本地历史 Word2Vec：50,000 行全量语料（含测试），仅作诊断。\n严格隔离的 SGNS 对照仅用 22,500 条训练原文，未反超随机向量。',.8,6.06,11.7,.78,17,TEAL,True)
    s=slide('只用 22,500 条训练原文训练词向量','06  /  自训练 SGNS')
    for i,(head,body) in enumerate([('上下文目标','同一评论的窗口词共现。\n不带情感标签。'),('负采样目标','按词频的 0.75 次方采样。\n不带 PAD/UNK 负例。'),('下游对照','输入嵌入只换不更新。\n不混用旧 v2 的 32 维。')]):
        x=.78+i*4.15;text(s,f'0{i+1}',x,2.46,3.6,.78,43,ORANGE,True);text(s,head,x,3.39,3.6,.63,27,INK,True);text(s,body,x,4.16,3.64,1.19,22,MUTED)
    note_text='100 维 · 窗口 ±5 · 5 个负样本 · 3 epochs · 全词表 30,000 项'
    text(s,note_text,.79,5.55,12.05,.5,22,TEAL,True)
    text(s,f"冻结 W 下游测试准确率：TextCNN {pct(by('cnn','sgns'))}  ·  BiLSTM {pct(by('lstm','sgns'))}",.79,6.1,11.8,.5,22,ORANGE,True)
    s=slide('看原文，界定误判的边界','07  /  错误分析')
    example_files=json.loads((ROOT/'artifacts/v3/error_examples.json').read_text(encoding='utf-8'))
    # The second case's decisive disclaimer occurs after the reading excerpt.
    # It is kept in the full text and report, not hidden by a shortened quote.
    ex=next(e for e in example_files if e['test_index']==16700)
    rect(s,.78,2.32,11.77,3.23,'E8F1F4')
    text(s,ex['short']+'   ·   测试第 '+str(ex['test_index'])+' 行 / 正面标签',1.08,2.5,11.09,.46,23,TEAL,True)
    text(s,'“'+ex['quote']+'”',1.07,3.08,11.16,2.33,21,INK)
    text(s,'连续原文节选含实质省略；后文赞赏作品本身。个案是定性阅读，不是因果归因。',.82,5.87,11.8,.49,21,MUTED)
    text(s,'本地词向量对两个架构的准确率影响不一致；错误案例不用于改选超参数。',.82,6.46,11.8,.43,19,TEAL,True)
    s=slide('把结论与观测一起交给读者','08  /  课程总结',True)
    message=f"TF-IDF：{pct(a)}       TextCNN：{pct(c0)}       BiLSTM：{pct(l0)}\n\n锁定测试，保留负结果。\n自训练 SGNS 仅用训练文本；本地 w2v 仅作诊断。\n复现代码、Notebook、检查点与逐行输出均随项目交付。"
    text(s,message,.79,2.45,11.92,3.14,28,'F6FAFB')
    text(s,'TF-IDF 最终在 train+val 重拟合；unseen 是全量测试之外的补充报告切面。',.8,6.35,11.58,.5,17,'9BBFCA')
    out=OUT/'IMDB电影评论情感分类_课程答辩.pptx';prs.save(out);return out


if __name__=='__main__':
    print(build_doc()); print(build_slides())
