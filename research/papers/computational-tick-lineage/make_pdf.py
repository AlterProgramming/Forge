"""Build the manuscript PDF from the neighboring Markdown and figure PDFs.
Requires XeLaTeX, Latin Modern Math, Lato and URW P052 or TeX Gyre Pagella.
Usage: python make_pdf.py
"""
from pathlib import Path
import re, subprocess, tempfile, os, shutil
ROOT=Path(__file__).resolve().parent
STEM='computational-tick-lineage'
src=(ROOT.parent/(STEM+'.md')).read_text(encoding='utf-8')
PRE=r"""
\documentclass[11pt,letterpaper]{article}
\usepackage[margin=0.95in,top=0.91in,bottom=0.86in,headsep=18pt,headheight=22pt,footskip=27pt]{geometry}
\usepackage{fontspec,amsmath,unicode-math,graphicx,xcolor,booktabs,fancyhdr,hyperref}
\IfFontExistsTF{P052-Roman.otf}{\setmainfont{P052-Roman.otf}[BoldFont=P052-Bold.otf,ItalicFont=P052-Italic.otf,BoldItalicFont=P052-BoldItalic.otf]}{
\IfFontExistsTF{P052}{\setmainfont{P052}[BoldFont={P052 Bold},ItalicFont={P052 Italic},BoldItalicFont={P052 Bold Italic}]}{\setmainfont{TeX Gyre Pagella}}}
\setsansfont{Lato}
\setmathfont{Latin Modern Math}
\definecolor{ink}{HTML}{162C43}
\definecolor{body}{HTML}{192A37}
\definecolor{accent}{HTML}{006D68}
\definecolor{muted}{HTML}{465F70}
\definecolor{faint}{HTML}{BCCED1}
\hypersetup{colorlinks=true,urlcolor=accent,linkcolor=accent,pdftitle={Computational Tick Lineage},pdfsubject={History access, routing, and prediction in a persistent neural network}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5.2pt}
\setlength{\tabcolsep}{5pt}
\setlength{\abovedisplayskip}{5pt}\setlength{\belowdisplayskip}{4pt}
\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{.3pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{faint}\leaders\hrule height \headrulewidth\hfill}}
\fancyhead[L]{\sffamily\fontsize{8.5}{10}\selectfont\bfseries\color{ink}COMPUTATIONAL TICK LINEAGE}
\fancyhead[R]{\sffamily\fontsize{8.5}{10}\selectfont\color{muted}\running}
\fancyfoot[L]{\sffamily\fontsize{8.3}{10}\selectfont\color{muted}Working paper 0.2\hspace{12pt}14 December 2026}
\fancyfoot[R]{\sffamily\fontsize{9}{10}\selectfont\color{accent}\bfseries\thepage}
\fancypagestyle{opening}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyfoot[R]{\sffamily\fontsize{9}{10}\selectfont\color{accent}\bfseries\thepage}}
\newcommand{\running}{}
\newcommand{\hsection}[1]{\par\addvspace{7pt}{\sffamily\bfseries\fontsize{17.3}{20.3}\selectfont\color{ink}#1\par}\nobreak}
\newcommand{\subhead}[1]{\par\addvspace{8pt}{\sffamily\bfseries\fontsize{12.2}{14.2}\selectfont\color{accent}#1\par}\nobreak}
\newcommand{\figcap}[1]{{\sffamily\fontsize{9.25}{11.5}\selectfont\color{muted}#1\par}}
\newcommand{\fig}[1]{\par\addvspace{6pt}\noindent\includegraphics[width=\linewidth]{#1}\par\nobreak}
\emergencystretch=1.2em
\hyphenpenalty=1500
\raggedbottom
\begin{document}
\color{body}
"""
def inline(x):
    parts=re.split(r'(\$[^$]+\$)',x)
    for k,t in enumerate(parts):
        if t.startswith('$'):continue
        t=t.replace('%',r'\%').replace('&',r'\&').replace('−',r'\ensuremath{-}')
        t=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',lambda m:r'\href{'+m[2]+'}{'+m[1]+'}',t)
        t=re.sub(r'\*\*(.+?)\*\*',lambda m:r'\textbf{'+m[1]+'}',t)
        t=re.sub(r'\*([^*]+)\*',lambda m:r'\emph{'+m[1]+'}',t)
        parts[k]=t
    return ''.join(parts)
def table(text):
    rows=[[c.strip() for c in line.strip(' |').split('|')] for line in text.splitlines()]
    colspec='@{}l@{'+r'\extracolsep{\fill}'+'}'+'r'*(len(rows[0])-1)+'@{}'
    out=[r'{\sffamily\fontsize{9.45}{11.3}\selectfont\renewcommand{\arraystretch}{1.16}\par\noindent',
         r'\begin{tabular*}{\linewidth}{'+colspec+r'}\toprule']
    for i,row in enumerate(rows):
        if i==1:out.append(r'\midrule');continue
        row=[inline(z) for z in row]
        if i==0:row=[r'{\bfseries\color{ink}'+z+'}' for z in row]
        out.append(' & '.join(row)+r' \\')
    out.append(r'\bottomrule\end{tabular*}\par}')
    return '\n'.join(out)
def page(t,i):
    names=['','Formulation','Experimental design','Event timing','One-tick replay','State and history','Prediction','Conjectures and conclusion','Evidence and reproducibility']
    out=[r'\renewcommand{\running}{'+names[i]+r'}']
    sizes=[(10.8,14.15),(11.2,15.2),(11.0,14.85),(10.85,14.1),(10.8,14.2),(10.7,13.95),(10.85,14.2),(10.75,14.05),(10.6,13.65)]
    a,b=sizes[i]
    out.append('\\fontsize{%.2f}{%.2f}\\selectfont'%(a,b))
    if i==0:out.append(r'''\thispagestyle{opening}
{\sffamily\bfseries\fontsize{9}{11}\selectfont\color{accent}WORKING PAPER\hspace{9pt}0.2\hfill 14 DECEMBER 2026\par}
\vspace{4pt}''')
    for block in t.strip().split('\n\n'):
        block=block.strip()
        if block.startswith('# '):out.append(r'{\bfseries\fontsize{29.5}{33.0}\selectfont\color{ink}'+block[2:]+r'\par}')
        elif block.startswith('*History access'):out.append(r'{\sffamily\fontsize{13.25}{16}\selectfont\color{muted}'+block.strip('*')+r'\par}')
        elif block.startswith('Working paper') or block.startswith('[PDF]'):continue
        elif block.startswith('## '):
            head=block[3:]
            out.append(r'\pdfbookmark[1]{'+head+r'}{s'+str(i)+'x'+head[:1]+r'}\hsection{'+inline(head)+'}')
        elif block.startswith('### '):out.append(r'\subhead{'+inline(block[4:])+'}')
        elif block.startswith('$$'):out.append(r'\['+block.strip('$\n')+r'\]')
        elif block.startswith('|'):out.append(table(block))
        elif block.startswith('!['):
            f=Path(block.split('](')[1].rstrip(')')).with_suffix('.pdf').name
            out.append(r'\fig{figures/'+f+'}')
        elif block.startswith(('**Figure','**Table')):out.append(r'\figcap{'+inline(block)+'}')
        elif re.match(r'^\[\d\]',block):out.append(r'{\fontsize{9.55}{11.75}\selectfont\hangindent=15pt\hangafter=1 '+inline(block)+r'\par}')
        else:out.append(inline(block)+r'\par')
    return '\n'.join(out)
doc=PRE+'\n'+('\n\\clearpage\n'.join(page(t,i) for i,t in enumerate(src.split('<!-- page -->'))))+'\n\\end{document}\n'
def build(work):
    (work/'manuscript.tex').write_text(doc,encoding='utf-8')
    for _ in range(2):
        r=subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','-output-directory='+str(work),str(work/'manuscript.tex')],cwd=ROOT,capture_output=True,text=True)
        if r.returncode:raise RuntimeError(r.stdout[-2300:]+r.stderr[-1400:])
    print('\n'.join(x for x in r.stdout.splitlines() if any(k in x for k in ('Warning','verfull','nderfull','written on','Missing character'))))
    shutil.copyfile(work/'manuscript.pdf',ROOT.parent/(STEM+'.pdf'))
if __name__=='__main__':
    if 'BUILD_IN' in os.environ:
        work=Path(os.environ['BUILD_IN']).resolve()
        work.mkdir(exist_ok=True,parents=True)
        build(work)
    else:
        with tempfile.TemporaryDirectory() as tmp:build(Path(tmp))

