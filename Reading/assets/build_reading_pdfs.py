"""Build individual reading PDFs and a combined book without running ML code.

Requires Python markdown-it-py, Graphviz, pdflatex, pdfinfo, and pdftotext.
Generated LaTeX/logs are retained in /tmp; finished PDFs live in Reading/PDFs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt


READING = Path(__file__).resolve().parents[1]
OUTPUT = READING / "PDFs"
DOCS = [READING / "README.md", *sorted(READING.glob("[0-9][0-9]_*.md"))]
PDF_NAMES = {p.resolve(): ("00_reading_index.pdf" if p.name == "README.md"
                          else p.with_suffix(".pdf").name) for p in DOCS}
MD = MarkdownIt("commonmark").enable("table")
UNICODE = {
    "α": r"\ensuremath{\alpha}", "β": r"\ensuremath{\beta}",
    "γ": r"\ensuremath{\gamma}", "ε": r"\ensuremath{\epsilon}",
    "λ": r"\ensuremath{\lambda}", "μ": r"\ensuremath{\mu}",
    "σ": r"\ensuremath{\sigma}", "τ": r"\ensuremath{\tau}",
    "ℓ": r"\ensuremath{\ell}", "→": r"\ensuremath{\rightarrow}",
    "←": r"\ensuremath{\leftarrow}", "↑": r"\ensuremath{\uparrow}",
    "↓": r"\ensuremath{\downarrow}", "≤": r"\ensuremath{\leq}",
    "≥": r"\ensuremath{\geq}", "≈": r"\ensuremath{\approx}",
    "∈": r"\ensuremath{\in}", "⊙": r"\ensuremath{\odot}",
    "−": r"\ensuremath{-}", "×": r"\ensuremath{\times}",
    "±": r"\ensuremath{\pm}", "²": r"\textsuperscript{2}",
    "₀": r"\ensuremath{{}_{0}}", "′": r"\ensuremath{\prime}",
    "°": r"\textdegree{}", "·": r"\textperiodcentered{}",
    "…": r"\ldots{}", "–": "--", "—": "---", "“": "``", "”": "''",
}
ESCAPES = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
           "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&",
           "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
CODE_ASCII = {"α": "alpha", "β": "beta", "γ": "gamma", "ε": "epsilon",
              "λ": "lambda", "μ": "mu", "σ": "sigma", "τ": "tau",
              "ℓ": "ell", "Î": "I_hat", "₀": "_0", "²": "^2",
              "→": " -> ", "←": " <- ", "≤": "<=", "≥": ">=",
              "≈": "~=", "⊙": "*", "∈": " in ", "−": "-",
              "×": " x ", "±": "+/-", "′": "'", "…": "...",
              "“": '"', "”": '"', "—": "--", "–": "-", "·": "*"}

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,textcomp,amsmath,amssymb}
\usepackage[margin=18mm,headheight=15pt,headsep=7mm]{geometry}
\usepackage{graphicx,xcolor,booktabs,array,xltabular,caption}
\usepackage{enumitem,fvextra,microtype,xurl,fancyhdr,needspace}
\usepackage[colorlinks=true,linkcolor=blue!45!black,urlcolor=blue!55!black,
            filecolor=blue!55!black,bookmarksopen=true]{hyperref}
\pdfsuppresswarningpagegroup=1
\definecolor{ink}{HTML}{18324C}
\definecolor{codeback}{HTML}{F3F5F7}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt plus 1pt}
\setlength{\emergencystretch}{2em}
\setlength{\LTpre}{6pt}\setlength{\LTpost}{6pt}
\setlength{\LTleft}{0pt}\setlength{\LTright}{0pt}
\setlist{leftmargin=*,topsep=3pt,itemsep=3pt,parsep=2pt}
\captionsetup{font=small,labelfont=bf,skip=5pt}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily\color{ink}Video Frame Project}
\fancyhead[R]{\small\sffamily Reading Guides}
\fancyfoot[L]{\footnotesize AI341 technical reading set}
\fancyfoot[R]{\footnotesize\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\renewcommand{\footrulewidth}{0pt}
\urlstyle{tt}\raggedbottom
\newcommand{\readingimage}[2]{%
  \par\addvspace{8pt}\begin{center}\begin{minipage}{\linewidth}\centering
  \includegraphics[width=\linewidth,height=.67\textheight,keepaspectratio]{#1}
  \captionof*{figure}{#2}\end{minipage}\end{center}\addvspace{5pt}}
\begin{document}
"""


def escape(text: str, code: bool = False) -> str:
    out = []
    for ch in text:
        out.append(UNICODE.get(ch, ESCAPES.get(ch, ch)))
        if code and ch in "/_.=,;:-":
            out.append(r"\allowbreak{}")
    rendered = "".join(out)
    # Long comma-separated numeric lists may wrap; ordinary thousands separators stay intact.
    return re.sub(r"\d+(?:,\d+){4,}",
                  lambda m: m.group(0).replace(",", r",\allowbreak{}"), rendered)


def anchor(path: Path) -> str:
    return "guide-" + path.stem.replace("_", "-")


class Renderer:
    def __init__(self, build: Path, combined: bool):
        self.build, self.combined = build, combined
        self.images, self.tables = 0, 0

    def link(self, href: str, source: Path):
        parsed = urlsplit(href)
        if parsed.scheme:
            return r"\href{" + escape(href) + "}{"
        target = (source.parent / unquote(parsed.path)).resolve()
        if target in PDF_NAMES:
            if self.combined:
                return r"\hyperlink{" + anchor(target) + "}{"
            href = PDF_NAMES[target]
        else:
            import os
            href = quote(os.path.relpath(target, OUTPUT), safe="/._-:")
        if parsed.fragment:
            href += "#" + parsed.fragment
        return r"\href{" + escape(href) + "}{"

    def image(self, token, source: Path):
        original = (source.parent / unquote(token.attrGet("src"))).resolve()
        if not original.exists():
            raise ValueError(f"Missing image: {original}")
        selected = original
        if original.suffix == ".svg":
            dot = original.with_suffix(".dot")
            selected = self.build / (original.stem + ".pdf")
            if not selected.exists():
                subprocess.run(["dot", "-Tpdf", str(dot), "-o", str(selected)], check=True)
        elif original.suffix == ".png" and original.with_suffix(".pdf").exists():
            selected = original.with_suffix(".pdf")
        self.images += 1
        return r"\readingimage{\detokenize{" + str(selected) + "}}{" + escape(token.content) + "}\n"

    def inline(self, tokens, source: Path):
        out = []
        for token in tokens or []:
            kind = token.type
            if kind == "text": out.append(escape(token.content))
            elif kind == "code_inline":
                out.append(r"\texttt{" + escape(token.content, code=True) + "}")
            elif kind == "strong_open": out.append(r"\textbf{")
            elif kind == "em_open": out.append(r"\emph{")
            elif kind in ("strong_close", "em_close", "link_close"): out.append("}")
            elif kind == "link_open": out.append(self.link(token.attrGet("href"), source))
            elif kind == "image": out.append(self.image(token, source))
            elif kind in ("softbreak", "hardbreak"): out.append(" ")
            else: raise ValueError(f"Unsupported inline Markdown: {kind}")
        return "".join(out)

    def table(self, tokens, source: Path):
        rows, row, cell = [], None, None
        for token in tokens:
            if token.type == "tr_open": row = []
            elif token.type in ("th_open", "td_open"): cell = ("", "")
            elif token.type == "inline": cell = (self.inline(token.children, source), token.content)
            elif token.type in ("th_close", "td_close"): row.append(cell)
            elif token.type == "tr_close": rows.append(row)
        if not rows: return ""
        n = len(rows[0])
        if not all(len(row) == n for row in rows):
            raise ValueError(f"Unequal table columns in {source}")
        weights = []
        for col in range(n):
            texts = [row[col][1] for row in rows]
            average = sum(min(len(s), 90) for s in texts) / len(texts)
            longest = max((len(w) for s in texts for w in re.findall(r"[A-Za-z0-9]+", s)), default=5)
            weights.append(max(9, min(42, average * .6 + min(longest, 20))))
        total = sum(weights)
        weights = [n * w / total for w in weights]
        spec = "@{}" + "".join(
            r">{\hsize=" + f"{w:.6f}" + r"\hsize\linewidth=\hsize\raggedright\arraybackslash}X"
            for w in weights) + "@{}"
        header = " & ".join(r"\textbf{" + cell[0] + "}" for cell in rows[0]) + r" \\" + "\n"
        body = "\n".join(" & ".join(c[0] for c in row) + r" \\" for row in rows[1:])
        size = r"\scriptsize" if n >= 7 else r"\footnotesize"
        self.tables += 1
        return ("\n" + r"\begingroup" + size + "\n" + r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.18}" + "\n"
                + r"\begin{xltabular}{\linewidth}{" + spec + "}\n"
                + r"\toprule" + "\n" + header + r"\midrule\endfirsthead" + "\n"
                + r"\toprule" + "\n" + header + r"\midrule\endhead" + "\n"
                + r"\midrule\multicolumn{" + str(n) + r"}{r}{\footnotesize Continued on next page}\endfoot" + "\n"
                + r"\bottomrule\endlastfoot" + "\n" + body + "\n"
                + r"\end{xltabular}\endgroup" + "\n")

    def document(self, source: Path):
        tokens = MD.parse(source.read_text())
        title = next(t.content for t in tokens if t.type == "inline")
        if self.combined:
            out = [r"\clearpage\hypertarget{" + anchor(source) + "}{}\n"]
        else:
            out = [r"\hypertarget{" + anchor(source) + "}{}\n"]
        i = 0
        while i < len(tokens):
            token = tokens[i]
            kind = token.type
            if kind == "heading_open":
                level = int(token.tag[1:])
                text = self.inline(tokens[i + 1].children, source)
                if level == 1 and not self.combined:
                    out.append(r"\begin{center}{\small\sffamily\color{ink}AI341 / VIDEO FRAME PROJECT}\par\medskip"
                               + "\n" + r"{\LARGE\sffamily\bfseries " + text + r"}\par\vspace{8pt}"
                               + "\n" + r"{\small Technical reading guide\enspace\textperiodcentered\enspace 5 December 2026}\end{center}" + "\n"
                               + r"\tableofcontents\medskip\hrule\bigskip" + "\n")
                else:
                    actual_level = level if self.combined else level - 1
                    section = ["section", "subsection", "subsubsection"][min(actual_level - 1, 2)]
                    out.append(r"\needspace{5\baselineskip}" + "\\" + section + "*{" + text + "}\n"
                               + r"\addcontentsline{toc}{" + section + "}{" + text + "}\n")
                i += 3
                continue
            if kind == "table_open":
                j = i + 1
                while tokens[j].type != "table_close": j += 1
                out.append(self.table(tokens[i:j + 1], source)); i = j + 1; continue
            if kind == "paragraph_open": pass
            elif kind == "paragraph_close": out.append("\n\n")
            elif kind == "inline": out.append(self.inline(token.children, source))
            elif kind == "bullet_list_open": out.append("\n" + r"\begin{itemize}" + "\n")
            elif kind == "bullet_list_close": out.append(r"\end{itemize}" + "\n")
            elif kind == "ordered_list_open": out.append("\n" + r"\begin{enumerate}" + "\n")
            elif kind == "ordered_list_close": out.append(r"\end{enumerate}" + "\n")
            elif kind == "list_item_open": out.append(r"\item ")
            elif kind == "list_item_close": out.append("\n")
            elif kind == "fence":
                code = "".join(CODE_ASCII.get(c, c) for c in token.content)
                remaining = {c for c in code if ord(c) > 127}
                if remaining:
                    raise ValueError(f"Unmapped verbatim characters: {remaining}")
                out.append("\n" + r"\begin{Verbatim}[fontsize=\footnotesize,breaklines=true,breakanywhere=true," 
                           + r"frame=single,rulecolor=\color{gray!35},framesep=6pt]" + "\n"
                           + code + r"\end{Verbatim}" + "\n")
            elif kind == "hr": out.append(r"\medskip\hrule\medskip" + "\n")
            elif kind == "blockquote_open": out.append(r"\begin{quote}" + "\n")
            elif kind == "blockquote_close": out.append(r"\end{quote}" + "\n")
            else: raise ValueError(f"Unsupported block Markdown: {kind}")
            i += 1
        return title, "".join(out)


def compile_pdf(build: Path, filename: str, source: str):
    work = build / Path(filename).stem
    work.mkdir()
    tex = work / "document.tex"
    tex.write_text(source)
    for _ in range(3):
        process = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                                  "-file-line-error", str(tex)], cwd=work,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if process.returncode:
            raise RuntimeError(f"Build failed for {filename}:\n{process.stdout[-6000:]}")
    log = (work / "document.log").read_text(errors="replace")
    severe = re.findall(r"(?:Overfull \\[hv]box[^\n]*|Missing character:[^\n]*|LaTeX Warning:[^\n]*)", log)
    text = subprocess.check_output(["pdftotext", str(work / "document.pdf"), "-"], text=True)
    if not text.strip() or "�" in text:
        raise RuntimeError(f"PDF text verification failed: {filename}")
    info = subprocess.check_output(["pdfinfo", str(work / "document.pdf")], text=True)
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
    output = OUTPUT / filename
    shutil.copy2(work / "document.pdf", output)
    return {"pdf": filename, "pages": pages, "bytes": output.stat().st_size,
            "sha256": sha256(output.read_bytes()).hexdigest(), "layout_warnings": severe,
            "extracted_words": len(text.split())}


def main():
    for command in ("pdflatex", "dot", "pdfinfo", "pdftotext"):
        if not shutil.which(command): raise SystemExit(f"Missing build dependency: {command}")
    OUTPUT.mkdir(exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix="dnn-reading-pdfs-"))
    jobs = []
    print("Build sources/logs:", build, flush=True)
    for path in DOCS:
        renderer = Renderer(build, combined=False)
        title, content = renderer.document(path)
        latex = PREAMBLE + r"\setcounter{tocdepth}{2}" + "\n" + content + r"\end{document}" + "\n"
        latex = latex.replace(r"\begin{document}", r"\hypersetup{pdftitle={" + escape(title) + r"},pdfauthor={AI341 Project Team}}\begin{document}")
        jobs.append((PDF_NAMES[path.resolve()], latex, renderer.images, renderer.tables))
    renderer = Renderer(build, combined=True)
    chapters = [renderer.document(path)[1] for path in DOCS]
    cover = r"""\setcounter{tocdepth}{1}
\begin{titlepage}\centering\vspace*{28mm}
{\small\sffamily\color{ink}AI341 / TECHNICAL READING COLLECTION}\par\vspace{14mm}
{\Huge\sffamily\bfseries Understanding the\par Video-Frame Project}\par\vspace{12mm}
{\Large Methodology, Architecture, Training,\par Comparisons, Evaluation, and Reproduction}\par\vspace{15mm}
\begin{minipage}{.85\linewidth}\large
When should a limited-compute video system spend a neural inference,
change an original frame, or ask a person to review it?
\end{minipage}\par\vfill
{\large Twelve self-contained guides and a reading index}\par\medskip
{\normalsize 5 December 2026}\par\medskip
{\small Includes architecture diagrams, full comparison definitions, exact settings,
and links to the implementation and recorded evidence.}
\end{titlepage}
\tableofcontents
"""
    book = PREAMBLE.replace(r"\begin{document}", r"\hypersetup{pdftitle={Understanding the Video-Frame Project: Complete Reading Guide},pdfauthor={AI341 Project Team}}\begin{document}")
    jobs.append(("Complete_Reading_Guide.pdf", book + cover + "".join(chapters) + r"\end{document}" + "\n", renderer.images, renderer.tables))
    reports = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(compile_pdf, build, name, latex): (images, tables)
                   for name, latex, images, tables in jobs}
        for future in as_completed(pending):
            report = future.result()
            report["images"], report["tables"] = pending[future]
            reports.append(report)
            print(report["pdf"], report["pages"], "pages; warnings:", len(report["layout_warnings"]), flush=True)
    manifest = {"date": "2026-12-05", "engine": "pdfLaTeX", "temporary_build_directory": str(build),
                "sources_sha256": {str(p.relative_to(READING)): sha256(p.read_bytes()).hexdigest() for p in DOCS},
                "notes": ["Vector architecture diagrams rendered from DOT; existing PDF chart siblings preferred.",
                          "Code blocks transliterate mathematical Unicode to ASCII; prose retains mathematical symbols.",
                          "Links between guides target PDF siblings or internal combined-book destinations."],
                "outputs": sorted(reports, key=lambda r: r["pdf"])}
    (OUTPUT / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    warnings = [(r["pdf"], w) for r in reports for w in r["layout_warnings"]]
    if warnings:
        for filename, warning in warnings: print(filename + ": " + warning)
        raise SystemExit("PDFs built; inspect layout warnings before publishing.")
    print("All PDFs built with no detected layout/character warnings.")


if __name__ == "__main__":
    main()
