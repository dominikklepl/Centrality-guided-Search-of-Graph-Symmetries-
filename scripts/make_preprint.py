#!/usr/bin/env python3
"""Build the arXiv preprint from the journal manuscript.

Reads the Overleaf manuscript (sn-jnl class) and writes two standalone
preprint.tex next to it, in the layout of the lab's preprint template
(article, 12pt, a4, 1in margins, authblk, natbib): main text, references,
then the appendices as supplementary material with S-numbered figures and
tables, all in one file.

Comments are stripped (arXiv serves the source) and \\new{} revision markup
is typeset as plain text. The manuscript itself is never modified; rerun this
script after any manuscript change.

The PDF deliberately says nothing about the journal or review status: that
belongs in the arXiv Comments field, which can be edited without a new
version.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

OVERLEAF = Path(__file__).resolve().parent.parent / "67851be11a3b6b283ba98815"
SRC = OVERLEAF / "approx_sym_ga_ann.tex"

AUTHORS = r"""
\author[1,2]{David Hartman\thanks{Corresponding author}}
\author[1,3]{Jaroslav Hlinka}
\author[1]{Dominik Klepl}
\author[1,3]{Anna Pidnebesna}
\author[1]{Petra Vidnerov\'{a}}

\affil[1]{Institute of Computer Science of the Czech Academy of Sciences, Prague, Czech Republic}
\affil[2]{Unicorn University, Prague, Czech Republic}
\affil[3]{National Institute of Mental Health, Klecany, Czech Republic}

\renewcommand\Authfont{\small}
\renewcommand\Affilfont{\small}
"""

PREAMBLE = r"""% --- Packages ---
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{geometry}
\geometry{margin=1in}
\usepackage{graphicx}
\usepackage{amsmath, amssymb, amsfonts}
\usepackage{mathrsfs}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{float}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{longtable}
\usepackage[table]{xcolor}
\usepackage{textcomp}
\usepackage{url}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{siunitx}
\usepackage{acronym}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{authblk}
\usepackage{hyperref}

\sisetup{
  detect-all,
  round-mode=places,
  round-precision=2,
  table-number-alignment = center,
  table-format = 2.2,
  group-minimum-digits=3,
}
\definecolor{bestgray}{gray}{0.92}
\newcommand{\best}[1]{\cellcolor{bestgray}\textbf{#1}}
\newcommand{\new}[1]{#1}

\makeatletter
\newcommand\myparagraph{%
  \@startsection{paragraph}{4}{0mm}%
    {-\baselineskip}%
    {-0.7\baselineskip}%
    {\normalfont\normalsize\bfseries}}
\makeatother

\raggedbottom
"""


def strip_comments(text: str) -> str:
    """Remove TeX comments the way TeX reads them.

    An unescaped % eats the rest of its line, the line break, and the leading
    blanks of the next line, so joining is exact: 'score%\n  \\new{;' stays
    'score\\new{;' and never gains a space. Lines that were only a comment
    vanish without merging paragraphs, because the blank line that separates
    paragraphs is not itself a comment.
    """
    return re.sub(r"(?<!\\)%[^\n]*\n[ \t]*", "", text)


def braced(text: str, start: int) -> tuple[str, int]:
    """Return the content of the {...} group opening at text[start]."""
    assert text[start] == "{"
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "\\":
            continue
        if c == "{" and text[i - 1] != "\\":
            depth += 1
        elif c == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    raise ValueError("unbalanced braces")


def unwrap_new(text: str) -> str:
    r"""Replace every \new{X} by X (revision markup is not part of the preprint)."""
    out, pos = [], 0
    for m in re.finditer(r"\\new\{", text):
        if m.start() < pos:  # nested inside a group already copied
            continue
        inner, end = braced(text, m.end() - 1)
        out.append(text[pos : m.start()])
        out.append(unwrap_new(inner))
        pos = end
    out.append(text[pos:])
    return "".join(out)


def one(pattern: str, text: str) -> re.Match:
    m = list(re.finditer(pattern, text))
    if len(m) != 1:
        sys.exit(f"expected exactly one match for {pattern!r}, got {len(m)}")
    return m[0]


def tidy(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def main() -> None:
    raw = SRC.read_text(encoding="utf-8")
    src = strip_comments(raw)

    head, rest = src.split(r"\begin{document}", 1)
    rest = unwrap_new(rest)
    acrodefs = "\n".join(l.strip() for l in head.splitlines() if l.strip().startswith(r"\acrodef"))

    title, _ = braced(rest, one(r"\\title\{", rest).end() - 1)
    abstract, _ = braced(rest, one(r"\\abstract\{", rest).end() - 1)
    keywords, _ = braced(rest, one(r"\\keywords\{", rest).end() - 1)

    body = rest[one(r"\\maketitle", rest).end() :]
    main_body, app = body.split(r"\begin{appendices}", 1)
    app = app.split(r"\end{appendices}", 1)[0]

    main_body = main_body.replace(r"\bibliography{references}", "")
    app = re.sub(r"^\s*\\clearpage\s*", "", app)

    front = (
        f"\\title{{{title.strip()}}}\n{AUTHORS}\n{acrodefs}\n\n"
    )

    preprint = (
        "\\documentclass[12pt,a4paper]{article}\n"
        "% Generated by scripts/make_preprint.py from approx_sym_ga_ann.tex -- do not edit.\n\n"
        f"{PREAMBLE}\n\\title{{{title.strip()}}}\n{AUTHORS}\n{acrodefs}\n\n"
        "\\begin{document}\n\n\\maketitle\n\n"
        f"\\begin{{abstract}}\n{abstract.strip()}\n\\end{{abstract}}\n\n"
        f"\\noindent\\textbf{{Keywords:}} {keywords.strip()}\n\n"
        f"{main_body.strip()}\n\n"
        "\\bibliographystyle{unsrtnat}\n\\bibliography{references}\n\n"
        "\\clearpage\n\\appendix\n"
        "\\begin{center}{\\LARGE Supplementary material}\\end{center}\n"
        "\\addcontentsline{toc}{section}{Supplementary material}\n"
        "\\setcounter{figure}{0}\n\\setcounter{table}{0}\n"
        "\\setcounter{equation}{0}\n\\setcounter{algorithm}{0}\n"
        "\\renewcommand{\\thefigure}{S\\arabic{figure}}\n"
        "\\renewcommand{\\thetable}{S\\arabic{table}}\n"
        "\\renewcommand{\\theequation}{S\\arabic{equation}}\n"
        "\\renewcommand{\\thealgorithm}{S\\arabic{algorithm}}\n\n"
        f"{app.strip()}\n\n\\end{{document}}\n"
    )

    (OVERLEAF / "preprint.tex").write_text(tidy(preprint), encoding="utf-8")
    print(f"wrote {OVERLEAF / 'preprint.tex'}")


if __name__ == "__main__":
    main()
