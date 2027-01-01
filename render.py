"""Build the PDF from the paper's Markdown subset with Python typst."""
import json
from pathlib import Path
import re

import typst

def quote(s):
    return json.dumps(s,ensure_ascii=False)


def inline(s):
    pieces=[]
    for part in re.split(r'(\[[^\]]+\]\([^)]+\)|\*\*.*?\*\*|`[^`]+`)',s):
        if not part:
            continue
        if part.startswith("[") and "](" in part:
            label,url=part[1:-1].split("](",1)
            if not url.startswith("https://"):
                url=base+url
            pieces.append(f'#link({quote(url)})[#text(fill: accent, {quote(label)})]')
        elif part.startswith("**"):
            pieces.append(f'#strong[#text({quote(part[2:-2])})]')
        elif part.startswith("`"):
            pieces.append(f'#raw({quote(part[1:-1])})')
        else:
            pieces.append(f'#text({quote(part)})')
    return "".join(pieces)


def table(block):
    rows=[[col.strip() for col in line.strip("|").split("|")] for line in block.splitlines()]
    n=len(rows[0])
    assert all(len(r)==n for r in rows)
    cells=[]
    for i,row in enumerate(rows):
        if i==1:
            continue
        entries=", ".join("["+inline(s)+"]" for s in row)
        if i==0:
            entries="table.header("+entries+")"
        cells.append(entries)
    return """#block(breakable: false, width: 100%%)[
#set text(size: 8.7pt, font: "Libertinus Serif")
#set par(justify: false)
#table(
  columns: (1.55fr, ..(1fr,) * %d),
  align: (x, y) => if x == 0 { left + horizon } else { right + horizon },
  inset: (x: 5pt, y: 4.5pt),
  stroke: none,
  fill: (_, y) => if y == 0 { ink } else if calc.odd(y) { rgb("#edf3f5") },
  %s
)
]""" % (n-1,",\n".join(cells))


paper=Path("PAPER.md").read_text()
title,subtitle=paper.splitlines()[0][2:].split(" · ",1)
repo=title.replace(" ","-")
base=f"https://github.com/DHUer/{repo}/blob/main/"
src=['''
#let ink = rgb("#152e45")
#let accent = rgb("#006960")
#set document(title: %s)
#set text(font: "Libertinus Serif", size: 11pt, fill: ink, lang: "en")
#set par(justify: true, leading: 0.61em, spacing: 0.78em)
#set page(paper: "us-letter", margin: (top: 0.88in, bottom: 0.83in, x: 0.88in),
  header: context [#text(9pt, fill: accent, weight: "bold", %s) #h(1fr) #text(8pt, tracking: 0.7pt)[DATABASE SYSTEMS   /   RESEARCH DRAFT]
  #v(-5pt)
  #line(length: 100%%, stroke: 0.5pt + accent)],
  footer: context [#text(8.5pt)[#link(%s)[Code, measurements and replication notes]] #h(1fr) #counter(page).display("1 / 1", both: true)])
#show heading.where(level: 1): it => block(above: 14pt, below: 7pt, sticky: true)[#text(15pt, weight: "bold", fill: accent, it.body)]
#show heading.where(level: 2): it => block(above: 10pt, below: 6pt, sticky: true)[#text(12pt, weight: "bold", fill: ink, it.body)]
#show table.cell.where(y: 0): it => text(fill: white, weight: "bold", it)
#text(26pt, weight: "bold", %s)
#v(-3pt)
#text(17pt, %s)
''' % (quote(title+" · "+subtitle),quote(title),quote(base+"CHECKPOINT.md"),quote(title),quote(subtitle))]
for block in paper.strip().split("\n\n")[1:]:
    if block.startswith("##"):
        level=len(block)-len(block.lstrip("#"))-1
        src.append(f'#heading(level: {level}, {quote(block.lstrip("# "))})')
    elif block.startswith("|"):
        src.append(table(block))
    elif block.startswith("!["):
        src.append('#align(center,image('+quote(block.split("](")[1][:-1])+',width: 80%))')
    else:
        src.append(inline(block.replace("\n"," ")))
typst.compile("\n\n".join(src).encode(),root=str(Path.cwd()),output="PAPER.pdf")
