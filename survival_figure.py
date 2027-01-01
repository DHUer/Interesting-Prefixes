"""Throughput comparison on the observed first-filter survival percentages."""
import csv
from pathlib import Path
import sys

root=Path(sys.argv[1])
with (root/"summary.csv").open() as f:
    data={(int(r["depth"]),int(r["percentile"]),r["plan"]):r for r in csv.DictReader(f)}

svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 375" width="940" height="375">',
     '<title>First-predicate survival and execution time on two and six predicates</title>',
     '<rect width="940" height="375" fill="white"/>',
     '<g font-family="Arial, sans-serif" fill="#15354b" font-size="16">']


def label(x,y,s,size=16,anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{s}</text>')


def line(x,y,u,v,color,width=1):
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')


styles=[("retain","Retain immediately","#00796b"),("repack","Repack every stage","#725695"),
        ("defer","Defer caching","#b94d1c")]
for n,(_,legend,color) in enumerate(styles):
    x=110+n*264
    line(x,23,x+35,23,color,4)
    label(x+43,28,legend)
for panel,(depth,name,lo,hi,step) in enumerate(((2,"Two predicates",4,10,1),(6,"Six predicates",4,24,4))):
    offset=panel*470+57
    label(offset,66,name,20)
    def point(x,y):
        return (offset+377*x/100,301-210*(y-lo)/(hi-lo))
    for value in range(lo,hi+1,step):
        _,y=point(0,value)
        line(offset,y,offset+377,y,"#d5dfe6")
        label(offset-7,y+5,str(value)+"s",14,"end")
    for pct in range(0,101,20):
        x,_=point(pct,lo)
        label(x,323,str(pct)+"%",14,"middle")
    for policy,_,color in styles:
        last=None
        for q in (10,30,50,70,90):
            r=data[depth,q,policy]
            x,y=point(int(r["survivors"])*100/896,float(r["seconds"]))
            if last:
                line(*last,x,y,color,2.5)
            last=x,y
            svg.append(f'<circle cx="{x}" cy="{y}" r="4.7" fill="{color}"/>')
label(470,356,"Share of 896 comments sent to the second predicate",17,"middle")
svg.append("</g></svg>")
(root/"survival.svg").write_text("\n".join(svg)+"\n")
