"""Plot paired shard totals normalized within model."""
import json
from pathlib import Path
import sys

roots=list(map(Path,sys.argv[1:]))
assert len(roots)==2
methods=[("sorted32","Uncached, sorted 32"),("sorted8","Cached, up to eight"),
         ("contiguous","Cached, input order"),("sorted","Cached, sorted to capacity")]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="340" viewBox="0 0 840 340">',
     '<title>Relative query time across seven GoEmotions shards</title>',
     '<rect width="840" height="340" fill="white"/>',
     '<g font-family="Arial, sans-serif" fill="#15354b" font-size="16">']


def label(x,y,s,size=16,anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{s}</text>')


label(12,25,"Time relative to sorted uncached execution",22)
label(12,52,"896 comments  ·  Elapsed times summed over seven paired shards",15)
for x in (235,540):
    for frac in (0,.5,1):
        xx=x+226*frac
        svg.append(f'<path d="M{xx} 95V305" stroke="#c8d2d7"/>')
        label(xx,326,f"{frac:.0%}",14,"middle")
for j,root in enumerate(roots):
    env=json.loads((root/"environment.json").read_text())
    x=235+305*j
    label(x,84,env["model"].split("/")[-1].replace("-Instruct",""),17)
    shards=[json.loads((root/f"heldout-{i}.json").read_text())["records"] for i in range(1,8)]
    totals={k:sum(r[k]["seconds"] for r in shards) for k,_ in methods}
    for i,(method,title) in enumerate(methods):
        y=106+51*i
        if j==0:
            label(12,y+19,title)
        frac=totals[method]/totals["sorted32"]
        color="#00796b" if method=="sorted" else "#61778c"
        svg.append(f'<rect x="{x}" y="{y}" width="{226*frac}" height="26" rx="2" fill="{color}"/>')
        label(x+226*frac+6,y+19,f"{frac*100:.1f}%",14)
svg.append("</g></svg>")
(roots[1]/"timing.svg").write_text("\n".join(svg)+"\n")
