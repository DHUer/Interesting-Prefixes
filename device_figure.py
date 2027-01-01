"""Show the cache effect relative to matched hardware, with shard bootstrap intervals."""
from pathlib import Path
import json
import numpy as np

W, H = 790, 300
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="Arial, sans-serif" font-size="15" fill="#152e45">']


def text(x, y, label, **kw):
    opts = " ".join(f'{k}="{v}"' for k,v in kw.items())
    svg.append(f'<text x="{x}" y="{y}" {opts}>{label}</text>')


def line(x1,y1,x2,y2,col,width=1):
    svg.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{col}" stroke-width="{width}"/>')


def x(r):
    return 171 + 193*r


text(7, 20, "Time with 512 cached slots divided by time with uncached batches of 32",
     **{"font-size":19, "font-weight":"bold"})
for r in (0, .5, 1, 1.5, 2, 2.5, 3):
    line(x(r), 49, x(r), 244, "#19394c" if r == 1 else "#cfdbdf", 2 if r == 1 else 1)
    text(x(r), 264, f"{r:g}×", **{"text-anchor":"middle"})
draws = np.random.default_rng(193).integers(7, size=(10000, 7))
for j, tag in enumerate(("", "3b-")):
    for i, device in enumerate(("mac", "rtx5080")):
        root = Path(f"results/emotions-{tag}{device}")
        shards = [json.loads((root/f"heldout-{n}.json").read_text())["records"] for n in range(1, 8)]
        a,b = [np.array([shard[k]["seconds"] for shard in shards]) for k in ("sorted","sorted32")]
        lo, hi = np.quantile(a[draws].sum(1)/b[draws].sum(1), [.025,.975])
        ratio = a.sum()/b.sum()
        y = 72 + i*40 + j*106
        color = ("#006960", "#af4724")[i]
        text(8, y+5, ("0.5B", "3B")[j]+"     "+("M4 Max", "RTX 5080")[i])
        line(x(lo), y, x(hi), y, color, 3)
        for r in (lo, hi):
            line(x(r), y-8, x(r), y+8, color, 2)
        svg.append(f'<circle cx="{x(ratio)}" cy="{y}" r="6" fill="{color}"/>')
        text(x(hi)+11, y+5, f"{ratio:.2f}×", fill=color, **{"font-weight":"bold"})
text(7, 293, "Each point sums seven shards. Bars show paired 95% intervals. Lower values favor caching.")
svg.append('</g></svg>')
Path("results/rtx5080/device.svg").write_text("\n".join(svg)+"\n", encoding="utf-8", newline="\n")
