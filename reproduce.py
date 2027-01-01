"""Recompute analyses from measurements in a temporary copy, without inference."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np


def run(script, *args, save=None):
    argv = sys.argv
    sys.argv = [script+".py", *map(str, args)]
    stream = io.StringIO()
    try:
        with redirect_stdout(stream):
            runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.argv = argv
    if save:
        save.write_text(stream.getvalue(), encoding="utf-8", newline="\n")
    print("passed", script, *(p.name for p in args))


def compare(reference, rebuilt):
    def rows(p):
        with p.open(newline="") as f:
            return list(csv.reader(f))
    for x, y in zip(rows(reference), rows(rebuilt), strict=True):
        for a, b in zip(x, y, strict=True):
            if a != b:
                np.testing.assert_allclose(float(a), float(b), rtol=1e-8, atol=1e-10)


def verify(target, regenerate=False):
    assert target in ("mac", "rtx5080") and not (target == "mac" and regenerate)
    with TemporaryDirectory() as tmp:
        def study(name):
            base = Path("results")/name
            if regenerate:
                return base
            return shutil.copytree(base, Path(tmp)/name)

        def check(root, *names):
            if not regenerate:
                for f in names:
                    compare(Path("results")/root.name/f, root/f)

        small, large = [study(f"emotions-{s}{target}") for s in ("", "3b-")]
        for root in (small, large):
            run("packing", root, save=root/"packing.txt")
            run("heldout_report", root, save=root/"heldout.txt")
            check(root, "packing.csv")
        run("model_report", small, large, save=large/"comparison.txt")
        for name in ("batch", "fused", "routing"):
            run(name+"_report", small, save=small/(name+".txt"))
        audit = study(f"audit-{target}")
        run("audit_report", audit, small, save=audit/"summary.txt")
        survival, transfer = [study(f"{name}-{target}") for name in ("survival", "transfer")]
        run("survival_report", survival, small, save=survival/"report.txt")
        run("transfer_report", transfer, small, survival, save=transfer/"report.txt")
        for root in (survival, transfer):
            check(root, "summary.csv")
        if target == "rtx5080":
            root = study(target)
            run("report", root, save=root/"summary.txt")
            run("compare", Path("results/mac-full"), root, save=root/"comparison.csv")
            check(root, "comparison.csv")
            run("device_report", save=root/"devices.txt")
            for tag, source in [("", small), ("3b-", large)]:
                cap = study(f"capacity-{tag}{target}")
                run("capacity_report", cap, source, save=cap/"report.txt")
            docs = [study(f"document-{s}-rtx5080") for s in ("3b", "7b")]
            run("document_report", *docs, save=docs[1]/"report.txt")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    if sys.argv[1:] == ["--regenerate"]:
        verify("rtx5080", True)
    else:
        for target in sys.argv[1:] or ["mac", "rtx5080"]:
            verify(target)
