"""Find the first node where the hand-written engine diverges from the reference.

engine_test.exe dump  writes _dump.bin (per-node output blobs in plan order);
tools/onnx2c.py leaves every intermediate in tools/_ref.npz.  This walks both
in execution order and reports the earliest mismatches, which is the node whose
kernel is wrong.
"""
import re
import sys
from pathlib import Path

import numpy as np

PLAN = "src/model_plan.c"
REF = "tools/_ref.npz"
DUMP = "_dump.bin"

DT = {"F32": np.float32, "F16": np.float16, "I32": np.int32,
      "I64": np.int64, "U8": np.uint8, "BOOL": np.bool_}


def parse_plan(path):
    text = open(path, encoding="utf-8").read()
    lines = text.split("\n")
    vals, inv = [], False
    for L in lines:
        if L.startswith("const ValueDef g_values"):
            inv = True
            continue
        if inv and L.startswith("};"):
            break
        if inv and L.strip().startswith('{"'):
            m = re.search(r'DT_(\w+), \{([^}]*)\}, (\d+), (\d+), (\d+), (\d+)', L)
            nm = L.strip()[2:L.strip().index('",')]
            vals.append((nm, m.group(1), tuple(map(int, m.group(2).split(","))),
                         int(m.group(3)), int(m.group(4))))
    nodes = []
    for m in re.finditer(r"\{OP_(\w+), (\d+), (\d+), \{([^}]*)\}, \{([^}]*)\}, "
                         r"\{([^}]*)\}, \{([^}]*)\}\}", text):
        nodes.append((m.group(1),
                      list(map(int, m.group(5).split(",")))))  # outputs
    return vals, nodes


def report_ids(vals, nodes, ids):
    """Print mine vs ref for specific value ids (argv)."""
    ref = np.load(REF)
    buf = open(DUMP, "rb").read()
    want = set(ids)
    p = 0
    for i, (op, outs) in enumerate(nodes):
        p += 4
        for k in outs:
            if k < 0:
                continue
            nm, dt, dims, rank, nb = vals[k]
            raw = buf[p:p + nb]
            p += nb
            if k not in want:
                continue
            a = np.frombuffer(raw, dtype=DT[dt])
            if nm not in ref:
                print(f"{k} {nm} (no ref)")
                continue
            b = ref[nm].ravel()
            ne = int((a.astype(np.float64) != b.astype(np.float64)).sum())
            print(f"{k} node={i} {op} {nm[:40]}")
            print(f"   dims={dims[:rank]} n={a.size} differ={ne}")
            print(f"   |mine|max={np.abs(a.astype(np.float64)).max():.4g} "
                  f"|ref|max={np.abs(b.astype(np.float64)).max():.4g}")
            print(f"   mine {np.round(a[:8].astype(np.float64), 4)}")
            print(f"   ref  {np.round(b[:8].astype(np.float64), 4)}")
    return 0


def main():
    if not Path(REF).exists():
        raise SystemExit('fixtures missing. Run: python tools/onnx2c.py --fixtures')
    vals, nodes = parse_plan(PLAN)
    if len(sys.argv) > 1:
        return report_ids(vals, nodes, [int(x) for x in sys.argv[1:]])
    ref = np.load(REF)
    buf = open(DUMP, "rb").read()
    p = 0
    shown = 0
    bad_total = 0
    coarse = 0
    coarse_shown = [0]
    for i, (op, outs) in enumerate(nodes):
        idx = int.from_bytes(buf[p:p + 4], "little")
        p += 4
        if idx != i:
            print(f"dump desync at node {i} (got {idx})")
            return 1
        for k in outs:
            if k < 0:
                continue
            nm, dt, dims, rank, nb = vals[k]
            raw = buf[p:p + nb]
            p += nb
            if nm not in ref:
                continue
            a = np.frombuffer(raw, dtype=DT[dt])
            b = ref[nm].ravel()
            if a.size != b.size:
                print(f"{i:4d} {op:18s} {nm:38s} SIZE {a.size} != {b.size}")
                bad_total += 1
                shown += 1
                continue
            if dt in ("F32", "F16"):
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                mx = float(d.max()) if d.size else 0.0
                scale = float(np.abs(b.astype(np.float64)).max()) + 1e-12
                rel = mx / scale
                is_bad = mx > 1e-4 and rel > 1e-4
                near_bad = mx > 1e-2 and rel > 1e-2
            else:
                same = bool((a == b).all())
                mx, rel = (0.0, 0.0) if same else (1.0, 1.0)
                ne_n = int((a != b).sum())
                is_bad = not same
                near_bad = ne_n > a.size // 100
            if is_bad:
                bad_total += 1
                if near_bad:
                    coarse += 1
                    if coarse_shown[0] < 5:
                        coarse_shown[0] += 1
                        print(f"!! {i:4d} {op:16s} {nm[:34]:34s} rel={rel:.2e}")
                if shown < 12:
                    print(f"{i:4d} {op:18s} {nm:38s} maxabs={mx:.3e} rel={rel:.3e}")
                    print(f"       mine {np.round(a[:6].astype(np.float64), 4)}")
                    print(f"       ref  {np.round(b[:6].astype(np.float64), 4)}")
                    if bad_total == 1:
                        ne = np.nonzero(a.astype(np.float64) != b.astype(np.float64))[0]
                        print(f"       {ne.size}/{a.size} differ at {ne[:10].tolist()}")
                        for j in ne[:4]:
                            print(f"         [{j}] mine={a[j]!r} ref={b[j]!r}")
                    shown += 1
    print(f"\n{bad_total} diverging node output(s) in {len(nodes)} nodes; "
          f"{coarse} badly (rel>1e-2 / >1% elements)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
