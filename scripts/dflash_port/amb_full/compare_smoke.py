"""Compare offline (store) vs online (vLLM) AMB smoke: validation per subset and checkpoint tensors."""
import json
import sys
from pathlib import Path

import torch

off, on = Path(sys.argv[1]), Path(sys.argv[2])
mo = {e["update"]: e for e in json.loads((off / "metrics.json").read_text())}
mn = {e["update"]: e for e in json.loads((on / "metrics.json").read_text())}
for u in sorted(set(mo) & set(mn)):
    a, b = mo[u], mn[u]
    diffs = []
    for s in a["subsets"]:
        sa, sb = a["subsets"][s], b["subsets"].get(s)
        va = sa.get("score", sa) if isinstance(sa, dict) else sa
        vb = sb.get("score", sb) if isinstance(sb, dict) else sb
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            diffs.append(abs(va - vb))
    print(f"update {u}: offline {a['score']:.6f} online {b['score']:.6f} diff {b['score']-a['score']:+.2e} "
          f"max|subset diff| {max(diffs) if diffs else float('nan'):.2e} rows {a['validation_examples']}/{b['validation_examples']}")

if (off / "checkpoint.pt").is_file() and (on / "checkpoint.pt").is_file():
    co = torch.load(off / "checkpoint.pt", map_location="cpu", weights_only=False)
    cn = torch.load(on / "checkpoint.pt", map_location="cpu", weights_only=False)

    def tensors(obj, prefix=""):
        if isinstance(obj, torch.Tensor):
            yield prefix, obj
        elif isinstance(obj, dict):
            for k, v in obj.items():
                yield from tensors(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from tensors(v, f"{prefix}[{i}]")

    to, tn = dict(tensors(co)), dict(tensors(cn))
    print(f"checkpoint tensors: offline {len(to)} online {len(tn)} common {len(set(to) & set(tn))}")
    worst, identical, rel = [], 0, []
    for k in sorted(set(to) & set(tn)):
        x, y = to[k].float(), tn[k].float()
        if x.shape != y.shape:
            print("shape mismatch", k, x.shape, y.shape)
            continue
        if torch.equal(to[k], tn[k]):
            identical += 1
        d = (x - y).abs().max().item()
        r = ((x - y).norm() / (x.norm() + 1e-12)).item()
        rel.append(r)
        worst.append((r, d, k))
    worst.sort(reverse=True)
    print(f"bit-identical tensors: {identical}/{len(worst)}; median rel diff {sorted(rel)[len(rel)//2]:.2e}")
    for r, d, k in worst[:8]:
        print(f"  rel {r:.2e} max|d| {d:.2e}  {k}")
