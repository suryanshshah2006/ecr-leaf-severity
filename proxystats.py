import json, numpy as np
from common import *
tr = json.load(open(f"{OUT}/train_meta.json"))
res = {}
for v in ["v1", "v5"]:
    cflip = pflip = tie = n = 0
    for e in tr:
        leaf = e["leaf_px"]
        for j, c in enumerate(e["crops"]):
            y, x, h, w = c
            n += 1
            fc, cc = e[v][0], e[v][j + 1]
            if cc > fc: cflip += 1
            if fc == cc: tie += 1
            # percentage: lesion / leaf area. crop leaf area approx by crop area within mask is not stored; use crop box area as denominator proxy
            if cc / (h * w) > fc / leaf: pflip += 1
    keep = sum(1 for e in tr for j in range(8) if e[v][0] >= 1.3 * e[v][j+1] and e[v][0] - e[v][j+1] >= 5)
    res[v] = dict(pairs=n, count_flips=cflip / n, pct_flips=pflip / n, ties=tie / n, kept_by_filter=keep,
                  zero_lesion_leaves=sum(e[v][0] == 0 for e in tr))
te = json.load(open(f"{OUT}/test_meta.json"))
for v in ["v1", "v5"]:
    for kind in ["count", "pct"]:
        s = lambda e: e[v] if kind == "count" else e[v] / e["leaf_px"]
        pos = [s(e) for e in te if not e["healthy"]]; neg = [s(e) for e in te if e["healthy"]]
        res[f"auc_{v}_{kind}"] = (auc_pairs(pos, neg), boot_ci(pos, neg))
    res[f"healthy_mean_pct_{v}"] = float(np.mean([e[v] / e["leaf_px"] for e in te if e["healthy"]]))
    res[f"diseased_mean_pct_{v}"] = float(np.mean([e[v] / e["leaf_px"] for e in te if not e["healthy"]]))
json.dump(res, open(f"{OUT}/proxystats.json", "w"), indent=1)
print(json.dumps(res, indent=1))
