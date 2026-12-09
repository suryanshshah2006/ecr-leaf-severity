import json, cv2
from common import *
tr = json.load(open(f"{OUT}/train_meta.json")); res = {}
for v in ["v1", "v5", "v6"]:
    flips = n = 0
    for e in tr:
        m = leaf_mask(e["seg"]); L = e["leaf_px"]
        for j, (y, x, h, w) in enumerate(e["crops"]):
            cl = m[y:y+h, x:x+w].sum(); n += 1
            if cl and e[v][j+1] / cl > e[v][0] / L: flips += 1
    res[v] = flips / n
print(res); json.dump(res, open(f"{OUT}/pctflip.json", "w"))
