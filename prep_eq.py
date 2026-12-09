"""Equal-size crops: 8 crops per leaf, each 60% x 60% of the leaf bounding box, random positions."""
import json, numpy as np, cv2
from common import *
import sys
FRAC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
SRC = sys.argv[2] if len(sys.argv) > 2 else "train"
TAG = ("" if FRAC == 0.6 else str(int(FRAC * 100))) + ("" if SRC == "train" else "_" + SRC.replace("train_", ""))
SIZE = 160; rng = np.random.default_rng(7)
src = json.load(open(f"{OUT}/{SRC}_meta.json"))
meta, arr = [], np.zeros((len(src), 9, SIZE, SIZE, 3), np.uint8)
rs = lambda im: cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
for i, r in enumerate(src):
    img = cv2.imread(r["path"]); m = leaf_mask(r["seg"])
    ys, xs = np.where(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    H, W = y1 - y0, x1 - x0; ch, cw = int(H * FRAC), int(W * FRAC)
    crops = [(int(y0 + rng.integers(0, H - ch + 1)), int(x0 + rng.integers(0, W - cw + 1)), ch, cw) for _ in range(8)]
    p = {v: f(img, m) for v, f in [("v1", proxy_v1), ("v5", proxy_v5), ("v6", proxy_v6)]}
    e = {k: r[k] for k in ["path", "seg", "cls", "species", "healthy"]}
    e.update(crops=crops, leaf_px=int(m.sum()))
    for v in p: e[v] = [int(p[v].sum())] + [int(p[v][y:y+h, x:x+w].sum()) for (y, x, h, w) in crops]
    arr[i, 0] = rs(img)
    for j, (y, x, h, w) in enumerate(crops): arr[i, j + 1] = rs(img[y:y+h, x:x+w])
    meta.append(e)
np.save(f"{OUT}/train_eq{TAG}_{SIZE}.npy", arr); json.dump(meta, open(f"{OUT}/train_eq{TAG}_meta.json", "w"))
n = sum(1 for e in meta for j in range(8) for k in range(8) if j != k and e["v6"][j+1] >= 1.3 * e["v6"][k+1] and e["v6"][j+1] > e["v6"][k+1])
print("equal-size CvC pairs (v6):", n)
